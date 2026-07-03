"""
utils.py

Core inference utilities for the tomato leaf disease classification app:
    - Model loading (singleton, load-once-at-startup pattern)
    - Image preprocessing
    - Test-Time Augmentation (TTA) view generation
    - Per-model TTA-averaged prediction
    - Weighted ensemble combination
    - Top-3 prediction extraction

All heavy TensorFlow objects are loaded exactly once at module import time
and reused across every inference request, as required for low-latency
serving on Hugging Face Spaces.
"""

import os
# Ensure legacy Keras mode is active before TensorFlow is imported.
# All three .keras files were saved with tf_keras; this env var must be
# set before the first `import tensorflow` in any module in the process.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import logging
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tomato_app")

# --------------------------------------------------------------------------
# Custom objects required for loading certain architectures
# --------------------------------------------------------------------------
# ConvNeXt-family models (e.g. ConvNeXtTiny) use a custom `LayerScale` layer
# for their residual-scaling mechanism. Depending on the exact TensorFlow/
# Keras version used to save vs. load the model, the automatic class lookup
# for this layer can fail during deserialization (it gets resolved to the
# literal string "LayerScale" instead of the actual class), causing a
# "'str' object is not callable" error. Passing it explicitly via
# custom_objects sidesteps this lookup issue entirely.
_CUSTOM_OBJECTS = {}
try:
    from tensorflow.keras.applications.convnext import LayerScale as _LayerScale
    _CUSTOM_OBJECTS["LayerScale"] = _LayerScale
except ImportError:
    try:
        # Fallback path for legacy/tf_keras installations
        from tf_keras.src.applications.convnext import LayerScale as _LayerScale
        _CUSTOM_OBJECTS["LayerScale"] = _LayerScale
    except ImportError:
        logger.warning(
            "Could not import ConvNeXt's LayerScale layer for custom_objects. "
            "Loading convnext_tiny.keras may fail if this class is required."
        )

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

IMG_SIZE = 224
CROP_RESIZE_SIZE = 256

CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

MODEL_PATHS = {
    "mobilenetv3": os.path.join(MODEL_DIR, "mobilenetv3.keras"),
    #"convnext_tiny": os.path.join(MODEL_DIR, "convnext_tiny.keras"),
    #"efficientnetv2s": os.path.join(MODEL_DIR, "efficientnetv2s.keras"),
}

# Fixed ensemble weights, as specified by the thesis methodology.
ENSEMBLE_WEIGHTS = {
    #"convnext_tiny": 0.40,
    "mobilenetv3": 0.20,
    #"efficientnetv2s": 0.40,
}


class ModelLoadError(Exception):
    """Raised when one or more required model files cannot be loaded."""
    pass


class InvalidImageError(Exception):
    """Raised when an uploaded file cannot be parsed as a valid image."""
    pass


# --------------------------------------------------------------------------
# Model loading (singleton pattern: load once, reuse for every request)
# --------------------------------------------------------------------------

_MODELS: Dict[str, tf.keras.Model] = {}
_MODELS_LOADED = False
_LOAD_ERRORS: Dict[str, str] = {}


def load_models() -> Dict[str, tf.keras.Model]:
    """
    Load all three Keras models from disk exactly once. Subsequent calls
    return the already-loaded models from memory without touching disk
    again. This is called once at app startup.
    """
    global _MODELS_LOADED, _MODELS, _LOAD_ERRORS

    if _MODELS_LOADED:
        return _MODELS

    for name, path in MODEL_PATHS.items():
        try:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model file not found at: {path}")
            logger.info(f"Loading model '{name}' from {path} ...")
            model = tf.keras.models.load_model(
                path, compile=False, custom_objects=_CUSTOM_OBJECTS
            )
            _MODELS[name] = model
            logger.info(f"Successfully loaded model '{name}'.")
        except Exception as e:
            msg = f"Failed to load model '{name}' from {path}: {e}"
            logger.error(msg)
            _LOAD_ERRORS[name] = str(e)

    _MODELS_LOADED = True

    if len(_MODELS) == 0:
        raise ModelLoadError(
            "No models could be loaded. Please verify that mobilenetv3.keras, "
            "convnext_tiny.keras, and efficientnetv2s.keras are present in the "
            "models/ directory of this Space."
        )

    return _MODELS


def get_load_errors() -> Dict[str, str]:
    """Return a dict of model_name -> error message for any model that
    failed to load. Empty if all models loaded successfully."""
    return _LOAD_ERRORS


def get_available_models() -> List[str]:
    """Return the list of model names that successfully loaded."""
    return list(_MODELS.keys())


# --------------------------------------------------------------------------
# Image validation & preprocessing
# --------------------------------------------------------------------------

def validate_and_load_image(image) -> Image.Image:
    """
    Validate an incoming image (as provided by Gradio, typically a PIL
    Image or a numpy array) and return a clean RGB PIL Image.

    Raises InvalidImageError with a user-friendly message on failure.
    """
    if image is None:
        raise InvalidImageError("No image was provided. Please upload a tomato leaf image.")

    try:
        if isinstance(image, np.ndarray):
            if image.size == 0:
                raise InvalidImageError("The uploaded image appears to be empty.")
            pil_image = Image.fromarray(image.astype("uint8"))
        elif isinstance(image, Image.Image):
            pil_image = image
        else:
            # Last resort: try to coerce via PIL directly (e.g. file path/bytes)
            pil_image = Image.open(image)

        pil_image = pil_image.convert("RGB")

        if pil_image.width < 10 or pil_image.height < 10:
            raise InvalidImageError(
                "The uploaded image is too small to analyze. Please upload a "
                "clearer, higher-resolution photo of the leaf."
            )

        return pil_image

    except InvalidImageError:
        raise
    except UnidentifiedImageError:
        raise InvalidImageError(
            "The uploaded file could not be read as an image. Please upload a "
            "valid JPG, PNG, or BMP file."
        )
    except Exception as e:
        raise InvalidImageError(
            f"The uploaded image appears to be corrupted or unsupported ({e}). "
            "Please try a different file."
        )


def preprocess_base(pil_image: Image.Image) -> np.ndarray:
    """
    Resize a PIL image to the model's expected input size (224x224) and
    return a float32 numpy array scaled to [0, 1], shape (224, 224, 3).
    """
    resized = pil_image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.asarray(resized).astype("float32") / 255.0
    return arr


# --------------------------------------------------------------------------
# Test-Time Augmentation (TTA)
# --------------------------------------------------------------------------

def _center_crop_view(pil_image: Image.Image, flip: bool = False) -> np.ndarray:
    """
    Center-crop TTA view:
        1. Resize original image to 256x256
        2. Center-crop to 224x224
        3. Optionally apply a horizontal flip
    """
    resized = pil_image.resize((CROP_RESIZE_SIZE, CROP_RESIZE_SIZE), Image.BILINEAR)

    left = (CROP_RESIZE_SIZE - IMG_SIZE) // 2
    top = (CROP_RESIZE_SIZE - IMG_SIZE) // 2
    right = left + IMG_SIZE
    bottom = top + IMG_SIZE

    cropped = resized.crop((left, top, right, bottom))

    if flip:
        cropped = cropped.transpose(Image.FLIP_LEFT_RIGHT)

    arr = np.asarray(cropped).astype("float32") / 255.0
    return arr


def generate_tta_views(pil_image: Image.Image) -> List[np.ndarray]:
    """
    Generate the 8 fixed TTA views required by the project specification:
        1. Original
        2. Horizontal flip
        3. Vertical flip
        4. Rotate 90
        5. Rotate 180
        6. Rotate 270
        7. Center crop
        8. Flipped center crop

    Returns a list of 8 numpy arrays, each shape (224, 224, 3), float32 in [0, 1].
    """
    base = pil_image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)

    views = []

    # 1. Original
    views.append(np.asarray(base).astype("float32") / 255.0)

    # 2. Horizontal flip
    views.append(
        np.asarray(base.transpose(Image.FLIP_LEFT_RIGHT)).astype("float32") / 255.0
    )

    # 3. Vertical flip
    views.append(
        np.asarray(base.transpose(Image.FLIP_TOP_BOTTOM)).astype("float32") / 255.0
    )

    # 4. Rotate 90
    views.append(
        np.asarray(base.rotate(90, expand=False)).astype("float32") / 255.0
    )

    # 5. Rotate 180
    views.append(
        np.asarray(base.rotate(180, expand=False)).astype("float32") / 255.0
    )

    # 6. Rotate 270
    views.append(
        np.asarray(base.rotate(270, expand=False)).astype("float32") / 255.0
    )

    # 7. Center crop (resize to 256 -> crop to 224)
    views.append(_center_crop_view(pil_image, flip=False))

    # 8. Flipped center crop
    views.append(_center_crop_view(pil_image, flip=True))

    return views


# --------------------------------------------------------------------------
# Per-model TTA-averaged prediction
# --------------------------------------------------------------------------

def predict_with_tta(model: tf.keras.Model, tta_views: List[np.ndarray]) -> np.ndarray:
    """
    Run a single model over all TTA views and average the resulting
    softmax probability vectors.

    P_TTA = (1/N) * sum(P_i) for i in 1..N views

    Returns a 1D numpy array of shape (num_classes,).
    """
    batch = np.stack(tta_views, axis=0)  # shape: (N, 224, 224, 3)
    preds = model.predict(batch, verbose=0)  # shape: (N, num_classes)
    preds = np.asarray(preds, dtype="float64")

    # Defensive normalization in case a model's final layer isn't a clean
    # softmax (e.g. logits) -- if rows don't sum close to 1, apply softmax.
    row_sums = preds.sum(axis=1, keepdims=True)
    if not np.allclose(row_sums, 1.0, atol=1e-2):
        preds = _softmax(preds)

    mean_pred = preds.mean(axis=0)  # shape: (num_classes,)
    return mean_pred


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax applied row-wise."""
    x = x - np.max(x, axis=1, keepdims=True)
    e_x = np.exp(x)
    return e_x / np.sum(e_x, axis=1, keepdims=True)


# --------------------------------------------------------------------------
# Weighted ensemble
# --------------------------------------------------------------------------

def run_ensemble_prediction(pil_image: Image.Image) -> Dict:
    """
    Full inference pipeline for a single uploaded image:
        1. Generate 8 TTA views
        2. Run each available model with TTA-averaging
        3. Combine model outputs using fixed ensemble weights
           (renormalized over whichever models actually loaded)
        4. Extract final prediction, confidence, and top-3 results

    Returns a dict with all information needed by the UI layer.
    """
    models = load_models()
    tta_views = generate_tta_views(pil_image)

    per_model_probs: Dict[str, np.ndarray] = {}
    for name, model in models.items():
        per_model_probs[name] = predict_with_tta(model, tta_views)

    # Renormalize weights over whichever models successfully loaded, so the
    # app can still serve predictions (with a visible warning) even if one
    # model file is missing or fails to load.
    active_weights = {k: ENSEMBLE_WEIGHTS[k] for k in per_model_probs.keys()}
    weight_total = sum(active_weights.values())
    if weight_total <= 0:
        raise ModelLoadError("No valid models with non-zero ensemble weight are available.")
    normalized_weights = {k: v / weight_total for k, v in active_weights.items()}

    ensemble_probs = np.zeros(len(CLASS_NAMES), dtype="float64")
    for name, probs in per_model_probs.items():
        ensemble_probs += normalized_weights[name] * probs

    # Final softmax normalization safeguard (handles minor floating point drift)
    ensemble_probs = ensemble_probs / ensemble_probs.sum()

    top_indices = np.argsort(ensemble_probs)[::-1]
    predicted_idx = int(top_indices[0])
    predicted_class = CLASS_NAMES[predicted_idx]
    confidence = float(ensemble_probs[predicted_idx])

    top3 = [
        {
            "class_name": CLASS_NAMES[i],
            "probability": float(ensemble_probs[i]),
        }
        for i in top_indices[:3]
    ]

    full_probabilities = {
        CLASS_NAMES[i]: float(ensemble_probs[i]) for i in range(len(CLASS_NAMES))
    }

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "top3": top3,
        "full_probabilities": full_probabilities,
        "per_model_probs": {
            name: {CLASS_NAMES[i]: float(p[i]) for i in range(len(CLASS_NAMES))}
            for name, p in per_model_probs.items()
        },
        "active_models": list(per_model_probs.keys()),
        "used_weights": normalized_weights,
    }
