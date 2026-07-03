"""
gradcam.py

Grad-CAM explainability for the ConvNeXtTiny branch of the ensemble,
adapted directly from the proven Kaggle notebook implementation.

The key design decisions that make this work with tf_keras-saved models:
  - Uses layer.output_shape (legacy attribute) rather than layer.output.shape,
    because tf_keras re-populates output_shape after loading but does not
    always expose the .output tensor attribute in the same way.
  - For nested backbone submodels (e.g. ConvNeXtTiny wrapped inside a custom
    classification head), uses _inbound_nodes[0].input_tensors to obtain the
    tensor that was actually fed into the backbone, bypassing the "Graph
    disconnected" error you get if you try to build Model(outer.input,
    nested_layer.output) across the submodel boundary.
  - Calls tape.watch(conv_out) explicitly, and computes tape.gradient() while
    still inside the GradientTape context, avoiding the silent None-gradient
    issue that occurs in some tf/tf_keras version combinations when gradient()
    is called after exiting the context manager without persistent=True.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
import matplotlib.cm as cm

logger = logging.getLogger("tomato_app")

IMG_SIZE = 224

# Layer-name substrings to skip when searching for the last conv feature map.
# We want the last *convolutional* spatial output, not normalization layers.
_SKIP_NAMES = ("layer_norm", "layer_normalization", "batch_norm")


class GradCAMError(Exception):
    """Raised when Grad-CAM cannot be computed for the given model/image."""
    pass


# -----------------------------------------------------------------------
# 1. Find the last suitable convolutional layer
# -----------------------------------------------------------------------

def find_last_conv_layer(model: tf.keras.Model) -> Tuple[Optional[str], str]:
    """
    Scan the model (and any nested sub-models) for the last layer that:
      - outputs a 4D feature map (batch, H, W, C), and
      - does not have a normalization-layer name.

    Mirrors the notebook's logic exactly, including using output_shape
    (which tf_keras populates reliably after load_model) rather than
    the .output tensor attribute.

    Returns
    -------
    (submodel_name, conv_layer_name)
        submodel_name  : name of the nested Keras Model the layer belongs to,
                         or None if the layer is at the top level.
        conv_layer_name: name of the matching layer.

    Raises
    ------
    GradCAMError if no suitable layer is found anywhere in the model.
    """
    for layer in reversed(model.layers):
        # Case A: this top-level "layer" is itself a sub-model (nested backbone)
        if isinstance(layer, tf.keras.Model):
            for sub in reversed(layer.layers):
                try:
                    shape = sub.output_shape
                except Exception:
                    continue
                if len(shape) != 4:
                    continue
                if any(k in sub.name.lower() for k in _SKIP_NAMES):
                    continue
                logger.info(
                    f"[Grad-CAM] Using '{sub.name}' inside sub-model '{layer.name}'"
                )
                return layer.name, sub.name

        # Case B: plain top-level layer
        else:
            try:
                shape = layer.output_shape
            except Exception:
                continue
            if len(shape) != 4:
                continue
            if any(k in layer.name.lower() for k in _SKIP_NAMES):
                continue
            logger.info(f"[Grad-CAM] Using top-level layer '{layer.name}'")
            return None, layer.name

    raise GradCAMError(
        "Could not automatically locate a convolutional feature map in the "
        "ConvNeXtTiny model. Grad-CAM visualization is unavailable."
    )


# -----------------------------------------------------------------------
# 2. Build the "head" model that runs after the backbone
# -----------------------------------------------------------------------

def _build_head_model(
    model: tf.keras.Model,
    submodel_name: str,
    backbone_out_shape: tuple,
) -> tf.keras.Model:
    """
    Construct a small Keras model that replays only the layers that come
    *after* the nested backbone submodel in the outer model's forward pass.

    This avoids having to re-run the backbone for gradient purposes: we
    can feed the backbone's output directly into the head, which keeps
    the gradient tape computation clean and avoids graph-disconnection
    errors.
    """
    h_inp = tf.keras.Input(shape=backbone_out_shape, name="head_inp")
    x = h_inp
    past = False
    for lyr in model.layers:
        if lyr.name == submodel_name:
            past = True
            continue
        if past:
            x = lyr(x)
    return tf.keras.Model(h_inp, x, name="head_model")


# -----------------------------------------------------------------------
# 3. Compute the Grad-CAM heatmap
# -----------------------------------------------------------------------

def compute_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    submodel_name: Optional[str],
    conv_layer_name: str,
    pred_idx: int,
) -> np.ndarray:
    """
    Compute the Grad-CAM heatmap for `pred_idx` using the conv layer
    identified by (submodel_name, conv_layer_name).

    img_array : (1, H, W, 3) float32 batch-of-one, pixel values in [0, 1].
    model     : the full outer model.

    Returns a 2D numpy array normalized to [0, 1].
    """
    # ── Case A: conv layer lives directly in the top-level model ──────
    if submodel_name is None:
        conv_layer = model.get_layer(conv_layer_name)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array, training=False)
            tape.watch(conv_out)
            class_score = preds[:, pred_idx]
        grads = tape.gradient(class_score, conv_out)

    # ── Case B: conv layer lives inside a nested backbone submodel ────
    else:
        backbone = model.get_layer(submodel_name)
        conv_layer = backbone.get_layer(conv_layer_name)

        backbone_grad_model = tf.keras.Model(
            inputs=backbone.inputs,
            outputs=[conv_layer.output, backbone.output],
            name="backbone_grad_model",
        )

        # Use _inbound_nodes to obtain the exact tensor that was fed into
        # the backbone during the outer model's forward pass. This avoids
        # the "Graph disconnected" error that would arise from trying to
        # build Model(outer.input, inner_layer.output).
        raw = model.get_layer(submodel_name)._inbound_nodes[0].input_tensors
        input_to_backbone = raw[0] if isinstance(raw, (list, tuple)) else raw

        pre_backbone = tf.keras.Model(
            inputs=model.inputs,
            outputs=input_to_backbone,
            name="pre_backbone",
        )

        head_model = _build_head_model(
            model, submodel_name, backbone.output_shape[1:]
        )

        with tf.GradientTape() as tape:
            bb_in = pre_backbone(img_array, training=False)
            bb_in = tf.cast(bb_in, tf.float32)
            tape.watch(bb_in)

            conv_out, bb_out = backbone_grad_model(bb_in, training=False)
            tape.watch(conv_out)

            preds = head_model(bb_out, training=False)
            class_score = preds[:, pred_idx]

        grads = tape.gradient(class_score, conv_out)

    if grads is None:
        raise GradCAMError(
            f"Gradient is None for '{conv_layer_name}'. "
            "The layer may be disconnected from the output."
        )

    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


# -----------------------------------------------------------------------
# 4. Overlay helpers
# -----------------------------------------------------------------------

def overlay_heatmap_on_image(
    heatmap: np.ndarray,
    original_image: Image.Image,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> Tuple[Image.Image, Image.Image]:
    """
    Resize the heatmap to (IMG_SIZE x IMG_SIZE), colorize it, and blend
    it onto the original image.

    Returns (heatmap_pil, overlay_pil), both as RGB PIL Images.
    """
    original_resized = original_image.convert("RGB").resize(
        (IMG_SIZE, IMG_SIZE), Image.BILINEAR
    )

    # Resize heatmap to display size
    heatmap_uint8 = (heatmap * 255).astype("uint8")
    heatmap_pil_gray = Image.fromarray(heatmap_uint8).resize(
        (IMG_SIZE, IMG_SIZE), Image.BILINEAR
    )
    heatmap_resized = np.asarray(heatmap_pil_gray).astype("float32") / 255.0

    # Colorize with jet colormap
    try:
        cmap = matplotlib.colormaps[colormap]
    except (AttributeError, KeyError):
        cmap = cm.get_cmap(colormap)  # fallback for older matplotlib

    colored = cmap(heatmap_resized)[:, :, :3]  # drop alpha → (H, W, 3)
    colored_uint8 = (colored * 255).astype("uint8")
    heatmap_pil = Image.fromarray(colored_uint8)

    # Blend
    original_arr = np.asarray(original_resized).astype("float32") / 255.0
    overlay_arr = np.clip((1 - alpha) * original_arr + alpha * colored, 0, 1)
    overlay_pil = Image.fromarray((overlay_arr * 255).astype("uint8"))

    return heatmap_pil, overlay_pil


# -----------------------------------------------------------------------
# 5. High-level convenience entry point for the Gradio app
# -----------------------------------------------------------------------

def generate_gradcam_visualizations(
    model: tf.keras.Model,
    pil_image: Image.Image,
    image_array: np.ndarray,
    class_index: Optional[int] = None,
) -> dict:
    """
    Full Grad-CAM pipeline:
      1. Locate the last suitable conv layer (auto, handles nested submodels).
      2. Compute the heatmap for `class_index` (or the model's top prediction
         if class_index is None).
      3. Produce original / heatmap / overlay PIL images for Gradio display.

    Returns a dict:
      { "success": bool, "original": PIL|None, "heatmap": PIL|None,
        "overlay": PIL|None, "error": str|None }

    Any exception is caught and surfaced via "error" so the rest of the
    prediction pipeline continues even if Grad-CAM fails.
    """
    try:
        submodel_name, conv_layer_name = find_last_conv_layer(model)

        # Prepare a float32 batch-of-one in [0, 1]
        img_batch = np.expand_dims(image_array, axis=0).astype("float32")

        if class_index is None:
            raw_preds = model.predict(img_batch, verbose=0)[0]
            class_index = int(np.argmax(raw_preds))

        heatmap = compute_gradcam_heatmap(
            img_batch, model, submodel_name, conv_layer_name, class_index
        )
        heatmap_pil, overlay_pil = overlay_heatmap_on_image(heatmap, pil_image)
        original_resized = pil_image.convert("RGB").resize(
            (IMG_SIZE, IMG_SIZE), Image.BILINEAR
        )

        return {
            "success": True,
            "original": original_resized,
            "heatmap": heatmap_pil,
            "overlay": overlay_pil,
            "error": None,
        }

    except GradCAMError as e:
        logger.warning(f"Grad-CAM generation failed: {e}")
        return {"success": False, "original": None,
                "heatmap": None, "overlay": None, "error": str(e)}
    except Exception as e:
        logger.error(f"Unexpected Grad-CAM error: {e}")
        return {"success": False, "original": None, "heatmap": None,
                "overlay": None,
                "error": f"An unexpected error occurred during Grad-CAM: {e}"}
