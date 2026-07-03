"""
app.py

Tomato Leaf Disease Classification — Ensemble Deep Learning Diagnostic Platform
=================================================================================

A Gradio-based web application demonstrating a final-year thesis project on
tomato leaf disease classification using a weighted ensemble of three CNN
backbones (MobileNetV3Large, ConvNeXtTiny, EfficientNetV2S), Test-Time
Augmentation, and Grad-CAM explainability.

Run locally:
    python app.py

Deploy on Hugging Face Spaces:
    Push this file along with utils.py, gradcam.py, disease_info.py,
    requirements.txt, README.md, and the models/ directory containing the
    three .keras model files.
"""

# TF_USE_LEGACY_KERAS must be set before TensorFlow is imported anywhere in
# the process. All three .keras model files were saved with tf_keras (legacy
# Keras 2), so this flag is required for load_model() to find the correct
# Functional / LayerScale class paths during deserialization.
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import logging
import traceback

import gradio as gr
import pandas as pd

from utils import (
    load_models,
    get_load_errors,
    get_available_models,
    validate_and_load_image,
    preprocess_base,
    run_ensemble_prediction,
    InvalidImageError,
    ModelLoadError,
    CLASS_NAMES,
)
from gradcam import generate_gradcam_visualizations
from disease_info import format_disease_info_markdown, get_disease_info

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tomato_app")

# --------------------------------------------------------------------------
# Startup: load all models once, before the server starts accepting requests
# --------------------------------------------------------------------------

STARTUP_ERROR = None
try:
    load_models()
    _load_errors = get_load_errors()
    _available = get_available_models()
    if _load_errors:
        logger.warning(f"Some models failed to load: {_load_errors}")
    logger.info(f"Models ready for inference: {_available}")
except ModelLoadError as e:
    STARTUP_ERROR = str(e)
    logger.error(f"FATAL: {STARTUP_ERROR}")


# --------------------------------------------------------------------------
# Custom CSS — clean, modern, thesis-presentation styling
# --------------------------------------------------------------------------

CUSTOM_CSS = """
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
}
#app-header {
    text-align: center;
    padding: 18px 10px 6px 10px;
}
#app-header h1 {
    font-size: 2rem;
    font-weight: 700;
    margin-bottom: 4px;
    background: linear-gradient(90deg, #1b5e20, #2e7d32, #66bb6a);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
#app-header p {
    color: #555;
    font-size: 1rem;
    max-width: 760px;
    margin: 0 auto;
}
#predict-btn {
    font-size: 1.05rem !important;
    font-weight: 600 !important;
}
.result-card {
    border-radius: 14px;
    padding: 4px;
}
#confidence-label {
    text-align: center;
}
.footer-note {
    text-align: center;
    color: #888;
    font-size: 0.82rem;
    padding-top: 10px;
}
"""

THEME = gr.themes.Soft(
    primary_hue="green",
    secondary_hue="emerald",
    neutral_hue="slate",
).set(
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
)


# --------------------------------------------------------------------------
# Inference orchestration for the UI layer
# --------------------------------------------------------------------------

def run_full_pipeline(image):
    """
    Full end-to-end pipeline triggered by the Predict button:
        1. Validate the uploaded image
        2. Run the TTA + weighted ensemble prediction
        3. Run Grad-CAM on the ConvNeXtTiny branch
        4. Format every output the UI needs

    Returns a tuple matching the Gradio output components, including a
    status/error message component that is shown only when something
    goes wrong.
    """
    empty_outputs = (
        None,                      # prediction_label
        "",                        # confidence_md
        pd.DataFrame(columns=["Class", "Probability"]),  # top3_df
        pd.DataFrame(columns=["Class", "Probability"]),  # full_prob_df
        None, None, None,          # gradcam original / heatmap / overlay
        "",                        # disease_info_md
        gr.update(visible=False),  # error box (hidden)
    )

    if STARTUP_ERROR:
        return empty_outputs[:-1] + (
            gr.update(
                value=f"🚫 **Application failed to start:** {STARTUP_ERROR}",
                visible=True,
            ),
        )

    try:
        pil_image = validate_and_load_image(image)
    except InvalidImageError as e:
        return empty_outputs[:-1] + (
            gr.update(value=f"⚠️ {e}", visible=True),
        )
    except Exception as e:
        logger.error(f"Unexpected validation error: {e}\n{traceback.format_exc()}")
        return empty_outputs[:-1] + (
            gr.update(
                value=f"⚠️ An unexpected error occurred while reading the image: {e}",
                visible=True,
            ),
        )

    # --- Ensemble prediction ---
    try:
        result = run_ensemble_prediction(pil_image)
    except ModelLoadError as e:
        return empty_outputs[:-1] + (
            gr.update(value=f"🚫 **Model error:** {e}", visible=True),
        )
    except Exception as e:
        logger.error(f"Unexpected inference error: {e}\n{traceback.format_exc()}")
        return empty_outputs[:-1] + (
            gr.update(
                value=(
                    "🚫 **Inference failed.** An unexpected error occurred while "
                    f"running the models: {e}"
                ),
                visible=True,
            ),
        )

    predicted_class = result["predicted_class"]
    confidence = result["confidence"]

    disease_display_name = get_disease_info(predicted_class)["display_name"]

    confidence_md = (
        f"### 🎯 Prediction: **{disease_display_name}**\n"
        f"**Confidence:** {confidence * 100:.2f}%"
    )

    if len(result["active_models"]) < 3:
        missing = [m for m in ["mobilenetv3", "convnext_tiny", "efficientnetv2s"]
                   if m not in result["active_models"]]
        confidence_md += (
            f"\n\n⚠️ *Note: prediction generated using only "
            f"{len(result['active_models'])}/3 models — missing: {', '.join(missing)}.*"
        )

    top3_rows = [
        {
            "Class": get_disease_info(item["class_name"])["display_name"],
            "Probability": f"{item['probability'] * 100:.2f}%",
        }
        for item in result["top3"]
    ]
    top3_df = pd.DataFrame(top3_rows)

    full_prob_rows = sorted(
        [
            {
                "Class": get_disease_info(cls)["display_name"],
                "Probability": f"{prob * 100:.2f}%",
                "_sort": prob,
            }
            for cls, prob in result["full_probabilities"].items()
        ],
        key=lambda r: r["_sort"],
        reverse=True,
    )
    full_prob_df = pd.DataFrame(
        [{"Class": r["Class"], "Probability": r["Probability"]} for r in full_prob_rows]
    )

    # --- Grad-CAM (ConvNeXtTiny only) ---
    gradcam_original = gradcam_heatmap = gradcam_overlay = None
    convnext_model = None
    try:
        from utils import load_models as _load_models
        models = _load_models()
        convnext_model = models.get("convnext_tiny")
    except Exception:
        convnext_model = None

    if convnext_model is not None:
        try:
            image_array = preprocess_base(pil_image)
            class_idx = CLASS_NAMES.index(predicted_class)
            gradcam_result = generate_gradcam_visualizations(
                convnext_model, pil_image, image_array, class_index=class_idx
            )
            if gradcam_result["success"]:
                gradcam_original = gradcam_result["original"]
                gradcam_heatmap = gradcam_result["heatmap"]
                gradcam_overlay = gradcam_result["overlay"]
        except Exception as e:
            logger.warning(f"Grad-CAM generation skipped due to error: {e}")

    # --- Disease information panel ---
    disease_info_md = format_disease_info_markdown(predicted_class)

    return (
        disease_display_name,
        confidence_md,
        top3_df,
        full_prob_df,
        gradcam_original,
        gradcam_heatmap,
        gradcam_overlay,
        disease_info_md,
        gr.update(visible=False),
    )


# --------------------------------------------------------------------------
# Gradio Blocks UI
# --------------------------------------------------------------------------

with gr.Blocks(
    theme=THEME,
    css=CUSTOM_CSS,
    title="Tomato Leaf Disease Classifier",
) as demo:

    with gr.Column(elem_id="app-header"):
        gr.Markdown(
            "# 🍃 Tomato Leaf Disease Classification\n"
            "### Ensemble Deep Learning Diagnostic Platform"
        )
        gr.Markdown(
            "An AI-powered diagnostic tool combining **MobileNetV3Large**, "
            "**ConvNeXtTiny**, and **EfficientNetV2S** in a weighted ensemble "
            "with Test-Time Augmentation, achieving robust classification "
            "across 10 tomato leaf conditions. Includes Grad-CAM visual "
            "explainability to highlight regions that influenced the model's "
            "decision. Developed as part of a final-year thesis project."
        )

    if STARTUP_ERROR:
        gr.Markdown(
            f"## 🚫 Startup Error\n"
            f"The application could not load its models: **{STARTUP_ERROR}**\n\n"
            f"Please verify that `mobilenetv3.keras`, `convnext_tiny.keras`, and "
            f"`efficientnetv2s.keras` are present in the `models/` directory."
        )

    error_box = gr.Markdown(visible=False)

    with gr.Row(equal_height=False):
        # ---------------- LEFT PANEL: Upload ----------------
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Upload Leaf Image")
            image_input = gr.Image(
                type="pil",
                label="Drag & drop or click to upload a tomato leaf photo",
                sources=["upload", "clipboard"],
                height=340,
            )
            predict_btn = gr.Button(
                "🔬 Analyze Leaf", variant="primary", elem_id="predict-btn", size="lg"
            )
            gr.Markdown(
                "*Tip: Use a clear, well-lit photo of a single leaf against a "
                "plain background for the most accurate results.*"
            )
            gr.Examples(
                examples=[],
                inputs=image_input,
                label="Example images (add your own to the examples/ folder)",
            )

        # ---------------- RIGHT PANEL: Results ----------------
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Prediction Results")
            with gr.Group(elem_classes="result-card"):
                prediction_label = gr.Label(label="Predicted Class")
                confidence_md = gr.Markdown(elem_id="confidence-label")
                gr.Markdown("**Top-3 Predictions**")
                top3_df = gr.Dataframe(
                    headers=["Class", "Probability"],
                    interactive=False,
                    wrap=True,
                )

            with gr.Accordion("📋 Full Probability Table (all 10 classes)", open=False):
                full_prob_df = gr.Dataframe(
                    headers=["Class", "Probability"],
                    interactive=False,
                    wrap=True,
                )

    # ---------------- BOTTOM SECTION: Grad-CAM ----------------
    gr.Markdown("---")
    gr.Markdown("### 🔥 Grad-CAM Explainability (ConvNeXtTiny)")
    gr.Markdown(
        "Grad-CAM highlights the regions of the leaf that most influenced "
        "the ConvNeXtTiny model's decision — warmer colors (red/yellow) "
        "indicate higher importance."
    )
    with gr.Row():
        gradcam_original = gr.Image(label="Original", interactive=False)
        gradcam_heatmap = gr.Image(label="Heatmap", interactive=False)
        gradcam_overlay = gr.Image(label="Overlay", interactive=False)

    # ---------------- BOTTOM SECTION: Disease Info ----------------
    gr.Markdown("---")
    gr.Markdown("### 🌱 Disease Information & Recommendations")
    disease_info_md = gr.Markdown()

    gr.Markdown(
        "<div class='footer-note'>"
        "This tool is intended for educational and research demonstration "
        "purposes as part of a final-year thesis project. For confirmed "
        "diagnosis and treatment planning, please consult a local "
        "agricultural extension officer or plant pathologist."
        "</div>"
    )

    # ---------------- Event wiring ----------------
    predict_btn.click(
        fn=run_full_pipeline,
        inputs=[image_input],
        outputs=[
            prediction_label,
            confidence_md,
            top3_df,
            full_prob_df,
            gradcam_original,
            gradcam_heatmap,
            gradcam_overlay,
            disease_info_md,
            error_box,
        ],
        show_progress="full",
    )


if __name__ == "__main__":
    demo.queue(max_size=20).launch()
