---
title: Tomato Leaf Disease Classifier
emoji: 🍃
colorFrom: green
colorTo: indigo
sdk: gradio
sdk_version: 5.35.0
python_version: 3.11
app_file: app.py
pinned: false
license: mit
---

# 🍃 Tomato Leaf Disease Classification — Ensemble Deep Learning Diagnostic Platform

An AI-powered web application for classifying tomato leaf diseases, built as
part of a final-year thesis project. The system combines three deep learning
backbones in a **weighted ensemble**, uses **Test-Time Augmentation (TTA)**
for more robust predictions, and provides **Grad-CAM** visual explainability
so users can see *why* the model made its decision.

## 🧠 Model Architecture

| Component | Details |
|---|---|
| Backbone 1 | MobileNetV3Large (transfer learning, two-stage fine-tuning) |
| Backbone 2 | ConvNeXtTiny (transfer learning, two-stage fine-tuning) |
| Backbone 3 | EfficientNetV2S (transfer learning, two-stage fine-tuning) |
| Input size | 224 × 224 × 3 |
| Classes | 10 tomato leaf conditions |
| Augmentation | 8-view Test-Time Augmentation per model |
| Ensemble | Weighted soft-voting: 0.40 ConvNeXtTiny + 0.20 MobileNetV3Large + 0.40 EfficientNetV2S |
| Explainability | Grad-CAM (computed on the ConvNeXtTiny branch) |

## 🔬 Test-Time Augmentation (TTA)

Each uploaded image is expanded into 8 views before being passed through
each model, and the resulting probability vectors are averaged:

1. Original image
2. Horizontal flip
3. Vertical flip
4. Rotation 90°
5. Rotation 180°
6. Rotation 270°
7. Center crop (resize to 256×256 → center crop to 224×224)
8. Flipped center crop

```
P_TTA = (1/N) * Σ Pi   where N = 8
```

## ⚖️ Weighted Ensemble

```
P_ensemble = 0.40 × ConvNeXtTiny + 0.20 × MobileNetV3Large + 0.40 × EfficientNetV2S
Final prediction = argmax(P_ensemble)
```

If one of the three model files fails to load, the app automatically
renormalizes the remaining weights so it can still serve predictions, and
displays a visible warning in the UI.

## 🩺 Detected Classes

1. Bacterial Spot
2. Early Blight
3. Late Blight
4. Leaf Mold
5. Septoria Leaf Spot
6. Two-Spotted Spider Mite Damage
7. Target Spot
8. Tomato Yellow Leaf Curl Virus (TYLCV)
9. Tomato Mosaic Virus (ToMV)
10. Healthy

## 📁 Project Structure

```
.
├── app.py              # Gradio Blocks UI and orchestration
├── utils.py             # Model loading, preprocessing, TTA, ensemble logic
├── gradcam.py            # Grad-CAM heatmap + overlay generation
├── disease_info.py        # Disease knowledge base (symptoms/causes/treatments)
├── requirements.txt
├── README.md
└── models/
    ├── mobilenetv3.keras
    ├── convnext_tiny.keras
    └── efficientnetv2s.keras
```

## 🚀 Deployment Instructions (Hugging Face Spaces)

1. **Create a new Space**
   - Go to [huggingface.co/new-space](https://huggingface.co/new-space)
   - Choose **Gradio** as the SDK
   - Select a hardware tier (CPU Basic is sufficient; CPU Upgrade or a small
     GPU tier will reduce inference latency for the ensemble + TTA pipeline)

2. **Upload the project files**
   - Upload `app.py`, `utils.py`, `gradcam.py`, `disease_info.py`,
     `requirements.txt`, and this `README.md` to the root of the Space
   - Create a `models/` folder and upload the three trained model files:
     - `models/mobilenetv3.keras`
     - `models/convnext_tiny.keras`
     - `models/efficientnetv2s.keras`
   - Model files can be uploaded via the web UI, `git lfs`, or the
     `huggingface_hub` Python client (recommended for files over ~50MB —
     Spaces uses Git LFS automatically for large binary files)

3. **Verify the YAML configuration block**
   - The front-matter at the top of this README (between the `---` markers)
     is required by Hugging Face Spaces to configure the SDK and entry point.
     Do not remove it.

4. **Wait for the build**
   - The Space will automatically install `requirements.txt` and launch
     `app.py`. Check the **Logs** tab if the build fails.

5. **Confirm models loaded correctly**
   - On startup, the app logs which models loaded successfully. If a model
     file is missing or corrupted, the UI will display a startup error
     banner instead of crashing.

## 💻 Running Locally

```bash
git clone <your-space-or-repo-url>
cd tomato-disease-app
pip install -r requirements.txt

# Place your trained model files in models/:
#   models/mobilenetv3.keras
#   models/convnext_tiny.keras
#   models/efficientnetv2s.keras

python app.py
```

The app will be available at `http://127.0.0.1:7860`.

## ⚠️ Disclaimer

This tool is intended for **educational and research demonstration
purposes** as part of an academic thesis project. Predictions should not be
treated as a substitute for professional plant pathology diagnosis. For
confirmed diagnosis and treatment planning, consult a local agricultural
extension officer or licensed plant pathologist.

## 📄 License

MIT License — see model and dataset licenses separately for any
restrictions on the underlying training data (e.g. PlantVillage-derived
datasets).
