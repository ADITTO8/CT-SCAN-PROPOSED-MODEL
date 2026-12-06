# Kidney CT Classifier: ResNet50 (Proposed) + Grad-CAM

[![Live Demo on Hugging Face](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-blue?style=for-the-badge)](https://huggingface.co/spaces/dddddddddddkhbvhb/kidney-ct-classifier)

A web app that classifies kidney CT images into four classes (**Normal, Cyst, Tumor, Stone**) using the
proposed **ResNet50** model, and shows a **Grad-CAM** heatmap for each prediction.

## 🔗 Live Demo
**Try it here:** https://huggingface.co/spaces/dddddddddddkhbvhb/kidney-ct-classifier

Direct app link (full screen): https://dddddddddddkhbvhb-kidney-ct-classifier.static.hf.space

## Features
- Upload a CT image by drag and drop or the file picker
- Predicted class, confidence, and probabilities for all four classes
- Grad-CAM heatmap of the image region the model relied on
- Non-CT images (colour photos, charts, screenshots, blank images) are rejected
- Runs fully in the browser with [ONNX Runtime Web](https://onnxruntime.ai/). No server needed, and images never leave the user's device

## Model performance (held-out test set, 1,699 images)
| Metric | Value |
|---|---|
| Accuracy | 99.47% |
| Macro precision | 99.67% |
| Macro recall | 99.01% |
| Macro F1 | 99.34% |
| MCC | 0.9922 |
| Macro ROC-AUC | 99.99% |

ResNet50 was selected from five CNNs (ResNet50, DenseNet121, EfficientNetV2-S, ConvNeXt-Tiny, MobileNetV3-Large)
using the validation set only.

## Project structure
```
index.html          Page layout
static/style.css    Styling
static/app.js       CT image check, preprocessing, ONNX inference, Grad-CAM overlay
static/model.onnx   ResNet50 (outputs class probabilities + per-class Grad-CAM maps)
```

## How it works
1. The image is checked for CT-like properties (grayscale, dark background, body region). Other images are rejected.
2. It is resized to 224 × 224 and normalised with ImageNet mean and std.
3. The ONNX model returns softmax probabilities for the four classes.
4. Grad-CAM: ResNet50 ends with global average pooling and one linear layer, so the Grad-CAM weights equal the
   classifier weights. The model outputs the class activation maps from `layer4` (7 × 7). The browser upsamples
   the map for the predicted class to 224 × 224 and overlays it with a jet colour map.

## Run locally
Any static file server works, for example:
```
python -m http.server 8000
```
Then open http://localhost:8000

## Deploy
- **Hugging Face Spaces:** create a Space with the *Static* SDK and upload these files.
- **GitHub Pages:** Settings → Pages → deploy from the `main` branch, root folder.

## Disclaimer
For research and education only. This is not a medical device and must not be used for diagnosis.
