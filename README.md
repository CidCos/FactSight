# FactSight: detecting manipulated images

**Work in progress.** A deep learning system that tells whether a photo has been edited, and shows where.

Fake and edited images are cheap to make and expensive to check by hand. FactSight combines what the image looks like with a forensic signal of how it was compressed, so the model can catch edits that the eye misses, and it explains every decision with a heatmap.

---

## How it works

```mermaid
flowchart LR
    I[Input image] --> RGB[RGB channels]
    I --> ELA[Error Level Analysis<br/>4th channel]
    RGB --> M[CNN classifier<br/>ResNet baseline → EfficientNet ensemble]
    ELA --> M
    M --> P[Real / manipulated + confidence]
    M --> G[Grad-CAM heatmap<br/>where the edit is]
    P --> API[FastAPI service]
    G --> API
```

**Error Level Analysis (ELA).** When a JPEG is edited and saved again, the edited areas recompress differently from the rest. ELA re-saves the image at a known quality and measures the difference, which makes those areas stand out.

**Why not ELA alone.** In the analysis notebook, the overlap (IoU) between ELA and the real manipulation masks is low and very uneven between images. ELA helps on some edits and misses others completely. That is why it is fed to the model as an extra channel next to the RGB image, not used as a detector on its own.

## Data

CASIA v2.0: 12,614 images (authentic and tampered), with 5,123 ground-truth masks that mark the edited regions. Images are converted to JPEG, resized and split into train, validation and test sets.

## Status

| Step | Status |
|---|---|
| EDA, preprocessing and train/val/test split | ✅ Done (`01_eda.ipynb`) |
| ELA analysis and ELA as a 4th channel | ✅ Done (`02_ela_analysis.ipynb`) |
| ResNet baseline (RGB + ELA) | 🔜 Next |
| EfficientNet ensemble | Planned |
| Grad-CAM explanations | Planned |
| Error analysis and business case | Planned |
| FastAPI service with Docker | Planned |

## Repository structure

```
notebooks/   EDA, ELA analysis, models, Grad-CAM, error and business analysis
src/         data loading and ELA, models, training, explainability
configs/     training configs (ResNet baseline, EfficientNet)
api/         FastAPI inference service, Dockerfile and tests
business/    market, competitors, business model and risks
```

## Stack

Python · PyTorch · torchvision · Pillow · scikit-learn · pandas · FastAPI · Docker
