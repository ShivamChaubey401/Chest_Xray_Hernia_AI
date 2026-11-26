<div align="center">

# Generative AI-Enhanced Explainable Chest X-Ray Screening

### A research prototype for Hernia-versus-Normal chest X-ray classification with synthetic data augmentation and explainability

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://chest-xray-hernia-ai.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-2C3E50?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/vision/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?style=flat-square&logo=googlegemini&logoColor=white)](https://ai.google.dev/)

**[Open the live application](https://chest-xray-hernia-ai.streamlit.app)** · **[View the repository](https://github.com/ShivamChaubey401/Chest_Xray_Hernia_AI)**

</div>

> [!WARNING]
> **Research prototype only.** This project is for academic and technical exploration. It is not a medical device, has not been clinically validated, and must not be used for diagnosis, treatment decisions, triage, or emergency use. A model probability is not medical certainty.

## Project overview

This project investigates a compact end-to-end workflow for binary classification of **Hernia** versus **Normal** chest radiographs. It combines a DenseNet121-based classifier with selected GAN-generated Hernia training images, Grad-CAM visualizations, heuristic non-radiograph checks, confidence-based borderline handling, and an optional Gemini-generated technical explanation of the existing model output.

The application is intentionally careful about scope: DenseNet121 performs the classification; Gemini is not a second classifier and is instructed not to diagnose or independently interpret the image.

## Research problem and objectives

Hernia is an infrequent class in chest X-ray datasets, making class representation a practical experimental concern. This work evaluates whether selected GAN-generated Hernia candidates can supplement the training set while preserving a real-image held-out test evaluation.

The objectives are to:

- Build a reproducible Hernia-versus-Normal research classifier around DenseNet121.
- Examine GAN-based augmentation as a training-data expansion strategy.
- Make model behavior easier to inspect with class probabilities and Grad-CAM.
- Reject obvious non-radiograph inputs before inference and flag low-confidence outputs as borderline.
- Present the workflow in a conservative, research-only user interface.

## Live demo

The deployed Streamlit prototype is available at **[chest-xray-hernia-ai.streamlit.app](https://chest-xray-hernia-ai.streamlit.app)**.

The live UI shows a prediction for an uploaded image. That single-image confidence is a softmax probability from this model and **is not** the offline test-set accuracy reported later in this document.

## Application screenshots gallery

<p align="center">
  <img src="assets/homepage.png" alt="Application homepage and research performance dashboard" width="49%" />
  <img src="assets/hernia-result.png" alt="Example Hernia prediction screen" width="49%" />
</p>
<p align="center"><em>Left: landing experience and dashboard. Right: an example high-confidence Hernia model output.</em></p>

<p align="center">
  <img src="assets/gradcam.png" alt="Grad-CAM explainability visualization" width="49%" />
  <img src="assets/normal-result.png" alt="Example Normal prediction screen" width="49%" />
</p>
<p align="center"><em>Left: Grad-CAM visualization for an eligible Hernia output. Right: an example Normal model output.</em></p>

<p align="center">
  <img src="assets/borderline-result.png" alt="Borderline prediction example" width="49%" />
  <img src="assets/model-dashboard.png" alt="Prediction probabilities and model dashboard" width="49%" />
</p>
<p align="center"><em>Left: a low-confidence result flagged as ambiguous. Right: probabilities, Grad-CAM gating, and model dashboard.</em></p>

## Features and capabilities

| Capability | Implementation in this project |
| --- | --- |
| Binary inference | DenseNet121 predicts `Hernia` or `Normal` and exposes both class probabilities. |
| Input preparation | Uploaded PNG/JPG/JPEG images are converted to RGB, resized to 224 x 224, tensorized, and ImageNet-normalized. |
| Heuristic input validation | The app checks for excessive colour variation plus implausible grayscale contrast/illumination before inference. It is not an image-quality or clinical validation system. |
| Borderline handling | Outputs below **78%** maximum class confidence are labeled **Ambiguous / Borderline**. This is an application heuristic, not a clinically validated threshold. |
| Explainability | Grad-CAM is generated only for high-confidence Hernia outputs (>=78%). |
| Generative AI explanation | Gemini can generate a constrained technical explanation from supplied prediction values and Grad-CAM status; the X-ray image itself is not sent to Gemini by this code path. |
| Research report | The UI can download a timestamped plain-text screening report with the model output and a research disclaimer. |

## System architecture

```mermaid
flowchart LR
    A["Upload chest X-ray<br/>PNG / JPG / JPEG"] --> B["Basic image checks<br/>size, grayscale & contrast heuristics"]
    B -->|Rejected| X["Explain invalid / non-radiograph input"]
    B -->|Accepted| C["Preprocess<br/>RGB → 224 x 224 → normalize"]
    C --> D["DenseNet121<br/>binary classifier"]
    D --> E["Hernia / Normal probabilities"]
    E --> F{"Maximum confidence<br/>at least 78%?"}
    F -->|No| G["Ambiguous / Borderline<br/>no Grad-CAM"]
    F -->|Yes| Y{"Predicted class?"}
    Y -->|Hernia| H["Grad-CAM on denseblock4<br/>denselayer16.conv2"]
    Y -->|Normal| I["Normal result<br/>no Grad-CAM"]
    G --> J["Optional Gemini technical explanation"]
    H --> J
    I --> J
    J --> K["Downloadable research report"]
```

## Dataset and preprocessing

The following experimental inventory is **project-reported in the supplied research brief**. The runtime repository contains the trained checkpoint and inference code, but not the original training-data split or training notebook; therefore these counts should be interpreted as the project’s experimental record rather than independently reproducible artifacts from this checkout.

| Item | Project-reported value |
| --- | --- |
| Source dataset | NIH ChestX-ray14 |
| Task | Hernia versus Normal binary classification |
| Real-image pool | 227 Hernia + 227 Normal = **454** images |
| Split strategy | Patient-wise 70% train / 15% validation / 15% test, seed 42 |
| Train split | 166 Hernia + 166 Normal = **332** real images |
| Validation split | 32 Hernia + 32 Normal = **64** images |
| Held-out test split | 29 Hernia + 29 Normal = **58** unseen real images |
| Model input | 224 x 224 pixels |

At inference time, the application resizes to 224 x 224 and normalizes with ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.

## GAN-based synthetic data augmentation

Synthetic images are used as a **training-only augmentation experiment**. Evaluation metrics below are explicitly reported on a held-out set of real images.

| Augmentation stage | Project-reported count |
| --- | ---: |
| Generated synthetic Hernia candidates | 600 |
| Rejected candidates | 150 |
| Selected synthetic Hernia images | 450 |
| Mixed training set | 166 real Hernia + 450 synthetic Hernia + 166 Normal = **782** images |

Selection is important: the project does not describe treating every generated sample as valid. This repository does not include the GAN training or selection artifacts, so claims about synthesis quality should not extend beyond the reported experimental setup.

## DenseNet121 model architecture

The deployed checkpoint is loaded into `torchvision.models.densenet121(weights=None)` with this two-class head:

```text
DenseNet121 feature extractor
  → Linear(num_features, 256)
  → ReLU
  → Dropout(p=0.4)
  → Linear(256, 2)  # [Hernia, Normal]
```

Grad-CAM registers hooks on `model.features.denseblock4.denselayer16.conv2`, then renders the visualization only when the selected output is Hernia and meets the confidence gate.

## Training configuration

| Setting | Project-reported value |
| --- | --- |
| Architecture | DenseNet121 with the classifier head above |
| Epochs | 10 |
| Learning rate | 0.0001 |
| Batch size | 16 |
| Training data | Real images plus selected GAN-synthetic Hernia images |

## Experimental results

### Offline held-out test evaluation

These are **offline, held-out real-test-set** results for 58 images — not live application confidence values.

| Metric | Value |
| --- | ---: |
| Test accuracy | **86.21%** (50 / 58 correct) |
| Macro precision | 86.38% |
| Macro recall | 86.21% |
| Macro F1-score | 86.19% |
| Weighted precision | 86.38% |
| Weighted recall | 86.21% |
| Weighted F1-score | 86.19% |

### Precision, recall, F1-score, and accuracy

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| Hernia | 88.89% | 82.76% | 85.71% | 29 |
| Normal | 83.87% | 89.66% | 86.67% | 29 |
| Macro average | 86.38% | 86.21% | 86.19% | 58 |
| Weighted average | 86.38% | 86.21% | 86.19% | 58 |

### Confusion matrix

Rows are actual classes; columns are predicted classes. Class order is `[Hernia, Normal]`.

| Actual / Predicted | Hernia | Normal |
| --- | ---: | ---: |
| Hernia | 24 | 5 |
| Normal | 3 | 26 |

This corresponds to 24 correctly classified Hernia examples and 26 correctly classified Normal examples. Five Hernia examples were predicted as Normal, while three Normal examples were predicted as Hernia.

### Baseline vs GAN-augmented comparison

| Validation experiment | Accuracy |
| --- | ---: |
| Real-only DenseNet121 | 84.38% |
| GAN-augmented DenseNet121 | **85.94%** |
| Reported difference | **+1.56 percentage points** |

This comparison is a project-reported validation result. It is promising but not sufficient to establish generalization, clinical usefulness, or causality from synthetic augmentation.

### Dashboard metric note

The live dashboard intentionally displays the verified **86.21%** test accuracy but `N/A` for Precision, Recall, and F1 because the application does not load a test-prediction artifact at runtime. The class-level report above is documented separately as the offline evaluation record; it does not mean those dashboard cards are populated.

## Evolution matrix

The table below summarizes the documented progression of the research prototype from baseline classification to the deployed explainable application, based on project-reported experiments and repository artifacts.

| Stage | Focus | Key components / changes | Verified / project-reported outcome |
| --- | --- | --- | --- |
| **1. Baseline classifier** | Real-only DenseNet121 | Patient-wise 70/15/15 split of 454 NIH ChestX-ray14 images (seed 42); DenseNet121 with `Linear(num_features, 256) -> ReLU -> Dropout(0.4) -> Linear(256, 2)` head; 10 epochs, LR `0.0001`, batch size `16`. | **84.38%** project-reported validation accuracy. |
| **2. GAN-augmented training** | Class-imbalance mitigation | Generated 600 synthetic Hernia candidates, rejected 150, and selected 450 to form a 782-image mixed training set (166 real Hernia + 450 synthetic Hernia + 166 Normal). | **85.94%** validation accuracy (+1.56 pp); **86.21%** offline held-out test accuracy (50 / 58, macro F1 **86.19%**). |
| **3. Local inference & verification** | Reproducible checkpoint use | Added `verify_model.py` for checkpoint loading checks (`models/densenet121_mixed_best.pth`) and `predict_cli.py` for interactive command-line inference. | Confirmed CPU/CUDA checkpoint loading and single-image CLI probability output. |
| **4. Streamlit research prototype** | Explainability & safety gating | Built `app.py` with OOD color/contrast/illumination heuristics, 78% borderline confidence threshold, Grad-CAM (`denseblock4.denselayer16.conv2`) for high-confidence Hernia outputs, and `.txt` report download. | End-to-end interactive screening UI with conservative gating for non-radiograph and low-confidence inputs. |
| **5. Deployed AI-assisted dashboard** | Technical explanation & cloud hosting | Added optional Gemini technical explanation (`google-genai`, supplied values only), Research Performance Dashboard (`86.21%` test accuracy; `N/A` for unpopulated runtime metrics), `.devcontainer`, and Streamlit Community Cloud deployment. | Live public prototype at [chest-xray-hernia-ai.streamlit.app](https://chest-xray-hernia-ai.streamlit.app). |

## Grad-CAM explainability

Grad-CAM is a model-explainability visualization: warm regions indicate areas that contributed relatively more strongly to the selected model output. It is not a localization label, proof of disease, or clinical explanation.

The application renders Grad-CAM only when:

- the predicted class is `Hernia`, and
- maximum model confidence is at least 78%.

For Normal or borderline outputs, heatmap generation is intentionally skipped.

## OOD validation and borderline handling

The app performs lightweight pre-inference checks for non-radiograph-like inputs, including RGB-channel variation and grayscale intensity distribution. An input can be rejected for obvious colour or low-contrast/invalid-illumination characteristics. These checks do not establish that an image is diagnostically suitable or in-distribution.

A maximum softmax confidence below 78% produces an **Ambiguous / Borderline** state. It is a conservative interface behavior for uncertain outputs, not a calibrated clinical risk score.

## Technology stack

| Area | Technology |
| --- | --- |
| Application UI | Streamlit |
| Deep learning | PyTorch, Torchvision |
| Backbone | DenseNet121 |
| Image handling | Pillow, NumPy |
| Explainability visualization | Matplotlib, Grad-CAM implementation |
| Optional technical explanation | Google Gemini API (`google-genai`) |
| Deployment | Streamlit Community Cloud |

## Project structure

```text
Chest_Xray_Hernia_AI/
├── app.py                         # Streamlit research interface and inference path
├── predict_cli.py                 # Interactive command-line inference utility
├── verify_model.py                # Checkpoint loading verification utility
├── requirements.txt               # Runtime dependencies
├── models/
│   └── densenet121_mixed_best.pth # Trained DenseNet121 checkpoint
├── assets/
│   ├── homepage.png
│   ├── hernia-result.png
│   ├── gradcam.png
│   ├── normal-result.png
│   ├── borderline-result.png
│   └── model-dashboard.png
└── README.md
```

## Installation and local execution

```bash
git clone https://github.com/ShivamChaubey401/Chest_Xray_Hernia_AI.git
cd Chest_Xray_Hernia_AI

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Optional Gemini configuration

The core DenseNet121 result is available without Gemini. To enable the optional technical explanation, configure `GEMINI_API_KEY` using a Streamlit secret or an environment variable. Do not commit keys.

```toml
# .streamlit/secrets.toml (local only; keep private)
GEMINI_API_KEY = "your-key-here"
```

## Streamlit Community Cloud deployment

1. Push the repository to GitHub without datasets, local environments, secrets, or private patient data.
2. In Streamlit Community Cloud, create an app from `ShivamChaubey401/Chest_Xray_Hernia_AI` on the `main` branch.
3. Set `app.py` as the entry point.
4. Add `GEMINI_API_KEY` only through the platform’s private secrets management if the optional explanation feature is required.
5. Verify that the model checkpoint is present in `models/densenet121_mixed_best.pth` before deployment.

## Limitations and future scope

- The reported held-out test set contains only **58** real images; it is too small to establish robust generalization.
- The original training data, GAN samples, selection protocol, and training logs are not included in this runtime checkout, limiting independent reproduction of the reported experiment.
- There is no reported external validation, prospective evaluation, calibration study, demographic subgroup analysis, or clinical reader study.
- The input filter is heuristic and can neither guarantee OOD rejection nor assess image quality for medical use.
- GAN augmentation can introduce artifacts, bias, or distribution shift; its reported validation improvement needs replication under stronger evaluation.
- Grad-CAM indicates model-associated importance, not pathology location or causality.
- A future research program should prioritize larger multi-site held-out datasets, patient-level leakage audits, confidence calibration, error analysis, reproducible training artifacts, external validation, and expert clinical review.

## Research disclaimer

This repository is an academic AI research prototype. It is **not** clinically validated, medically certified, or approved for diagnostic use. Do not use it to make, support, or replace medical decisions. Users should seek qualified clinical assessment for health concerns.

## References

1. Wang, X. et al. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* CVPR 2017. [Paper](https://arxiv.org/abs/1705.02315)
2. Huang, G. et al. *Densely Connected Convolutional Networks.* CVPR 2017. [Paper](https://arxiv.org/abs/1608.06993)
3. Selvaraju, R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017 / IJCV 2019. [Paper](https://arxiv.org/abs/1610.02391)

---

<div align="center">
  Built as a research portfolio artifact for transparent, conservative medical-AI experimentation.<br />
  <strong>Not for clinical use.</strong>
</div>

