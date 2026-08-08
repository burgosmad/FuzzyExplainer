# FuzzyExplainer

**Explaining Emotion Recognition in CNNs and Vision Transformers with Fuzzy Logic Interpretability**

A deep-learning + explainable-AI project that trains a **CNN (ResNet-18)** and a **Vision Transformer** on the FER2013 emotion dataset, then explains *why* each model classified an emotion using **Grad-CAM**, **attention maps**, and **fuzzy membership functions** to produce human-readable, linguistic explanations.

## ✨ Features

- 🧠 **Two model families**: a ResNet-18 CNN and a ViT (pretrained `vit_b_16` + from-scratch MiniViT)
- 🔍 **Explainability**: Grad-CAM heatmaps for CNNs; attention-map extraction & rollout aggregation for Transformers
- 🧩 **Fuzzy logic**: triangular membership functions (low / medium / high) → per-region linguistic explanations
- 📊 **Comparative analysis**: CNN vs. Transformer feature focus + fuzzy agreement
- 🧪 **Reproducible** training & evaluation scripts, unit tests, and a demo notebook

## 📁 Project Structure

```
FuzzyExplainer/
├── src/                    # Source code
│   ├── data/               # Dataset loading & preprocessing
│   ├── models/             # CNN & Transformer model definitions
│   ├── explainers/         # Grad-CAM, Attention extraction, Fuzzy explainer
│   ├── fuzzy/              # Fuzzy membership functions & logic
│   ├── utils/              # Visualization helpers
│   └── config.py           # Configuration & hyperparameters
├── train_cnn.py            # Train the CNN
├── train_transformer.py    # Train the Vision Transformer
├── evaluate_model.py       # Evaluate CNN on the test set
├── evaluate_transformer.py # Evaluate Transformer on the test set
├── notebooks/              # Demo notebook
├── examples/               # Sample result images (Grad-CAM, attention, fuzzy)
├── tests/                  # Unit tests
├── requirements.txt
└── README.md
```

## 🚀 Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## 📦 Dataset

This project uses the **FER2013** facial-expression dataset (7 emotions: angry, disgust, fear, happy, sad, surprise, neutral).

1. Download FER2013 from [Mendeley](https://data.mendeley.com/datasets/dp338mw226/3)
2. Organize the images into the expected layout:

```
data/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/                  # same 7 emotion folders
```

## 🏋️ Training

```bash
# Train the CNN (ResNet-18)
python train_cnn.py

# Train the Vision Transformer
python train_transformer.py
```

- Hyperparameters (model, epochs, batch size, learning rate) live in `src/config.py`
- Best checkpoints are saved to `results/` (e.g., `best_cnn_model.pth`, `best_vit_b_16_model.pth`)

## 📈 Evaluation

```bash
python evaluate_model.py          # CNN: accuracy, F1, per-class report, confusion matrix, Grad-CAM
python evaluate_transformer.py    # Transformer: same outputs + attention/fuzzy analysis
```

## 🧠 Explainability

- **Grad-CAM** (`src/explainers/grad_cam.py`) — class-discriminative heatmaps for the CNN
- **Attention maps** (`src/explainers/attention_extractor.py`) — per-head & rollout attention for the Transformer
- **Fuzzy explainer** (`src/explainers/fuzzy_explainer.py`) — converts heatmaps/attention into linguistic labels (low/medium/high) per facial region

## 📊 Results (test set)

| Model | Test Accuracy |
|---|---|
| CNN (ResNet-18) | 69.30% |
| Transformer (MiniViT, from scratch) | 50.32% |
| Transformer (ViT-B/16, pretrained) | *fine-tuning* |

## 🖼️ Examples

Attention map from the Transformer:
![Attention sample](examples/attention_sample_0.png)

CNN confusion matrix:
![CNN confusion matrix](examples/cnn_confusion_matrix.png)

Fuzzy region-by-region comparison (Transformer):
![Transformer fuzzy comparison](examples/transformer_fuzzy_comparison.png)

## 💾 Model Weights

Model checkpoints are **not** committed to the repo (they exceed GitHub's size limits). Download them from:

- CNN (ResNet-18): `best_cnn_model.pth` — *link TBD*
- Transformer (ViT-B/16 pretrained): `best_vit_b_16_model.pth` — *link TBD*

## 📄 License

MIT

