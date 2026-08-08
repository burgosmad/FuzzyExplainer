# FuzzyExplainer — Setup Summary

> Date: 2026-07-26

---

## ✅ Project Structure

```
FuzzyExplainer/
├── README.md
├── requirements.txt
├── .gitignore
├── setup_summary.md                    ← this file
├── data/
│   └── README.md
├── notebooks/                          # (ready for Jupyter experiments)
├── src/
│   ├── config.py                       # Centralized hyperparameters
│   ├── data/
│   │   └── dataset.py                  # EmotionDataset + dataloaders
│   ├── models/
│   │   ├── cnn_model.py                # ResNet/VGG with custom head
│   │   └── transformer_model.py        # MiniViT from scratch + torchvision ViT
│   ├── explainers/
│   │   ├── grad_cam.py                 # Grad-CAM with raw score extraction
│   │   ├── attention_extractor.py      # CLS attention + rollout aggregation
│   │   └── fuzzy_explainer.py          # Fuzzy logic on top of both explainers
│   ├── fuzzy/
│   │   └── membership.py               # Triangular fuzzy membership functions
│   └── utils/
│       └── visualization.py            # Grad-CAM, Attention & comparison plots
├── tests/
│   └── test_models.py                  # Forward pass & membership tests
└── results/
    └── README.md
```

---

## ✅ Environment

| Item | Status |
|------|--------|
| **OS** | Windows |
| **Python** | 3.13.2 |
| **PyTorch** | 2.7.1+cu118 |
| **CUDA** | ✅ Available |
| **GPU** | GeForce GTX 1050 Ti |

---

## ✅ Installed Packages

- `torch` / `torchvision` — with CUDA 11.8 support
- `numpy`, `pandas` — data handling
- `opencv-python`, `Pillow`, `scikit-image` — image processing
- `scikit-fuzzy` — fuzzy membership functions
- `matplotlib`, `seaborn` — visualization
- `jupyter`, `ipykernel`, `ipywidgets` — notebooks
- `tqdm` — progress bars
- `scikit-learn` — evaluation metrics
- `einops` — tensor operations for transformers

---

## 📌 Key Files Explained

### `src/config.py`
All hyperparameters in one place: dataset paths, model settings (CNN & Transformer), training config, and fuzzy logic parameters.

### `src/models/cnn_model.py`
- Uses torchvision models (ResNet-18 default)
- Replaces classification head for 7 emotions
- Has `get_cnn_intermediate_layer()` for Grad-CAM target layer detection

### `src/models/transformer_model.py`
- **MiniViT** — a Vision Transformer built from scratch (patch embedding, multi-head self-attention, transformer blocks, CLS token)
- Also supports torchvision ViT (vit_tiny, vit_small)
- Can return attention weights from all layers

### `src/explainers/grad_cam.py`
- Captures forward activations and backward gradients via hooks
- Generates class-discriminative localization maps
- `get_raw_scores()` returns unnormalized values for fuzzy processing

### `src/explainers/attention_extractor.py`
- Extracts attention maps from all Transformer layers
- Supports per-head, average, and rollout aggregation
- `get_raw_scores()` returns raw attention for fuzzy processing

### `src/fuzzy/membership.py`
- Triangular membership functions for **low** / **medium** / **high** importance
- `importance_membership(value)` → `{"low": 0.0, "medium": 0.7, "high": 0.3}`
- `crisp_defuzzify(memberships)` → centroid-based crisp value
- `linguistic_summary(values)` → average membership across an array

### `src/explainers/fuzzy_explainer.py`
- `explain_cnn(grad_cam_map, image_shape)` → divides image into regions (top, bottom, left, right, center) + fuzzy labels per region
- `explain_transformer(attention_scores, grid_shape)` → fuzzy labels per patch
- `compare_models(cnn_exp, transformer_exp)` → fuzzy agreement score + interpretation

### `src/utils/visualization.py`
- `plot_gradcam()` — original image + heatmap overlay + fuzzy labels
- `plot_attention()` — original image + attention overlay + fuzzy labels
- `plot_fuzzy_comparison()` — bar chart comparing CNN vs Transformer

---

## 🚀 Next Steps

1. **Download the dataset** from [Mendeley](https://data.mendeley.com/datasets/dp338mw226/3) and place in `data/`
2. **Create a Jupyter notebook** in `notebooks/` for exploratory data analysis
3. **Train the CNN** model on the emotion dataset
4. **Train the Transformer** (MiniViT) on the same dataset
5. **Run Grad-CAM** on CNN predictions
6. **Extract attention** from Transformer predictions
7. **Apply fuzzy logic** to compare explanations
8. **Generate comparison visualizations**
