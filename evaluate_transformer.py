"""
Evaluate the trained best_transformer_model.pth on the test dataset.

Produces the SAME outputs as the CNN notebook evaluation, saved to
results/Transformer/:
  - notebook_evaluation_report.txt    (accuracy, F1, per-class report, confusion matrix)
  - notebook_confusion_matrix.png
  - notebook_attention_grid.png       (transformer analog of Grad-CAM grid)
  - notebook_fuzzy_comparison.png     (fuzzy region-by-region comparison)
  - notebook_fuzzy_summary.txt        (fuzzy linguistic analysis)
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)
from skimage.transform import resize

from src.data.dataset import get_dataloaders, EMOTIONS
from src.models.transformer_model import create_transformer_model
from src.explainers.attention_extractor import AttentionExtractor
from src.explainers.fuzzy_explainer import FuzzyExplainer
from src.config import config


PROJECT_ROOT = Path(__file__).parent
# Model-specific output folder (e.g. results/Transformer/vit_b_16/) so the
# from-scratch MiniViT results in results/Transformer/ are preserved.
SAVE_DIR = PROJECT_ROOT / config.training.save_dir / "Transformer" / config.transformer.model_name

# Grid of attention patches (224x224 image, 16x16 patches)
GRID_H = GRID_W = 224 // config.transformer.patch_size


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    return device


@torch.no_grad()
def evaluate_model(model, loader, device):
    """Run model on the full test set and return predictions & labels."""
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        all_preds.append(preds.cpu())
        all_labels.append(labels)

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    return all_preds, all_labels


def attention_to_image(attention_map, image_shape):
    """Resize a 1D patch attention map to image dimensions (H, W)."""
    attn_2d = attention_map.reshape(GRID_H, GRID_W)
    return resize(attn_2d, image_shape, mode="reflect", anti_aliasing=True)


def explain_attention_regions(attention_map, fuzzy):
    """
    Convert a patch attention map into a fuzzy explanation over the
    5 semantic face regions (top/bottom/left/right/center), matching
    the CNN fuzzy summary format.
    """
    attn_2d = attention_map.reshape(GRID_H, GRID_W)

    regions = {
        "top": attn_2d[: GRID_H // 2, :],
        "bottom": attn_2d[GRID_H // 2:, :],
        "left": attn_2d[:, : GRID_W // 2],
        "right": attn_2d[:, GRID_W // 2:],
        "center": attn_2d[GRID_H // 4: 3 * GRID_H // 4, GRID_W // 4: 3 * GRID_W // 4],
    }

    region_scores = {}
    for name, values in regions.items():
        mean_importance = float(np.mean(values))
        membership = fuzzy.importance_membership(mean_importance)
        region_scores[name] = {
            "raw_score": mean_importance,
            "fuzzy_membership": membership,
            "dominant_label": max(membership, key=membership.get),
        }

    global_membership = fuzzy.importance_membership(float(np.mean(attention_map)))
    concentration = FuzzyExplainer._compute_concentration(attn_2d)

    return {
        "regions": region_scores,
        "dominant_label": max(global_membership, key=global_membership.get),
        "attention_concentration": concentration,
    }


def plot_confusion_matrix(cm, save_path):
    """Plot and save a confusion matrix."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=EMOTIONS, yticklabels=EMOTIONS,
    )
    plt.title("Confusion Matrix — Emotion Classification (Transformer)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved: {save_path.name}")


def save_attention_grid(model, test_loader, device, save_path, num_samples=8):
    """Save a 2-row grid: original images (top) vs attention overlay (bottom)."""
    attention_extractor = AttentionExtractor(model)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    denormalize = lambda x: torch.clamp(x * std + mean, 0, 1)

    images, labels = next(iter(test_loader))
    images, labels = images[:num_samples].to(device), labels[:num_samples]

    model.eval()
    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(dim=1)

    fig, axes = plt.subplots(2, num_samples, figsize=(2 * num_samples + 2, 6))
    for i in range(num_samples):
        img_np = denormalize(images[i]).permute(1, 2, 0).cpu().numpy()
        attn_map = attention_extractor.aggregate_attention(images[i].unsqueeze(0))
        attn_resized = attention_to_image(attn_map, img_np.shape[:2])

        axes[0, i].imshow(img_np)
        axes[0, i].set_title(f"{EMOTIONS[labels[i]]}", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(img_np)
        axes[1, i].imshow(attn_resized, cmap="viridis", alpha=0.5)
        color = "green" if preds[i] == labels[i] else "red"
        status = "OK" if preds[i] == labels[i] else "WRONG"
        axes[1, i].set_title(f"{status} -> {EMOTIONS[preds[i]]}", fontsize=9, color=color)
        axes[1, i].axis("off")

    fig.suptitle(
        "Transformer Attention — Original (top) vs Attention Map (bottom)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {save_path.name}")


def save_fuzzy_comparison(model, test_loader, device, save_path, num_samples=4):
    """Save a 4x4 grid: original | attention | fuzzy regions | fuzzy text."""
    attention_extractor = AttentionExtractor(model)
    fuzzy_explainer = FuzzyExplainer()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    denormalize = lambda x: torch.clamp(x * std + mean, 0, 1)

    colors_map = {"low": "blue", "medium": "gold", "high": "red"}
    rgb_map = {"blue": (0, 0, 1), "gold": (1, 0.84, 0), "red": (1, 0, 0)}

    images, labels = next(iter(test_loader))
    images, labels = images[:num_samples].to(device), labels[:num_samples]

    model.eval()
    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(dim=1)

    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
    for i in range(num_samples):
        attn_map = attention_extractor.aggregate_attention(images[i].unsqueeze(0))
        fuzzy_result = explain_attention_regions(attn_map, fuzzy_explainer.fuzzy)
        fuzzy_labels = {
            k: v["dominant_label"] for k, v in fuzzy_result["regions"].items()
        }

        img_np = denormalize(images[i]).permute(1, 2, 0).cpu().numpy()
        is_correct = preds[i] == labels[i]
        status = "OK" if is_correct else "WRONG"
        title = f"[{status}] True: {EMOTIONS[labels[i]]} -> {EMOTIONS[preds[i]]}"

        # Original
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(title, fontsize=10)
        axes[i, 0].axis("off")

        # Attention overlay
        attn_resized = attention_to_image(attn_map, img_np.shape[:2])
        axes[i, 1].imshow(img_np)
        axes[i, 1].imshow(attn_resized, cmap="viridis", alpha=0.5)
        axes[i, 1].set_title("Attention", fontsize=10)
        axes[i, 1].axis("off")

        # Fuzzy regions colored by label
        H, W, _ = img_np.shape
        region_overlay = np.zeros((H, W, 3))
        region_map = {
            "top": (0, H // 2, 0, W),
            "bottom": (H // 2, H, 0, W),
            "left": (0, H, 0, W // 2),
            "right": (0, H, W // 2, W),
        }
        for rname, (y1, y2, x1, x2) in region_map.items():
            color_name = fuzzy_labels.get(rname, "low")
            rgb = rgb_map.get(color_name, (0.5, 0.5, 0.5))
            region_overlay[y1:y2, x1:x2] = rgb
        axes[i, 2].imshow(img_np * 0.5 + region_overlay * 0.5)
        axes[i, 2].set_title("Fuzzy Regions", fontsize=10)
        axes[i, 2].axis("off")

        # Fuzzy text summary
        axes[i, 3].axis("off")
        text = "\n".join([f"{r}: {l}" for r, l in fuzzy_labels.items()])
        axes[i, 3].text(
            0.1, 0.5, text, fontsize=11, verticalalignment="center",
            family="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    fig.suptitle("FuzzyExplainer: Region-by-Region Analysis (Transformer)", fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {save_path.name}")


def save_fuzzy_summary(model, test_loader, device, save_path, num_samples=4):
    """Write a fuzzy analysis summary text file, matching the CNN format."""
    attention_extractor = AttentionExtractor(model)
    fuzzy_explainer = FuzzyExplainer()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    denormalize = lambda x: torch.clamp(x * std + mean, 0, 1)

    images, labels = next(iter(test_loader))
    images, labels = images[:num_samples].to(device), labels[:num_samples]

    model.eval()
    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(dim=1)

    lines = []
    lines.append("FuzzyExplainer — Fuzzy Analysis Summary (Transformer)")
    lines.append("=" * 50)
    lines.append("")

    for i in range(num_samples):
        attn_map = attention_extractor.aggregate_attention(images[i].unsqueeze(0))
        f_res = explain_attention_regions(attn_map, fuzzy_explainer.fuzzy)
        is_correct = preds[i] == labels[i]

        lines.append(
            f"Sample #{i}: True={EMOTIONS[labels[i]]}, "
            f"Pred={EMOTIONS[preds[i]]} "
            f"({'CORRECT' if is_correct else 'WRONG'})"
        )
        lines.append(f"  Global focus: {f_res['dominant_label']}")
        lines.append(f"  Concentration: {f_res['attention_concentration']:.3f}")
        for rname, info in f_res["regions"].items():
            m = info["fuzzy_membership"]
            lines.append(
                f"  {rname:>8s}: score={info['raw_score']:.3f}  "
                f"L:{m['low']:.2f} M:{m['medium']:.2f} H:{m['high']:.2f} "
                f"-> [{info['dominant_label']}]"
            )
        lines.append("")

    save_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"✓ Saved: {save_path.name}")


def main():
    device = get_device()

    # ── 1. Load test data ──────────────────────────────────────────────
    print("\n📦 Loading test dataset...")
    _, _, test_loader = get_dataloaders(
        data_dir=str(PROJECT_ROOT / config.dataset.data_dir),
        batch_size=config.dataset.batch_size,
        val_split=config.dataset.val_split,
        num_workers=config.dataset.num_workers,
        random_seed=config.dataset.random_seed,
    )
    print(f"   Test samples: {len(test_loader.dataset)}")

    # ── 2. Load model ──────────────────────────────────────────────────
    print(f"\n🧠 Loading Transformer model: {config.transformer.model_name}")
    model = create_transformer_model(
        model_name=config.transformer.model_name,
        num_classes=config.transformer.num_classes,
        pretrained=config.transformer.pretrained,
    )

    model_path = (
        PROJECT_ROOT / config.training.save_dir
        / f"best_{config.transformer.model_name}_model.pth"
    )
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("   Make sure you've run train_transformer.py first.")
        return

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    print(f"   ✓ Loaded weights from: {model_path}")

    # ── 3. Run evaluation ──────────────────────────────────────────────
    print("\n📊 Evaluating on test set...")
    all_preds, all_labels = evaluate_model(model, test_loader, device)

    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")
    cm = confusion_matrix(all_labels, all_preds)

    print(f"\n   Accuracy :  {accuracy:.4f}  ({accuracy * 100:.2f}%)")
    print(f"   F1 (macro):   {f1_macro:.4f}")
    print(f"   F1 (weighted): {f1_weighted:.4f}")

    print("\n📋 Per-class classification report:")
    report = classification_report(all_labels, all_preds, target_names=EMOTIONS, digits=4)
    print(report)

    # ── 4. Create output directory ─────────────────────────────────────
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # ── 5. Save all outputs ────────────────────────────────────────────
    print(f"\n💾 Saving outputs to: {SAVE_DIR}\n")

    # 5a. Evaluation report
    report_path = SAVE_DIR / "notebook_evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("FuzzyExplainer — Notebook Evaluation Report\n")
        f.write(f"Model: {config.transformer.model_name}\n")
        f.write("Weights: best_transformer_model.pth\n")
        f.write(f"Device: {device}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Accuracy:      {accuracy:.4f}  ({accuracy * 100:.2f}%)\n")
        f.write(f"F1 (macro):    {f1_macro:.4f}\n")
        f.write(f"F1 (weighted): {f1_weighted:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(all_labels, all_preds, target_names=EMOTIONS, digits=4))
        f.write("\n\nConfusion Matrix:\n")
        f.write(np.array2string(cm))
    print(f"✓ Saved: {report_path.name}")

    # 5b. Confusion matrix
    plot_confusion_matrix(cm, SAVE_DIR / "notebook_confusion_matrix.png")

    # 5c. Attention grid
    print("\n🔍 Generating attention visualizations...")
    save_attention_grid(model, test_loader, device, SAVE_DIR / "notebook_attention_grid.png")

    # 5d. Fuzzy comparison
    save_fuzzy_comparison(model, test_loader, device, SAVE_DIR / "notebook_fuzzy_comparison.png")

    # 5e. Fuzzy summary
    save_fuzzy_summary(model, test_loader, device, SAVE_DIR / "notebook_fuzzy_summary.txt")

    print(f"\n✅ Evaluation complete! Outputs saved to: {SAVE_DIR}/")
    print("   Files:")
    for f in sorted(SAVE_DIR.glob("notebook_*")):
        print(f"     - {f.name}")


if __name__ == "__main__":
    main()
