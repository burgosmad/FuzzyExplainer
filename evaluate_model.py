"""
Evaluate the trained best_cnn_model.pth on the test dataset.
Produces accuracy, per-class metrics, confusion matrix, and Grad-CAM visualizations.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

from src.data.dataset import get_dataloaders, EMOTIONS
from src.models.cnn_model import create_cnn_model, get_cnn_intermediate_layer
from src.explainers.grad_cam import GradCAM
from src.explainers.fuzzy_explainer import FuzzyExplainer
from src.config import config


@torch.no_grad()
def test_model(model, test_loader, device):
    """Run the model on the full test set and return predictions & labels."""
    model.eval()
    all_preds = []
    all_labels = []
    all_logits = []

    for images, labels in tqdm(test_loader, desc="Testing"):
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)

        all_preds.append(preds.cpu())
        all_labels.append(labels)
        all_logits.append(outputs.cpu())

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_logits = torch.cat(all_logits).numpy()

    return all_preds, all_labels, all_logits


def plot_confusion_matrix(cm, save_path):
    """Plot and save a confusion matrix."""
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTIONS,
        yticklabels=EMOTIONS,
    )
    plt.title("Confusion Matrix — Emotion Classification")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix: {save_path}")


def run_gradcam_on_misclassified(
    model, test_loader, device, gradcam, fuzzy_explainer, num_samples=10
):
    """Run Grad-CAM on a mix of correct and misclassified samples."""
    from src.utils.visualization import plot_gradcam

    model.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    denormalize = lambda x: torch.clamp(x * std + mean, 0, 1)

    correct_samples = []
    incorrect_samples = []

    # Collect correct and incorrect examples
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            outputs = model(images)
            preds = outputs.argmax(dim=1)

        for i in range(len(images)):
            if preds[i] == labels[i] and len(correct_samples) < num_samples // 2:
                correct_samples.append((images[i].unsqueeze(0), labels[i].item(), preds[i].item()))
            elif preds[i] != labels[i] and len(incorrect_samples) < num_samples // 2:
                incorrect_samples.append((images[i].unsqueeze(0), labels[i].item(), preds[i].item()))

        if len(correct_samples) >= num_samples // 2 and len(incorrect_samples) >= num_samples // 2:
            break

    all_samples = correct_samples + incorrect_samples

    for idx, (img, true_label, pred_label) in enumerate(all_samples):
        heatmap = gradcam.generate(img)
        fuzzy_result = fuzzy_explainer.explain_cnn(heatmap, (224, 224))
        fuzzy_labels = {
            k: v["dominant_label"]
            for k, v in fuzzy_result["regions"].items()
        }

        img_np = denormalize(img[0]).permute(1, 2, 0).cpu().numpy()
        is_correct = true_label == pred_label
        status = "✓ Correct" if is_correct else "✗ Misclassified"

        fig = plot_gradcam(
            image=(img_np * 255).astype(np.uint8),
            heatmap=heatmap,
            fuzzy_labels=fuzzy_labels,
            title=f"{status} | True: {EMOTIONS[true_label]} | Pred: {EMOTIONS[pred_label]}",
        )
        save_path = Path(config.training.save_dir) / f"eval_gradcam_{idx}_{'correct' if is_correct else 'misclassified'}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {save_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # ── 1. Load test data ──────────────────────────────────────────────
    print("\n📦 Loading test dataset...")
    # We only need the test loader — reuse get_dataloaders but ignore train/val
    _, _, test_loader = get_dataloaders(
        data_dir=config.dataset.data_dir,
        batch_size=config.dataset.batch_size,
        val_split=config.dataset.val_split,
        num_workers=config.dataset.num_workers,
        random_seed=config.dataset.random_seed,
    )
    print(f"   Test samples: {len(test_loader.dataset)}")

    # ── 2. Load model ──────────────────────────────────────────────────
    print(f"\n🧠 Loading CNN model: {config.cnn.model_name}")
    model = create_cnn_model(
        model_name=config.cnn.model_name,
        num_classes=config.cnn.num_classes,
        pretrained=False,  # We load our own weights
        freeze_backbone=False,
    )

    model_path = Path(config.training.save_dir) / "best_cnn_model.pth"
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("   Make sure you've run train_cnn.py first.")
        return

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    print(f"   ✓ Loaded weights from: {model_path}")

    # ── 3. Run evaluation ──────────────────────────────────────────────
    print("\n📊 Evaluating on test set...")
    all_preds, all_labels, all_logits = test_model(model, test_loader, device)

    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")

    print(f"\n   Accuracy :  {accuracy:.4f}  ({accuracy * 100:.2f}%)")
    print(f"   F1 (macro):   {f1_macro:.4f}")
    print(f"   F1 (weighted): {f1_weighted:.4f}")

    # ── 4. Per-class metrics ───────────────────────────────────────────
    print("\n📋 Per-class classification report:")
    report = classification_report(
        all_labels, all_preds,
        target_names=EMOTIONS,
        digits=4,
    )
    print(report)

    # Save report to file
    report_path = Path(config.training.save_dir) / "evaluation_report.txt"
    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write(f"Model: {config.cnn.model_name}\n")
        f.write(f"Weights: {model_path}\n")
        f.write(f"Accuracy : {accuracy:.4f} ({accuracy * 100:.2f}%)\n")
        f.write(f"F1 (macro):   {f1_macro:.4f}\n")
        f.write(f"F1 (weighted): {f1_weighted:.4f}\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
    print(f"   ✓ Saved report: {report_path}")

    # ── 5. Confusion matrix ────────────────────────────────────────────
    print("\n📈 Generating confusion matrix...")
    cm = confusion_matrix(all_labels, all_preds)
    cm_path = Path(config.training.save_dir) / "confusion_matrix.png"
    plot_confusion_matrix(cm, cm_path)

    # ── 6. Grad-CAM on sample images ──────────────────────────────────
    print("\n🔍 Running Grad-CAM explanations...")
    target_layer = get_cnn_intermediate_layer(model)
    gradcam = GradCAM(model, target_layer)
    fuzzy_explainer = FuzzyExplainer()
    run_gradcam_on_misclassified(model, test_loader, device, gradcam, fuzzy_explainer, num_samples=10)

    print("\n✅ Evaluation complete! Results saved to 'results/' folder.")


if __name__ == "__main__":
    main()
