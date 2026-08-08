"""
Train a CNN (ResNet-18) on FER2013 emotion dataset
and run Grad-CAM explanation on test samples.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm

from src.data.dataset import get_dataloaders, EMOTIONS
from src.models.cnn_model import create_cnn_model, get_cnn_intermediate_layer
from src.explainers.grad_cam import GradCAM
from src.config import config


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            "loss": f"{total_loss / (total / labels.size(0)):.4f}",
            "acc": f"{100. * correct / total:.2f}%"
        })

    return total_loss / len(loader), 100. * correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Validating"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return total_loss / len(loader), 100. * correct / total


def run_gradcam_examples(model, test_loader, device, num_samples=5):
    """Run Grad-CAM on a few test samples and save visualizations."""
    from src.utils.visualization import plot_gradcam
    from src.explainers.fuzzy_explainer import FuzzyExplainer
    import matplotlib.pyplot as plt

    # Get the last conv layer for Grad-CAM
    target_layer = get_cnn_intermediate_layer(model)

    # Get a batch of test images
    images, labels = next(iter(test_loader))
    images, labels = images[:num_samples].to(device), labels[:num_samples]

    # Forward pass to get predictions
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(dim=1)

    # Create Grad-CAM
    gradcam = GradCAM(model, target_layer)

    # Create FuzzyExplainer
    fuzzy_explainer = FuzzyExplainer()

    # De-normalize for visualization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    denormalize = lambda x: torch.clamp(x * std + mean, 0, 1)

    for i in range(num_samples):
        img = images[i].unsqueeze(0)
        true_label = labels[i].item()
        pred_label = preds[i].item()

        # Generate Grad-CAM heatmap
        heatmap = gradcam.generate(img)

        # Get fuzzy explanation
        fuzzy_result = fuzzy_explainer.explain_cnn(heatmap, (224, 224))
        fuzzy_labels = {
            k: v["dominant_label"]
            for k, v in fuzzy_result["regions"].items()
        }

        # Convert tensor to numpy for visualization
        img_np = denormalize(images[i]).permute(1, 2, 0).cpu().numpy()

        fig = plot_gradcam(
            image=(img_np * 255).astype(np.uint8),
            heatmap=heatmap,
            fuzzy_labels=fuzzy_labels,
            title=f"True: {EMOTIONS[true_label]} | Pred: {EMOTIONS[pred_label]}"
        )
        save_path = Path(config.training.save_dir) / f"gradcam_sample_{i}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved Grad-CAM: {save_path}")


def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Data
    print("\nLoading FER2013 dataset...")
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=config.dataset.data_dir,
        batch_size=config.dataset.batch_size,
        val_split=config.dataset.val_split,
        num_workers=config.dataset.num_workers,
        random_seed=config.dataset.random_seed,
    )
    print(f"  Train: {len(train_loader.dataset)} images")
    print(f"  Val:   {len(val_loader.dataset)} images")
    print(f"  Test:  {len(test_loader.dataset)} images")
    print(f"  Emotions: {EMOTIONS}")

    # Model
    print(f"\nCreating CNN model: {config.cnn.model_name}")
    model = create_cnn_model(
        model_name=config.cnn.model_name,
        num_classes=config.cnn.num_classes,
        pretrained=config.cnn.pretrained,
        freeze_backbone=config.cnn.freeze_backbone,
    )
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable:    {trainable_params:,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.cnn.learning_rate,
        weight_decay=config.cnn.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    # Create save directory
    Path(config.training.save_dir).mkdir(exist_ok=True)

    # Training loop
    print(f"\nStarting training for {config.training.num_epochs} epochs...")
    best_val_acc = 0.0

    for epoch in range(1, config.training.num_epochs + 1):
        print(f"\nEpoch {epoch}/{config.training.num_epochs}")
        print("-" * 40)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_path = Path(config.training.save_dir) / "best_cnn_model.pth"
            torch.save(model.state_dict(), model_path)
            print(f"  ✓ Saved best model: {model_path} (val_acc: {val_acc:.2f}%)")

    # Final test evaluation
    print("\n" + "=" * 40)
    print("Final evaluation on test set...")
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
    print(f"Best Val Acc: {best_val_acc:.2f}%")

    # Run Grad-CAM on examples
    print("\nRunning Grad-CAM explanations on test samples...")
    run_gradcam_examples(model, test_loader, device, num_samples=5)

    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
