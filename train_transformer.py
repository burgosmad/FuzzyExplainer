"""
Train a Vision Transformer on FER2013 emotion dataset
and run attention-based explanations on test samples.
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
from src.models.transformer_model import create_transformer_model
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


def run_attention_examples(model, test_loader, device, num_samples=5, tag="transformer"):
    """Run attention extraction on a few test samples and save visualizations."""
    from src.explainers.attention_extractor import AttentionExtractor
    from src.explainers.fuzzy_explainer import FuzzyExplainer
    from src.utils.visualization import plot_attention
    import matplotlib.pyplot as plt

    attention_extractor = AttentionExtractor(model)
    fuzzy_explainer = FuzzyExplainer()

    # Get a batch of test images
    images, labels = next(iter(test_loader))
    images, labels = images[:num_samples].to(device), labels[:num_samples]

    # Forward pass
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(dim=1)

    # De-normalize for visualization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    denormalize = lambda x: torch.clamp(x * std + mean, 0, 1)

    for i in range(num_samples):
        true_label = labels[i].item()
        pred_label = preds[i].item()

        # Get attention map using rollout aggregation
        attention_map = attention_extractor.aggregate_attention(
            images[i].unsqueeze(0)
        )

        # Grid shape for 16x16 patches
        grid_h = grid_w = 224 // config.transformer.patch_size

        # Get fuzzy explanation
        fuzzy_result = fuzzy_explainer.explain_transformer(
            attention_map, (grid_h, grid_w)
        )
        fuzzy_labels = {
            k: v["dominant_label"]
            for k, v in fuzzy_result["regions"].items()
        }

        # Convert tensor to numpy for visualization
        img_np = denormalize(images[i]).permute(1, 2, 0).cpu().numpy()

        fig = plot_attention(
            image=(img_np * 255).astype(np.uint8),
            attention_map=attention_map,
            patch_grid=(grid_h, grid_w),
            fuzzy_labels=fuzzy_labels,
            title=f"True: {EMOTIONS[true_label]} | Pred: {EMOTIONS[pred_label]}"
        )
        save_path = Path(config.training.save_dir) / f"attention_sample_{tag}_{i}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved attention map: {save_path}")


def main():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Data
    print("\nLoading FER2013 dataset...")
    script_dir = Path(__file__).parent
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=str(script_dir / config.dataset.data_dir),
        batch_size=config.transformer.batch_size,
        val_split=config.dataset.val_split,
        num_workers=config.dataset.num_workers,
        random_seed=config.dataset.random_seed,
    )
    print(f"  Train: {len(train_loader.dataset)} images")
    print(f"  Val:   {len(val_loader.dataset)} images")
    print(f"  Test:  {len(test_loader.dataset)} images")
    print(f"  Emotions: {EMOTIONS}")

    # Map config model name to the function's expected names
    model_name_map = {
        "vit_tiny_patch16_224": "vit_tiny",
        "vit_small_patch16_224": "vit_small",
        "vit_b_16": "vit_b_16",
        "vit_b_32": "vit_b_32",
        "vit_l_16": "vit_l_16",
    }
    tf_model_name = model_name_map.get(
        config.transformer.model_name, config.transformer.model_name
    )

    # Model
    print(f"\nCreating Transformer model: {tf_model_name}")
    model = create_transformer_model(
        model_name=tf_model_name,
        num_classes=config.transformer.num_classes,
        pretrained=config.transformer.pretrained,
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
        lr=config.transformer.learning_rate,
        weight_decay=config.transformer.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    # Create save directory
    Path(config.training.save_dir).mkdir(exist_ok=True)

    # Resume from checkpoint if available
    start_epoch = 1
    best_val_acc = 0.0
    # Model-specific checkpoint so the from-scratch MiniViT weights
    # (best_transformer_model.pth) are preserved untouched.
    checkpoint_path = Path(config.training.save_dir) / f"best_{tf_model_name}_model.pth"
    if checkpoint_path.exists():
        print(f"\nFound existing checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint)
        print(f"  → Loaded model weights from checkpoint")
        # Run a quick validation to show current performance before continuing
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        print(f"  → Current model: Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%")
        best_val_acc = val_acc
    else:
        print("\nNo checkpoint found. Starting training from scratch.")

    # Training loop
    total_epochs = config.training.num_epochs
    print(f"\nStarting training for {total_epochs} epochs (resuming from epoch {start_epoch})...")

    for epoch in range(start_epoch, total_epochs + 1):
        print(f"\nEpoch {epoch}/{total_epochs}")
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
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  ✓ Saved best model: {checkpoint_path} (val_acc: {val_acc:.2f}%)")

    # Final test evaluation
    print("\n" + "=" * 40)
    print("Final evaluation on test set...")
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
    print(f"Best Val Acc: {best_val_acc:.2f}%")

    # Run attention explanations on examples
    print("\nRunning attention explanations on test samples...")
    run_attention_examples(model, test_loader, device, num_samples=5, tag=tf_model_name)

    print("\n✅ Transformer training complete!")


if __name__ == "__main__":
    main()
