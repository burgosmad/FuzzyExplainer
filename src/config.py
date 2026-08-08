"""Configuration and hyperparameters for FuzzyExplainer."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class DatasetConfig:
    """Dataset configuration."""
    data_dir: str = "data"
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 32
    num_workers: int = 2
    val_split: float = 0.15
    test_split: float = 0.15
    random_seed: int = 42


@dataclass
class CNNConfig:
    """CNN model configuration."""
    model_name: str = "resnet18"
    pretrained: bool = True
    num_classes: int = 7  # 7 basic emotions
    freeze_backbone: bool = False
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5


@dataclass
class TransformerConfig:
    """Vision Transformer configuration."""
    model_name: str = "vit_b_16"  # torchvision pretrained ViT
    pretrained: bool = True
    num_classes: int = 7
    patch_size: int = 16
    embedding_dim: int = 192  # used only by the from-scratch MiniViT
    num_heads: int = 3        # used only by the from-scratch MiniViT
    num_layers: int = 6       # used only by the from-scratch MiniViT
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 8       # batch 16 OOMs with vit_b_16 on 4GB VRAM; 8 fits


@dataclass
class TrainingConfig:
    """Training configuration."""
    num_epochs: int = 30
    device: str = "cuda"  # or "cpu"
    save_dir: str = "results"


@dataclass
class FuzzyConfig:
    """Fuzzy logic configuration."""
    # Membership function parameters for feature importance
    importance_levels: Tuple[str, ...] = ("low", "medium", "high")
    # Number of bins for fuzzy histograms
    n_bins: int = 10


@dataclass
class Config:
    """Master configuration."""
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    fuzzy: FuzzyConfig = field(default_factory=FuzzyConfig)


# Global singleton
config = Config()
