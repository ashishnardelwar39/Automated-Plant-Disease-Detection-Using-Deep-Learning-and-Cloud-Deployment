"""Shared paths and settings. Override the dataset location with PLANTVILLAGE_DIR."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_REPO = Path(os.environ.get("PLANTVILLAGE_DIR", ROOT / "data" / "PlantVillage-Dataset"))
DATA, MODELS, OUTPUTS = ROOT / "data", ROOT / "models", ROOT / "outputs"
CACHE = DATA / "cache"
PRETRAINED = MODELS / "imagenet_efficientnet_b0.pth"
MODEL_PATH = MODELS / "plant_efficientnet_b0.pt"
IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SEED = 42
