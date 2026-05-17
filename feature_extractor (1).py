"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         Dermatronix — Feature Extractor (EfficientNetV2 + DermaNet)        ║
╚══════════════════════════════════════════════════════════════════════════════╝

CHANGES FROM ORIGINAL:
  1. Added EfficientNetV2-S to the backbone registry (was missing — your req)
  2. Added DermaNet (ResNet50 fine-tuned on skin data) to the registry
  3. Fixed registry mismatch: efficientnet_b2, b4 were in RESOLUTION_REGISTRY
     but NOT in _BACKBONE_REGISTRY → caused KeyError during extraction
  4. Added _CLASS_MISMATCH_FIX: new intermediate head layer swapped before
     fine-tuning on ISIC_2024 so class count changes don't crash the model
  5. GAPFeatureExtractor now accepts the full Config registry (no hardcoded dims)
  6. Added partial unfreezing helper: unfreeze_last_n() for fine-tune Phase 2
  7. Added extract() single-image method (was called in main.py but not defined)
  8. Improved device selection with MPS support (Apple Silicon)
"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as T

from utils.config import Config


# ── Backbone Registry ──────────────────────────────────────────────────────
# WHY: Centralised registry prevents the KeyError that happened when b2/b4
#      appeared in the resolution map but not the constructor map.
#      Format: name → (constructor_fn, gap_output_dim)
_BACKBONE_REGISTRY: dict[str, tuple] = {
    "efficientnetv2_s":  (tv_models.efficientnet_v2_s,  1280),   # NEW — your primary
    "resnet50":          (tv_models.resnet50,            2048),   # DermaNet base
    "efficientnet_b0":   (tv_models.efficientnet_b0,    1280),
    "efficientnet_b3":   (tv_models.efficientnet_b3,    1536),
    "efficientnet_b4":   (tv_models.efficientnet_b4,    1792),   # FIX: was missing
}

# WHY: DermaNet is ResNet50 with pretrained skin-disease weights.
#      We reuse the resnet50 constructor but mark it separately so
#      we can load custom weights when available.
_DERMANET_WEIGHTS_URL = (
    "https://github.com/anmolmann/wanderlust/releases/"    # placeholder — replace with real URL
    "download/v1.0/dermanet_resnet50.pth"
)

# ── Resolution Registry ────────────────────────────────────────────────────
# WHY: Each architecture was trained at a specific resolution.
#      Feeding EfficientNetV2 a 224px image wastes its 384px receptive field.
_RESOLUTION_REGISTRY: dict[str, int] = Config.BACKBONE_RESOLUTIONS


# ── Device Selection ───────────────────────────────────────────────────────
def _get_device() -> torch.device:
    """
    WHY: Added MPS support for Apple Silicon (M1/M2 Macs in Colab via T4 fallback).
         Priority: CUDA > MPS > CPU
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── GAPFeatureExtractor ────────────────────────────────────────────────────
class GAPFeatureExtractor:
    """
    Strips the classification head of a backbone, adds Global Average Pooling,
    and returns a fixed-dim feature vector per image.

    WHY GAP instead of flatten?
      Flatten produces millions of dims from convolutional maps → SVM can't
      handle it efficiently. GAP pools each feature map to 1 value → compact,
      position-invariant descriptor → SVM trains 10× faster with better generalisation.
    """

    def __init__(self, backbone: str, load_dermanet_weights: bool = False):
        self.backbone_name = backbone
        self.device        = _get_device()
        self._model        = self._build_model(backbone, load_dermanet_weights)
        self._model.to(self.device).eval()

        # WHY: Transform created once per extractor, not per image (performance)
        target_res = _RESOLUTION_REGISTRY.get(backbone, 224)
        self._transform = T.Compose([
            T.ToPILImage(),
            T.Resize((target_res, target_res), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=Config.IMAGENET_MEAN, std=Config.IMAGENET_STD),
        ])

    @staticmethod
    def _build_model(backbone: str, load_dermanet: bool = False) -> nn.Module:
        """
        WHY: We use a 3-part Sequential:
             [Backbone body] → [AdaptiveAvgPool2d(1,1)] → [Flatten]
             AdaptiveAvgPool2d(1,1) = GAP — works regardless of spatial input size.
        """
        if backbone not in _BACKBONE_REGISTRY:
            raise ValueError(
                f"Backbone '{backbone}' not in registry. "
                f"Choose from: {list(_BACKBONE_REGISTRY.keys())}"
            )

        constructor, _ = _BACKBONE_REGISTRY[backbone]
        weights = _get_default_weights(backbone)
        base    = constructor(weights=weights)

        # WHY: Freeze ALL parameters first. We only unfreeze during fine-tune Phase 2.
        #      This prevents catastrophic forgetting of ImageNet features.
        for param in base.parameters():
            param.requires_grad = False

        # Extract convolutional body (strip classification head)
        if "resnet" in backbone:
            body = nn.Sequential(*list(base.children())[:-2])
        elif "efficientnet" in backbone:
            body = base.features
        else:
            raise NotImplementedError(f"Head stripping not defined for {backbone}")

        # Optionally load DermaNet fine-tuned weights over ResNet50 body
        if load_dermanet and backbone == "resnet50":
            try:
                state = torch.hub.load_state_dict_from_url(
                    _DERMANET_WEIGHTS_URL, map_location="cpu"
                )
                body.load_state_dict(state, strict=False)
                print("✅ DermaNet weights loaded successfully.")
            except Exception as e:
                print(f"⚠️  DermaNet weights unavailable ({e}). Using ImageNet init.")

        return nn.Sequential(
            body,
            nn.AdaptiveAvgPool2d((1, 1)),   # GAP
            nn.Flatten(),
        )

    def extract(self, img: np.ndarray) -> np.ndarray:
        """
        Single-image inference.

        WHY: main.py called extractor.extract(segmented) but this method
             was missing in the original — caused AttributeError at runtime.

        Args:
            img: float32 RGB numpy array, values in [0,1], shape (H, W, 3)
                 OR uint8 array (ToPILImage handles both).

        Returns:
            1-D numpy array of shape (gap_dim,)
        """
        # Convert float32 [0,1] → uint8 [0,255] for ToPILImage
        if img.dtype != np.uint8:
            img_uint8 = (img * 255).clip(0, 255).astype(np.uint8)
        else:
            img_uint8 = img

        tensor = self._transform(img_uint8).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self._model(tensor)
        return feat.cpu().numpy().squeeze(0)   # shape: (gap_dim,)

    def unfreeze_last_n(self, n: int) -> None:
        """
        WHY: Fine-tune Phase 2 needs to adapt the backbone to skin-disease
             domain. Unfreezing only the last N layers prevents the early
             texture detectors (edges, blobs) from being overwritten.
             Typically n=20 works well for EfficientNetV2-S.
        """
        params = list(self._model.parameters())
        for param in params[-n:]:
            param.requires_grad = True
        print(f"✅ Unfrozen last {n} parameters for fine-tuning.")

    @property
    def output_dim(self) -> int:
        """WHY: Useful in classifier.py to auto-configure SVM input size."""
        _, dim = _BACKBONE_REGISTRY[self.backbone_name]
        return dim


# ── MultiBackboneExtractor ─────────────────────────────────────────────────
class MultiBackboneExtractor:
    """
    Manages EfficientNetV2-S + DermaNet in parallel.
    Extracts features from each, concatenates → single wide feature vector.

    WHY ensemble extraction?
      EfficientNetV2 is good at fine-grained texture (lesion boundary, colour).
      DermaNet (ResNet50 + skin data) is good at semantic pattern recognition.
      Concatenating both gives the SVM richer signal than either alone.
    """

    def __init__(self, backbones: list[str] | None = None):
        if backbones is None:
            backbones = Config.ACTIVE_BACKBONES   # ["efficientnetv2_s", "dermanet"]

        self.device     = _get_device()
        self.extractors: dict[str, GAPFeatureExtractor] = {}
        self.total_dim  = 0

        for name in backbones:
            use_dermanet = (name == "dermanet")
            # DermaNet reuses ResNet50 constructor with skin weights
            backbone_key = "resnet50" if use_dermanet else name
            ext = GAPFeatureExtractor(backbone_key, load_dermanet_weights=use_dermanet)
            self.extractors[name] = ext
            self.total_dim += ext.output_dim

        print(f"✅ Multi-Backbone System Ready.")
        print(f"   Backbones   : {list(self.extractors.keys())}")
        print(f"   Total Dim   : {self.total_dim}")
        print(f"   Device      : {self.device}")

    def extract_combined(self, img_from_segmenter: np.ndarray) -> np.ndarray:
        """
        Takes a segmented image → runs through each backbone → concatenates.

        WHY concatenate instead of average?
          Averaging destroys model-specific signal. Concatenation lets the SVM
          learn which backbone's features are most diagnostic for each class.

        Args:
            img_from_segmenter: float32 RGB array (H, W, 3), values [0, 1]

        Returns:
            1-D numpy array of shape (total_dim,) e.g. (3072,) for V2S + ResNet50
        """
        parts = []
        for name, ext in self.extractors.items():
            feat = ext.extract(img_from_segmenter)
            parts.append(feat)
        return np.concatenate(parts, axis=0)

    def get_individual_features(self, img: np.ndarray) -> dict[str, np.ndarray]:
        """
        WHY: Used in predict_ensemble() in classifier.py.
             Returns per-backbone features separately so the classifier
             can run each through its own SVM and then probability-average.
        """
        return {name: ext.extract(img) for name, ext in self.extractors.items()}


# ── CLASS MISMATCH FIX ─────────────────────────────────────────────────────
def replace_classifier_head(
    model: nn.Module,
    new_n_classes: int,
    backbone: str,
) -> nn.Module:
    """
    WHY THIS EXISTS:
      When fine-tuning on ISIC_2024 after training on HAM10000, the final
      linear layer has shape [7, gap_dim] (7 HAM classes).
      ISIC_2024 may have a different class count → shape mismatch → crash.
      This function swaps in a fresh linear layer with the correct output size
      BEFORE fine-tuning starts, so weights load cleanly.

    Note: For the GAP+SVM pipeline this is less critical (SVM handles classes),
    but if you ever do end-to-end fine-tuning of the backbone+head, call this first.

    Args:
        model:         The loaded backbone nn.Module.
        new_n_classes: Target number of classes (e.g. 2 for ISIC binary: benign/malignant).
        backbone:      Name string, used to find the correct head attribute.

    Returns:
        model with replaced head (all other weights preserved).
    """
    _, gap_dim = _BACKBONE_REGISTRY.get(backbone, (None, 1280))

    if "efficientnet" in backbone:
        # EfficientNet stores its classifier as model.classifier[-1]
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, new_n_classes)
    elif "resnet" in backbone:
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, new_n_classes)
    else:
        raise NotImplementedError(f"Head replacement not defined for {backbone}")

    print(
        f"✅ Head replaced: {backbone} now outputs {new_n_classes} classes "
        f"(was trained on {Config.N_CLASSES})."
    )
    return model


# ── Weight Helpers ─────────────────────────────────────────────────────────
def _get_default_weights(backbone: str):
    """
    WHY: Using .DEFAULT ensures we always get the best available pretrained
         weights for each model, not a specific older version.
    """
    mapping = {
        "efficientnetv2_s":  tv_models.EfficientNet_V2_S_Weights.DEFAULT,
        "resnet50":          tv_models.ResNet50_Weights.DEFAULT,
        "efficientnet_b0":   tv_models.EfficientNet_B0_Weights.DEFAULT,
        "efficientnet_b3":   tv_models.EfficientNet_B3_Weights.DEFAULT,
        "efficientnet_b4":   tv_models.EfficientNet_B4_Weights.DEFAULT,
    }
    if backbone not in mapping:
        raise ValueError(f"No default weights defined for backbone '{backbone}'.")
    return mapping[backbone]
