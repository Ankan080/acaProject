"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              Dermatronix — Centralised Configuration                        ║
║  WHY: Single source of truth. Change here, reflects everywhere.             ║
╚══════════════════════════════════════════════════════════════════════════════╝

CHANGES FROM ORIGINAL:
  1. Fixed typo: "effecientnet_b0" → "efficientnet_b2" (deployment backbone)
  2. Added EfficientNetV2 + DermaNet as the ensemble pair (your requirement)
  3. Added ACTIVE_BACKBONES list for Colab training vs deployment separation
  4. Added MALIGNANT_CLASSES + MALIGNANT_THRESHOLD for tuned detection
  5. Added HAM10000 + ISIC_2024 data paths (dual-dataset training)
  6. Added AUGMENTATION settings block (controls train.py behaviour)
  7. Added EARLY_STOPPING settings block (prevents ISIC_2024 overfitting)
  8. Added FINE_TUNE_EPOCHS + FINE_TUNE_LR for the ISIC fine-tune stage
  9. Added CLASS_WEIGHTS_MODE for imbalanced class handling
 10. Added DEPLOYMENT_BACKBONE clearly separated from training ensemble
"""

from pathlib import Path


class Config:

    # ── Paths ──────────────────────────────────────────────────────────────
    BASE_DIR        = Path(__file__).resolve().parents[1]

    # WHY: Dual dataset — HAM10000 for initial training, ISIC_2024 for fine-tune
    HAM10000_DIR        = BASE_DIR / "data" / "ham10000"
    HAM10000_CSV        = HAM10000_DIR / "HAM10000_metadata.csv"
    ISIC2024_DIR        = BASE_DIR / "data" / "isic_2024"
    ISIC2024_CSV        = ISIC2024_DIR / "train-metadata.csv"

    MODEL_DIR           = BASE_DIR / "saved_models"
    CLASSIFIER_PATH     = MODEL_DIR / "classifier.pkl"

    # WHY: Separate deployment model — only EfficientNetV2, lightweight for prod
    DEPLOYMENT_MODEL_PATH = MODEL_DIR / "efficientnetv2_deploy.pkl"

    # ── Image ──────────────────────────────────────────────────────────────
    IMG_SIZE   = 224          # Segmenter output size
    BATCH_SIZE = 32

    # ── Backbone Configuration ─────────────────────────────────────────────
    # WHY: ACTIVE_BACKBONES used during Colab training (ensemble learning).
    #      DEPLOYMENT_BACKBONE is the single optimised model shipped to FastAPI.
    #      Keeping them separate avoids loading 5 models in production.
    ACTIVE_BACKBONES    = ["efficientnetv2_s", "dermanet"]   # ensemble pair
    DEPLOYMENT_BACKBONE = "efficientnetv2_s"                 # single prod model

    # TYPO FIX: original had "effecientnet_b0" — corrected
    BACKBONE = "efficientnetv2_s"

    # WHY: Each backbone has a different GAP output dim. Used in feature_extractor.py
    BACKBONE_DIMS = {
        "efficientnetv2_s": 1280,
        "dermanet":         1024,   # DermaNet GAP dim (ResNet50 base)
        "resnet50":         2048,
        "efficientnet_b0":  1280,
        "efficientnet_b3":  1536,
    }

    # WHY: Each backbone expects a specific input resolution for best accuracy
    BACKBONE_RESOLUTIONS = {
        "efficientnetv2_s": 384,   # EfficientNetV2-S official input
        "dermanet":         224,
        "resnet50":         224,
        "efficientnet_b0":  224,
        "efficientnet_b3":  300,
    }

    GAP_DIM   = BACKBONE_DIMS[DEPLOYMENT_BACKBONE]
    N_CLASSES = 7     # HAM10000 base classes

    # ── Classes ────────────────────────────────────────────────────────────
    CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    CLASS_FULL  = {
        "akiec": "Actinic Keratoses",
        "bcc":   "Basal Cell Carcinoma",
        "bkl":   "Benign Keratosis",
        "df":    "Dermatofibroma",
        "mel":   "Melanoma",
        "nv":    "Melanocytic Nevi",
        "vasc":  "Vascular Lesions",
    }

    # WHY: Malignant classes need HIGHER sensitivity (recall over precision).
    #      Misclassifying melanoma as benign is far more dangerous than false alarms.
    #      These are used in classifier.py to apply a lower decision threshold.
    MALIGNANT_CLASSES   = ["mel", "bcc", "akiec"]   # clinically aggressive
    MALIGNANT_THRESHOLD = 0.35   # below 0.5 → more sensitive; tune per eval

    # WHY: Risk tier used in the API response so the frontend can show warnings
    CLASS_RISK = {
        "mel":   "HIGH",
        "bcc":   "HIGH",
        "akiec": "MODERATE",
        "bkl":   "LOW",
        "df":    "LOW",
        "nv":    "LOW",
        "vasc":  "LOW",
    }

    # ── ImageNet Normalisation (PyTorch standard) ──────────────────────────
    # WHY: Both EfficientNetV2 and DermaNet use ImageNet-pretrained weights.
    #      Normalising with ImageNet stats prevents the model from seeing
    #      out-of-distribution pixel values → fewer false predictions.
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD  = [0.229, 0.224, 0.225]

    # ── Data Augmentation (train.py stage 1 — HAM10000) ───────────────────
    # WHY: HAM10000 is small (~10k images). Augmentation artificially expands
    #      the dataset and prevents the model memorising exact pixel patterns.
    AUGMENTATION = {
        "horizontal_flip":  True,
        "vertical_flip":    True,
        "rotation_degrees": 30,
        "color_jitter": {
            "brightness": 0.3,
            "contrast":   0.3,
            "saturation": 0.2,
            "hue":        0.1,
        },
        "random_erasing_prob": 0.2,   # CutOut-style — forces model to use context
        "mixup_alpha":         0.2,   # MixUp — smooths decision boundaries
    }

    # ── Early Stopping (fine-tune stage — ISIC_2024) ──────────────────────
    # WHY: ISIC_2024 fine-tuning with too many epochs causes overfitting because
    #      the ISIC dataset has distribution shift vs HAM10000.
    #      Early stopping watches val_loss and restores the best checkpoint.
    EARLY_STOPPING = {
        "patience":    8,      # stop after 8 epochs of no improvement
        "min_delta":   0.001,  # improvement must be > 0.1%
        "monitor":     "val_loss",
        "restore_best_weights": True,
    }

    # ── Fine-Tuning Schedule (ISIC_2024) ──────────────────────────────────
    # WHY: We use a two-phase schedule.
    #      Phase 1: freeze backbone, train only new head (fast convergence).
    #      Phase 2: unfreeze last N layers, tiny LR to adapt without catastrophic forgetting.
    FINE_TUNE = {
        "phase1_epochs":    10,
        "phase2_epochs":    20,
        "phase1_lr":        1e-3,
        "phase2_lr":        1e-5,   # very small to avoid destroying HAM10000 knowledge
        "unfreeze_last_n":  20,     # unfreeze last 20 layers of backbone
    }

    # ── Class Imbalance Handling ───────────────────────────────────────────
    # WHY: HAM10000 has ~6700 nv (Melanocytic Nevi) but only ~115 vasc (Vascular).
    #      Without compensation, the model ignores minority classes.
    #      "balanced" = sklearn auto-calculates inverse class frequency weights.
    CLASS_WEIGHTS_MODE = "balanced"   # "balanced" | "manual" | None

    # Manual weights if CLASS_WEIGHTS_MODE = "manual" (indexed same as CLASS_NAMES)
    MANUAL_CLASS_WEIGHTS = {
        "akiec": 3.0, "bcc": 3.0, "bkl": 1.5,
        "df":    4.0, "mel": 4.0, "nv":  1.0, "vasc": 5.0
    }

    # ── Train / Test Split ─────────────────────────────────────────────────
    # WHY: Prevents data leakage. The same image must not appear in both
    #      train and test sets. We do the split ONCE, before any augmentation.
    TRAIN_TEST_SPLIT   = 0.80   # 80% train, 20% test
    VAL_SPLIT          = 0.10   # 10% of train becomes validation
    SPLIT_RANDOM_STATE = 42

    # ── Chatbot (MongoDB) ──────────────────────────────────────────────────
    MONGO_DB_NAME          = "dermatronix"
    MONGO_PREDICTIONS_COL  = "predictions"
    MONGO_CHATBOT_COL      = "chatbot_sessions"

    # ── Auth (PostgreSQL) ──────────────────────────────────────────────────
    POSTGRES_SCHEMA = "auth"
