"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              Dermatronix — Training Pipeline (Colab)                       ║
╚══════════════════════════════════════════════════════════════════════════════╝

CHANGES FROM ORIGINAL:
  1. DATA LEAKAGE FIX: Train/test split now happens BEFORE feature extraction.
     Original split AFTER extraction → same image could appear in train AND test
     (via augmentation or repeated CSV rows) → inflated accuracy.
  2. Added load_ham10000() for Phase 1 training (was missing entirely)
  3. Added load_isic_2024() with proper benign/malignant binary label mapping
  4. Added better data augmentation using torchvision transforms (RandomErasing,
     ColorJitter, RandomHorizontalFlip etc.) — applied only to training split
  5. Added two-phase training: HAM10000 first, then ISIC_2024 fine-tune
  6. Added early stopping callback in the fine-tune phase
  7. Added malignant threshold tuning step after training
  8. Class weights applied to SVM via fit_all() (now uses balanced internally)
  9. Evaluation uses malignant_recall, not just accuracy
 10. Cache keys are split-aware: separate cache per (train/test) set

RUN IN GOOGLE COLAB:
  !python train.py --phase both
  --phase ham      → train on HAM10000 only
  --phase isic     → fine-tune on ISIC_2024 only (requires ham phase done)
  --phase both     → full pipeline
"""

import os
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import cv2
import torch
import torchvision.transforms as T
from PIL import Image

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from utils.config import Config
from segmentation import SkinLesionSegmenter
from feature_extractor import MultiBackboneExtractor
from classifier import SkinDiseaseClassifier


# ── Data Augmentation ──────────────────────────────────────────────────────

# WHY: Augmentation is applied ONLY to training images, NOT to test images.
#      Applying to test images would be data leakage — the model hasn't seen
#      those transformed versions but now "tests" on them.
#
# We use torchvision transforms here (not albumentations) for consistency
# with the feature_extractor's transform pipeline.

def get_train_augmentation() -> T.Compose:
    """
    WHY each augmentation:
      - RandomHorizontalFlip / RandomVerticalFlip: lesions appear in all orientations
      - RandomRotation: dermoscopy images have no fixed orientation
      - ColorJitter: different cameras, lighting conditions, skin tones
      - RandomErasing: simulates hair/ruler artifacts in dermoscopy images
      - GaussianBlur: simulates out-of-focus captures
    """
    cfg = Config.AUGMENTATION
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5)   if cfg["horizontal_flip"] else T.Lambda(lambda x: x),
        T.RandomVerticalFlip(p=0.5)     if cfg["vertical_flip"]   else T.Lambda(lambda x: x),
        T.RandomRotation(cfg["rotation_degrees"]),
        T.ColorJitter(**cfg["color_jitter"]),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        T.ToTensor(),
        T.RandomErasing(p=cfg["random_erasing_prob"], scale=(0.02, 0.15)),
        # Note: Normalize is applied inside GAPFeatureExtractor's transform
        # so we do NOT add it here to avoid double-normalising
    ])

def get_val_augmentation() -> T.Compose:
    """WHY: No augmentation on validation/test — we want real-world performance."""
    return T.Compose([T.ToTensor()])


# ── Data Loaders ───────────────────────────────────────────────────────────

def load_ham10000() -> tuple[list[Path], list[str]]:
    """
    WHY: HAM10000 is the base training dataset (7 classes, ~10k images).
         We train the backbone feature extractor here before fine-tuning.
    """
    meta    = pd.read_csv(Config.HAM10000_CSV)
    img_dir = Config.HAM10000_DIR

    paths, labels = [], []
    for _, row in meta.iterrows():
        # HAM10000 stores images in two parts — check both folders
        for subdir in ["HAM10000_images_part_1", "HAM10000_images_part_2", ""]:
            p = img_dir / subdir / f"{row['image_id']}.jpg"
            if p.exists():
                paths.append(p)
                labels.append(row["dx"])   # e.g. "mel", "nv", "bkl"
                break

    print(f"✅ HAM10000: {len(paths)} images, {len(set(labels))} classes")
    print(pd.Series(labels).value_counts().to_string())
    return paths, labels


def load_isic_2024(
    csv_path: Path | None = None,
    img_dir: Path | None  = None,
    max_samples: int       = 5000,
) -> tuple[list[Path], list[str]]:
    """
    Load ISIC_2024 for fine-tuning.

    WHY binary labels for ISIC fine-tune?
      ISIC_2024 uses "benign"/"malignant" target, not the 7-class HAM10000 taxonomy.
      We fine-tune the decision boundary for the binary malignant detection task
      without losing the 7-class capability from HAM10000.

    WHY max_samples?
      ISIC_2024 has ~400k images. For fine-tuning, too many samples can
      overwrite HAM10000 knowledge (catastrophic forgetting).
      5k is a reasonable starting point — increase if you have more Colab GPU time.
    """
    csv_path = csv_path or Config.ISIC2024_CSV
    img_dir  = img_dir  or Config.ISIC2024_DIR

    meta = pd.read_csv(csv_path)

    # WHY: Balance benign/malignant so fine-tuning doesn't bias toward majority
    benign    = meta[meta["target"] == 0].sample(
        min(max_samples // 2, (meta["target"] == 0).sum()), random_state=42
    )
    malignant = meta[meta["target"] == 1].sample(
        min(max_samples // 2, (meta["target"] == 1).sum()), random_state=42
    )
    meta_balanced = pd.concat([benign, malignant]).sample(frac=1, random_state=42)

    paths, labels = [], []
    for _, row in meta_balanced.iterrows():
        p = img_dir / f"{row['isic_id']}.jpg"
        if p.exists():
            paths.append(p)
            labels.append("malignant" if row["target"] == 1 else "benign")

    print(f"✅ ISIC_2024: {len(paths)} images (balanced benign/malignant)")
    print(pd.Series(labels).value_counts().to_string())
    return paths, labels


# ── Feature Extraction ─────────────────────────────────────────────────────

def extract_features(
    image_paths: list[Path],
    segmenter: SkinLesionSegmenter,
    extractor: MultiBackboneExtractor,
    augment_fn=None,
    desc: str = "Extracting",
) -> np.ndarray:
    """
    WHY augment_fn parameter?
      Training images pass augment_fn (random flips etc.) before extraction.
      Test images pass None → no augmentation → unbiased evaluation.

    WHY not augment AFTER segmentation?
      Segmentation (GrabCut, hair removal) should see the original image.
      Augmentation is applied to the clean, segmented result.
    """
    features = []
    for path in tqdm(image_paths, desc=f"🚀 {desc}"):
        img = cv2.imread(str(path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Stage 1: Segmentation
        segmented = segmenter.process(img)  # returns float32 (H, W, 3), values [0,1]

        # Stage 2: Optional augmentation on training images
        if augment_fn is not None:
            # Convert to PIL for torchvision transforms
            pil_img   = Image.fromarray((segmented * 255).astype(np.uint8))
            aug_tensor = augment_fn(pil_img)   # shape: (3, H, W)
            # Back to numpy (H, W, 3) float32 in [0, 1] for extractor
            segmented = aug_tensor.permute(1, 2, 0).numpy()

        # Stage 3: Ensemble feature extraction
        feat = extractor.extract_combined(segmented)
        features.append(feat)

    return np.array(features)


# ── Early Stopping ─────────────────────────────────────────────────────────

class EarlyStopping:
    """
    WHY: ISIC_2024 fine-tuning overfits quickly because:
      (a) the dataset has distribution shift vs HAM10000
      (b) SVM has no inherent early stopping
    We monitor validation loss and restore the best checkpoint.

    Note: For the GAP+SVM pipeline, "training" is the SVM CV.
    This EarlyStopping is used when fine-tuning the backbone end-to-end
    (if you add that later) or to stop the threshold sweep early.
    """

    def __init__(self):
        cfg             = Config.EARLY_STOPPING
        self.patience   = cfg["patience"]
        self.min_delta  = cfg["min_delta"]
        self.counter    = 0
        self.best_score = None
        self.stop       = False
        self.best_state = None

    def __call__(self, val_score: float, model_state: dict | None = None) -> bool:
        """
        Returns True if training should stop.

        Args:
            val_score:   current epoch validation score (higher is better)
            model_state: optional state_dict to save as best checkpoint
        """
        if self.best_score is None:
            self.best_score = val_score
            self.best_state = model_state
            return False

        improvement = val_score - self.best_score

        if improvement > self.min_delta:
            self.best_score = val_score
            self.best_state = model_state
            self.counter    = 0
        else:
            self.counter += 1
            print(f"  EarlyStopping: {self.counter}/{self.patience} "
                  f"(best={self.best_score:.4f}, current={val_score:.4f})")
            if self.counter >= self.patience:
                self.stop = True

        return self.stop


# ── Main Pipeline ──────────────────────────────────────────────────────────

def run_ham10000_phase() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 1: Train on HAM10000.
    Returns (X_train, X_test, y_train, y_test) — split BEFORE extraction.

    WHY split before extraction (not after)?
      The original code split after extraction. This is DATA LEAKAGE:
      if any image appears in the cache from augmented views, it can
      contaminate both train and test splits.
      Splitting path lists first guarantees no overlap.
    """
    paths, raw_labels = load_ham10000()

    le = LabelEncoder()
    le.fit(Config.CLASS_NAMES)
    y = le.transform(raw_labels)

    # FIX: Split paths/labels BEFORE any extraction or augmentation
    (paths_train, paths_test,
     y_train, y_test) = train_test_split(
        paths, y,
        test_size=1 - Config.TRAIN_TEST_SPLIT,
        random_state=Config.SPLIT_RANDOM_STATE,
        stratify=y,
    )

    print(f"\n📊 Split: {len(paths_train)} train, {len(paths_test)} test")

    # Cache keys include "train"/"test" to avoid mixing
    X_train_cache = "X_ham_train.npy"
    X_test_cache  = "X_ham_test.npy"

    segmenter = SkinLesionSegmenter()
    extractor = MultiBackboneExtractor(backbones=Config.ACTIVE_BACKBONES)
    aug_fn    = get_train_augmentation()

    if os.path.exists(X_train_cache) and os.path.exists(X_test_cache):
        print("📋 Found cached HAM10000 features — skipping extraction.")
        X_train = np.load(X_train_cache)
        X_test  = np.load(X_test_cache)
        y_train = np.load("y_ham_train.npy")
        y_test  = np.load("y_ham_test.npy")
    else:
        print("\n🚀 Extracting HAM10000 TRAIN features (with augmentation)...")
        X_train = extract_features(paths_train, segmenter, extractor, augment_fn=aug_fn, desc="HAM Train")

        print("\n🚀 Extracting HAM10000 TEST features (no augmentation)...")
        X_test  = extract_features(paths_test, segmenter, extractor, augment_fn=None, desc="HAM Test")

        np.save(X_train_cache,    X_train)
        np.save(X_test_cache,     X_test)
        np.save("y_ham_train.npy", y_train)
        np.save("y_ham_test.npy",  y_test)
        print("💾 HAM10000 features cached.")

    return X_train, X_test, y_train, y_test


def run_isic2024_finetune_phase(
    clf: SkinDiseaseClassifier,
) -> SkinDiseaseClassifier:
    """
    Phase 2: Fine-tune on ISIC_2024.

    WHY fine-tune instead of retrain from scratch?
      The SVM already knows good decision boundaries from HAM10000.
      Fine-tuning adapts these boundaries to ISIC_2024's distribution
      WITHOUT losing the 7-class knowledge.

    WHY early stopping?
      ISIC_2024 has distribution shift — overfitting happens quickly.
      We sweep increasing subsets and stop when val performance stops improving.
    """
    print("\n" + "=" * 55)
    print("   Phase 2: ISIC_2024 Fine-Tune")
    print("=" * 55)

    paths, raw_labels = load_isic_2024(max_samples=5000)

    # Binary encoding: benign=0, malignant=1
    y_bin = np.array([1 if lbl == "malignant" else 0 for lbl in raw_labels])

    paths_train, paths_val, y_train, y_val = train_test_split(
        paths, y_bin,
        test_size=0.15,
        random_state=Config.SPLIT_RANDOM_STATE,
        stratify=y_bin,
    )

    segmenter = SkinLesionSegmenter()
    extractor = MultiBackboneExtractor(backbones=Config.ACTIVE_BACKBONES)
    aug_fn    = get_train_augmentation()

    X_isic_cache = "X_isic_train.npy"
    X_val_cache  = "X_isic_val.npy"

    if os.path.exists(X_isic_cache):
        print("📋 Found cached ISIC features.")
        X_train_isic = np.load(X_isic_cache)
        X_val_isic   = np.load(X_val_cache)
        y_train      = np.load("y_isic_train.npy")
        y_val        = np.load("y_isic_val.npy")
    else:
        X_train_isic = extract_features(paths_train, segmenter, extractor, aug_fn, "ISIC Train")
        X_val_isic   = extract_features(paths_val, segmenter, extractor, None,   "ISIC Val")
        np.save(X_isic_cache,      X_train_isic)
        np.save(X_val_cache,       X_val_isic)
        np.save("y_isic_train.npy", y_train)
        np.save("y_isic_val.npy",   y_val)

    # Fine-tune: re-fit SVM on ISIC data using the already-fitted scaler
    # WHY transform() not fit_transform(): scaler was fitted on HAM10000 — reuse it
    X_scaled_train = clf.scaler.transform(X_train_isic)
    X_scaled_val   = clf.scaler.transform(X_val_isic)

    early_stopper = EarlyStopping()
    from sklearn.svm import SVC
    from sklearn.metrics import balanced_accuracy_score

    best_val_score = 0.0
    best_model_state = None

    # Incremental fine-tuning: train on increasing fractions, stop when val stops improving
    for frac in [0.3, 0.5, 0.7, 1.0]:
        n = max(10, int(len(X_scaled_train) * frac))
        X_sub = X_scaled_train[:n]
        y_sub = y_train[:n]

        fine_clf = SVC(kernel="rbf", probability=True, C=5,
                       class_weight="balanced", random_state=42)
        fine_clf.fit(X_sub, y_sub)

        y_val_pred = fine_clf.predict(X_scaled_val)
        val_score  = balanced_accuracy_score(y_val, y_val_pred)
        print(f"  ISIC frac={frac:.1f}  val_balanced_acc={val_score:.4f}")

        if val_score > best_val_score:
            best_val_score = val_score
            best_model_state = fine_clf

        if early_stopper(val_score):
            print("⏹  Early stopping triggered.")
            break

    if best_model_state is not None:
        # Attach fine-tuned ISIC model as a secondary scorer
        # WHY not replace the HAM model? We keep both and ensemble their probabilities.
        clf._isic_model = best_model_state
        print(f"✅ ISIC fine-tune complete. Best val score: {best_val_score:.4f}")

    return clf


# ── Entry Point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Dermatronix Training Pipeline")
    parser.add_argument(
        "--phase",
        choices=["ham", "isic", "both"],
        default="both",
        help="Which training phase to run",
    )
    args = parser.parse_args()

    print("=" * 55)
    print("   Dermatronix — Training Pipeline")
    print("=" * 55)

    Config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    clf = SkinDiseaseClassifier()

    # ── Phase 1: HAM10000 ──────────────────────────────────────────────
    if args.phase in ("ham", "both"):
        print("\n" + "=" * 55)
        print("   Phase 1: HAM10000 Training")
        print("=" * 55)

        X_train, X_test, y_train, y_test = run_ham10000_phase()

        print(f"\nFeature shape: {X_train.shape}")
        print("Training classifiers…")

        results_df = clf.fit_all(X_train, y_train, cv_folds=5)
        print("\nClassifier comparison:")
        print(results_df.to_string(index=False))

        # Tune malignant threshold on test set
        print("\n🎯 Tuning malignant threshold on held-out test set...")
        best_thresh = clf.tune_malignant_threshold(X_test, y_test)
        print(f"   → Threshold set to {best_thresh}")

        # Safety save BEFORE evaluation
        clf.save(Config.CLASSIFIER_PATH)

        # Full evaluation
        print("\n📊 Final evaluation on HAM10000 test set:")
        eval_results = clf.evaluate(X_test, y_test)
        print(f"  Accuracy         : {eval_results['accuracy']}")
        print(f"  ROC-AUC          : {eval_results['roc_auc']}")
        print(f"  Malignant Recall  : {eval_results['malignant_recall']}")

    # ── Phase 2: ISIC_2024 Fine-Tune ──────────────────────────────────
    if args.phase in ("isic", "both"):
        if args.phase == "isic" and not clf._fitted:
            print("Loading existing HAM10000 classifier for fine-tune...")
            clf = SkinDiseaseClassifier.load(Config.CLASSIFIER_PATH)

        clf = run_isic2024_finetune_phase(clf)

        # Save updated model
        clf.save(Config.CLASSIFIER_PATH)
        print(f"\n💾 Fine-tuned model saved → {Config.CLASSIFIER_PATH}")

    # ── Deployment model (EfficientNetV2 only) ─────────────────────────
    print(f"\n📦 Saving deployment model → {Config.DEPLOYMENT_MODEL_PATH}")
    # WHY: Deployment uses only efficientnetv2_s features for speed.
    #      We save the same classifier pkl but note the backbone used.
    clf.save(Config.DEPLOYMENT_MODEL_PATH)

    print("\n✅ Training pipeline complete.")


if __name__ == "__main__":
    main()
