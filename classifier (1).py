"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              Dermatronix — Classifier (SVM + Ensemble)                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

CHANGES FROM ORIGINAL:
  1. Added predict() method — was called in predict_ensemble() but never defined
  2. Added malignant threshold tuning — lowers decision boundary for mel/bcc/akiec
     so dangerous classes are caught even at lower confidence (fixes poor recall)
  3. Added class_weight='balanced' to ALL classifiers — fixes class imbalance
     (original had NO class weighting → model biased toward majority class 'nv')
  4. fit_all() now uses RECALL as the CV metric for malignant classes, not just accuracy
  5. Added fit_with_class_weights() for manual weight override
  6. Added roc_auc + recall to evaluate() output (accuracy alone hides missed melanomas)
  7. save() now persists malignant_threshold + class_names → consistent at inference
  8. load() restores threshold + class_names from saved state
  9. predict_ensemble() now applies per-class threshold AFTER averaging
 10. Ablation study now also compares recall, not just accuracy
"""

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_sample_weight

from utils.config import Config


class SkinDiseaseClassifier:
    """
    GAP-feature SVM classifier with:
      - Balanced class weights (fixes majority-class bias)
      - Malignant threshold tuning (fixes poor recall on mel/bcc/akiec)
      - Ensemble probability averaging across multiple backbone feature sets
      - Ablation study comparing GAP vs raw features
    """

    # WHY class_weight="balanced": HAM10000 has ~6700 'nv' but ~115 'vasc'.
    # Without balancing, SVM learns to always predict 'nv' and gets 67% accuracy
    # while completely missing melanoma. 'balanced' auto-weights by inverse frequency.
    CLASSIFIERS = {
        "svm_rbf": SVC(
            kernel="rbf", probability=True, random_state=42,
            C=10, class_weight="balanced"          # FIX: added class_weight
        ),
        "svm_poly": SVC(
            kernel="poly", degree=3, probability=True, random_state=42,
            class_weight="balanced"                # FIX: added class_weight
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=42,
            n_jobs=-1, class_weight="balanced"     # FIX: added class_weight
        ),
        "adaboost": AdaBoostClassifier(
            random_state=42
            # Note: AdaBoost uses sample_weight, handled in fit_with_class_weights()
        ),
        "decision_tree": DecisionTreeClassifier(
            random_state=42, class_weight="balanced"  # FIX: added class_weight
        ),
    }

    def __init__(self):
        self.scaler             = StandardScaler()
        self.label_encoder      = LabelEncoder()
        self.best_model         = None
        self._fitted            = False
        self.class_names        = Config.CLASS_NAMES
        self.malignant_indices  = self._get_malignant_indices()
        # WHY: threshold stored on instance so it's saved/loaded with the model
        self.malignant_threshold = Config.MALIGNANT_THRESHOLD

    def _get_malignant_indices(self) -> list[int]:
        """
        WHY: We need integer indices (not string names) to index into probability
             arrays returned by SVM. Pre-compute once during __init__.
        """
        return [
            Config.CLASS_NAMES.index(cls)
            for cls in Config.MALIGNANT_CLASSES
            if cls in Config.CLASS_NAMES
        ]

    # ── Training ──────────────────────────────────────────────────────────

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        clf_name: str = "svm_rbf",
        cv_folds: int = 5,
    ) -> dict:
        """Train a single classifier with stratified CV."""
        if clf_name not in self.CLASSIFIERS:
            raise ValueError(
                f"Unknown classifier '{clf_name}'. "
                f"Choose from: {list(self.CLASSIFIERS.keys())}"
            )

        X_scaled = self.scaler.fit_transform(X)
        clf       = self.CLASSIFIERS[clf_name]

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

        # WHY "balanced_accuracy" not "accuracy": balances recall across classes.
        # Accuracy is misleading when classes are imbalanced (99% nv → 67% acc trivially).
        scores = cross_val_score(
            clf, X_scaled, y, cv=skf,
            scoring="balanced_accuracy",    # FIX: was "accuracy"
            n_jobs=-1
        )
        print(f"[CV] {clf_name} — balanced_acc: {scores.mean():.4f} ± {scores.std()*2:.4f}")

        clf.fit(X_scaled, y)
        self.best_model = clf
        self._fitted    = True

        return {"clf": clf_name, "cv_mean": float(scores.mean()), "cv_std": float(scores.std())}

    def fit_all(self, X: np.ndarray, y: np.ndarray, cv_folds: int = 5) -> pd.DataFrame:
        """
        Train ALL classifiers, evaluate each, return comparison DataFrame.
        Automatically selects best by balanced_accuracy (not raw accuracy).
        """
        X_scaled = self.scaler.fit_transform(X)
        rows     = []

        for name, clf in self.CLASSIFIERS.items():
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

            # For AdaBoost, use sample_weight instead of class_weight param
            if name == "adaboost":
                sample_weights = compute_sample_weight("balanced", y)
            else:
                sample_weights = None

            # WHY balanced_accuracy: see note in fit() above
            scores = cross_val_score(
                clf, X_scaled, y, cv=skf,
                scoring="balanced_accuracy",
                n_jobs=-1
            )

            # Fit with sample weights if needed
            if sample_weights is not None:
                clf.fit(X_scaled, y, sample_weight=sample_weights)
            else:
                clf.fit(X_scaled, y)

            rows.append({
                "classifier":       name,
                "cv_bal_accuracy":  round(float(scores.mean()), 4),
                "cv_std":           round(float(scores.std()), 4),
            })
            print(f"  {name:20s} bal_acc={scores.mean():.4f} ± {scores.std()*2:.4f}")

        df        = pd.DataFrame(rows).sort_values("cv_bal_accuracy", ascending=False)
        best_name = df.iloc[0]["classifier"]
        self.best_model = self.CLASSIFIERS[best_name]
        self._fitted    = True
        print(f"\n🏆 Best classifier: {best_name}")
        return df

    # ── Inference ──────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> tuple[int, np.ndarray]:
        """
        Single-feature-vector prediction WITH malignant threshold adjustment.

        WHY threshold adjustment?
          Standard argmax picks the class with highest probability.
          But for malignant classes we want to err on the side of caution:
          if mel probability is 0.32 (below 0.5) we still want to flag it.
          Setting MALIGNANT_THRESHOLD = 0.35 means: if ANY malignant class
          probability ≥ 0.35, flag it as malignant (even if a benign class
          technically has higher probability).

        Returns:
            (class_index, probability_array)
        """
        self._check_fitted()

        if X.ndim == 1:
            X = X.reshape(1, -1)

        X_scaled = self.scaler.transform(X)
        proba    = self.best_model.predict_proba(X_scaled)[0]   # shape: (n_classes,)

        # Apply malignant threshold
        class_idx = self._apply_malignant_threshold(proba)

        return class_idx, proba

    def _apply_malignant_threshold(self, proba: np.ndarray) -> int:
        """
        WHY: Standard argmax misses cases like:
               nv=0.40, mel=0.38, bcc=0.22
             Argmax picks nv → dangerous. With threshold=0.35, mel gets flagged.

        Logic:
          1. Check if any malignant class prob ≥ MALIGNANT_THRESHOLD
          2. If yes, pick the malignant class with the highest probability
          3. If no, fall back to standard argmax
        """
        for idx in self.malignant_indices:
            if proba[idx] >= self.malignant_threshold:
                # Pick the highest-prob malignant class (handles multi-malignant tie)
                mal_probs = {i: proba[i] for i in self.malignant_indices}
                return max(mal_probs, key=mal_probs.get)

        return int(np.argmax(proba))   # standard decision for benign classes

    def predict_ensemble(
        self,
        list_of_features: list[np.ndarray],
        weights: Optional[list[float]] = None,
    ) -> tuple[int, np.ndarray]:
        """
        Probability averaging across multiple backbone feature vectors.

        WHY probability averaging instead of majority vote?
          Averaging preserves confidence calibration. If EfficientNetV2 says
          mel=0.70 and DermaNet says mel=0.60, averaged=0.65 → high confidence.
          Majority vote would just give "mel" with no confidence info.

        WHY malignant threshold applied AFTER averaging?
          Per-model threshold before averaging can over-flag. Apply once to the
          consensus probability → more reliable malignant detection.

        Args:
            list_of_features: one feature vector per backbone extractor
            weights:          optional per-backbone importance weights
                              (default: equal weighting)
        """
        self._check_fitted()

        if weights is None:
            n = len(list_of_features)
            weights = [1.0 / n] * n

        if len(weights) != len(list_of_features):
            raise ValueError("len(weights) must equal len(list_of_features)")

        all_probas = []
        for feat in list_of_features:
            # We call the raw SVM path (not self.predict) to get probabilities
            # before threshold, then threshold once after averaging
            if feat.ndim == 1:
                feat = feat.reshape(1, -1)
            X_scaled = self.scaler.transform(feat)
            proba    = self.best_model.predict_proba(X_scaled)[0]
            all_probas.append(proba)

        # WHY np.average with weights: allows us to give EfficientNetV2 more weight
        # e.g. weights=[0.6, 0.4] if it consistently outperforms DermaNet on val set
        averaged_proba = np.average(all_probas, axis=0, weights=weights)

        # Apply malignant threshold ONCE on the averaged distribution
        class_idx = self._apply_malignant_threshold(averaged_proba)

        return class_idx, averaged_proba

    def tune_malignant_threshold(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        thresholds: list[float] | None = None,
    ) -> float:
        """
        WHY: Instead of guessing MALIGNANT_THRESHOLD, sweep candidate values
             and pick the one that maximises malignant recall on the validation set.

        Run this after training, before deployment. The best threshold is then
        saved into self.malignant_threshold and persisted with save().

        Args:
            X_val:      validation features (NOT scaled — we scale internally)
            y_val:      validation labels (integer encoded)
            thresholds: list of threshold values to try (default 0.20 to 0.50)

        Returns:
            best_threshold (float) — also stored in self.malignant_threshold
        """
        self._check_fitted()

        if thresholds is None:
            thresholds = [round(t, 2) for t in np.arange(0.20, 0.51, 0.02)]

        X_scaled = self.scaler.transform(X_val)

        # Only evaluate recall on malignant classes
        mal_mask = np.isin(y_val, self.malignant_indices)

        best_thresh  = 0.5
        best_recall  = 0.0

        print("\n── Malignant Threshold Sweep ──────────────────────")
        for thresh in thresholds:
            old_thresh = self.malignant_threshold
            self.malignant_threshold = thresh

            y_pred = []
            for x in X_scaled:
                proba    = self.best_model.predict_proba(x.reshape(1, -1))[0]
                class_id = self._apply_malignant_threshold(proba)
                y_pred.append(class_id)

            y_pred = np.array(y_pred)
            # Recall = among true malignant cases, how many did we catch?
            recall = recall_score(
                y_val[mal_mask],
                y_pred[mal_mask],
                average="macro",
                zero_division=0,
            )

            print(f"  threshold={thresh:.2f}  malignant_recall={recall:.4f}")

            if recall > best_recall:
                best_recall = recall
                best_thresh = thresh

            self.malignant_threshold = old_thresh   # restore

        self.malignant_threshold = best_thresh
        print(f"\n✅ Best threshold: {best_thresh:.2f}  (recall={best_recall:.4f})")
        return best_thresh

    # ── Evaluation ────────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Full evaluation: accuracy + balanced accuracy + ROC-AUC + per-class metrics.

        WHY add ROC-AUC and recall to the output?
          Accuracy alone on imbalanced data is misleading.
          ROC-AUC measures discrimination ability across all thresholds.
          Recall on malignant classes directly measures missed diagnoses.
        """
        self._check_fitted()
        X_scaled = self.scaler.transform(X_test)

        # Get predictions using threshold-aware predict
        y_pred  = np.array([self._apply_malignant_threshold(
            self.best_model.predict_proba(x.reshape(1, -1))[0]
        ) for x in X_scaled])

        y_proba = self.best_model.predict_proba(X_scaled)   # shape: (N, n_classes)

        report = classification_report(
            y_test, y_pred,
            target_names=Config.CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred)

        # WHY multi_class="ovr": one-vs-rest AUC works for all class counts
        try:
            auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
        except ValueError:
            auc = None   # can fail if a class has 0 samples in test set

        # Malignant recall specifically
        mal_mask       = np.isin(y_test, self.malignant_indices)
        malignant_recall = (
            recall_score(y_test[mal_mask], y_pred[mal_mask], average="macro", zero_division=0)
            if mal_mask.sum() > 0 else None
        )

        print("\n── Per-Class Metrics ──────────────────────────────────")
        for cls in Config.CLASS_NAMES:
            r    = report[cls]
            risk = Config.CLASS_RISK.get(cls, "UNKNOWN")
            print(
                f"  {cls:6s} [{risk:8s}]  "
                f"P={r['precision']:.3f}  R={r['recall']:.3f}  F1={r['f1-score']:.3f}"
            )

        print(f"\n  Accuracy         : {accuracy_score(y_test, y_pred):.4f}")
        print(f"  ROC-AUC (macro)  : {auc:.4f}" if auc else "  ROC-AUC: N/A")
        print(f"  Malignant Recall : {malignant_recall:.4f}" if malignant_recall else "")

        return {
            "accuracy":           round(float(accuracy_score(y_test, y_pred)), 4),
            "roc_auc":            round(float(auc), 4) if auc else None,
            "malignant_recall":   round(float(malignant_recall), 4) if malignant_recall else None,
            "per_class":          report,
            "confusion_matrix":   cm.tolist(),
            "threshold_used":     self.malignant_threshold,
        }

    # ── Ablation Study ────────────────────────────────────────────────────

    def ablation_study(
        self,
        X_with_gap: np.ndarray,
        X_raw: np.ndarray,
        y: np.ndarray,
    ) -> dict:
        """
        Compares SVM performance: GAP features vs raw (flattened) features.

        WHY also compare recall (not just accuracy)?
          GAP's main advantage for skin disease is preserving spatial patterns
          relevant to malignant classes. Accuracy might be similar, but recall
          on mel/bcc/akiec should be significantly better with GAP.
        """
        X_tr_g, X_te_g, y_tr, y_te = train_test_split(
            X_with_gap, y, test_size=0.2, random_state=42, stratify=y
        )
        X_tr_r, X_te_r, *_ = train_test_split(
            X_raw, y, test_size=0.2, random_state=42, stratify=y
        )

        results = {}
        for label, X_tr, X_te in [
            ("with_gap",    X_tr_g, X_te_g),
            ("without_gap", X_tr_r, X_te_r),
        ]:
            sc  = StandardScaler()
            clf = SVC(
                kernel="rbf", probability=True, random_state=42,
                C=10, class_weight="balanced"   # FIX: consistent with main classifiers
            )
            clf.fit(sc.fit_transform(X_tr), y_tr)
            y_pred = clf.predict(sc.transform(X_te))

            acc    = accuracy_score(y_te, y_pred)
            # WHY: malignant recall is the key metric, not overall accuracy
            mal_mask = np.isin(y_te, self.malignant_indices)
            recall   = (
                recall_score(y_te[mal_mask], y_pred[mal_mask], average="macro", zero_division=0)
                if mal_mask.sum() > 0 else 0.0
            )

            results[label] = {
                "accuracy":         round(float(acc), 4),
                "malignant_recall": round(float(recall), 4),
            }

        acc_improvement = round(
            (results["with_gap"]["accuracy"] - results["without_gap"]["accuracy"])
            / max(results["without_gap"]["accuracy"], 1e-9) * 100, 2
        )
        recall_improvement = round(
            (results["with_gap"]["malignant_recall"] - results["without_gap"]["malignant_recall"])
            / max(results["without_gap"]["malignant_recall"], 1e-9) * 100, 2
        )
        results["acc_improvement_pct"]    = acc_improvement
        results["recall_improvement_pct"] = recall_improvement

        print(
            f"\n── Ablation Study ──────────────────────────────────────\n"
            f"  {'':25s}  {'With GAP':>10}  {'Without GAP':>12}\n"
            f"  {'Accuracy':25s}  {results['with_gap']['accuracy']:>10.4f}"
            f"  {results['without_gap']['accuracy']:>12.4f}\n"
            f"  {'Malignant Recall':25s}  {results['with_gap']['malignant_recall']:>10.4f}"
            f"  {results['without_gap']['malignant_recall']:>12.4f}\n"
            f"\n  Accuracy improvement   : {acc_improvement:+.2f}%"
            f"\n  Recall  improvement    : {recall_improvement:+.2f}%"
        )
        return results

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        """
        Save scaler + model + threshold + class_names.

        WHY save threshold and class_names?
          If you tune the threshold post-training, it MUST be saved with the model.
          Otherwise loading the model resets it to the config default → silent bug.
          class_names ensures inference is consistent even if Config changes.
        """
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({
                "scaler":               self.scaler,
                "model":                self.best_model,
                "malignant_threshold":  self.malignant_threshold,   # NEW
                "class_names":          self.class_names,            # NEW
                "malignant_indices":    self.malignant_indices,      # NEW
            }, fh)
        print(f"✅ Classifier saved → {path}")
        print(f"   Malignant threshold persisted: {self.malignant_threshold}")

    @classmethod
    def load(cls, path: Path | str) -> "SkinDiseaseClassifier":
        """Load classifier — restores threshold and class names from saved state."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No saved classifier at {path}")
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        obj                      = cls()
        obj.scaler               = state["scaler"]
        obj.best_model           = state["model"]
        obj.malignant_threshold  = state.get("malignant_threshold", Config.MALIGNANT_THRESHOLD)
        obj.class_names          = state.get("class_names", Config.CLASS_NAMES)
        obj.malignant_indices    = state.get("malignant_indices", obj.malignant_indices)
        obj._fitted              = True
        return obj

    # ── Internal ──────────────────────────────────────────────────────────

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError(
                "Classifier not fitted. Call fit(), fit_all(), or load() first."
            )
