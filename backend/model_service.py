"""Model loading, inference, quiz generation, and 60/40 eye-power fusion."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image

from backend.labels import (
    ALL_SYMPTOMS,
    RFMID_LABELS,
    SURFACE_SYMPTOMS,
    calculate_symptom_match,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
IMG_SIZE = 224


def _focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    import tensorflow as tf

    def loss(y_true, y_pred):
        bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
        pt = tf.exp(-bce)
        return alpha * tf.pow(1 - pt, gamma) * bce

    return loss


def classify_diopter(diopter: float) -> tuple[str, str]:
    """Return (condition_label, severity) from estimated spherical diopter."""
    abs_d = abs(diopter)
    if abs_d < 0.5:
        return "Normal (Emmetropia)", "Normal"
    if diopter < 0:
        if abs_d < 3.0:
            return "Mild Myopia (Nearsightedness)", "Low"
        if abs_d < 6.0:
            return "Moderate Myopia (Nearsightedness)", "Moderate"
        return "High Myopia (Nearsightedness)", "High"
    if abs_d < 2.0:
        return "Mild Hyperopia (Farsightedness)", "Low"
    if abs_d < 5.0:
        return "Moderate Hyperopia (Farsightedness)", "Moderate"
    return "High Hyperopia (Farsightedness)", "High"


def generate_quiz_questions(count: int = 10) -> list[dict[str, Any]]:
    """Generate randomized visual acuity MCQ optotype questions (large → medium → small)."""
    tiers: list[tuple[str, int, str]] = (
        [("large", 72, "Large (6/36 eq.)")] * 3
        + [("medium", 44, "Medium (6/18 eq.)")] * 4
        + [("small", 22, "Small (6/9 eq.)")] * 3
    )
    if count != 10:
        tiers = [tiers[i % len(tiers)] for i in range(count)]

    questions: list[dict[str, Any]] = []
    for idx, (size_tier, font_px, tier_label) in enumerate(tiers, start=1):
        answer = random.randint(10, 99) if size_tier != "small" else random.randint(11, 98)
        distractors: set[int] = set()
        while len(distractors) < 3:
            delta = random.choice([-11, -9, -4, -3, -2, -1, 1, 2, 3, 4, 9, 11])
            cand = max(10, min(99, answer + delta))
            if cand != answer:
                distractors.add(cand)
        options_values = [answer, *list(distractors)]
        random.shuffle(options_values)
        option_labels = ["A", "B", "C", "D"]
        correct_key = option_labels[options_values.index(answer)]
        questions.append(
            {
                "id": idx,
                "size_tier": size_tier,
                "tier_label": tier_label,
                "font_px": font_px,
                "prompt": str(answer),
                "options": [
                    {"key": label, "value": str(val)}
                    for label, val in zip(option_labels, options_values)
                ],
                "correct_key": correct_key,
            }
        )
    return questions


class OptiCareModels:
    """Lazy/startup container for disease CNN, red reflex DenseNet, and quiz KNN."""

    def __init__(self) -> None:
        self.disease_model: Any = None
        self.disease_model_path: str | None = None
        self.disease_uses_raw_255: bool = True

        self.densenet_model: Any = None
        self.densenet_meta: dict[str, Any] | None = None

        self.knn_model: Any = None
        self.knn_meta: dict[str, Any] | None = None

        self.rf_model: Any = None
        self.load_errors: dict[str, str] = {}

    def load_all(self) -> None:
        self._load_disease_model()
        self._load_densenet_model()
        self._load_knn_model()
        self._load_rf_model()

    def _load_disease_model(self) -> None:
        v2_path = MODELS_DIR / "eye_disease_mobilenetv2_v2.keras"
        best_path = ROOT / "best_eye_disease_model.keras"
        final_path = ROOT / "final_eye_disease_model.keras"

        target = v2_path if v2_path.exists() else best_path if best_path.exists() else final_path
        if not target.exists():
            self.load_errors["disease_cnn"] = "No disease CNN model file found."
            return
        try:
            import tensorflow as tf

            self.disease_model = tf.keras.models.load_model(
                str(target),
                custom_objects={"loss": _focal_loss()},
                compile=False,
            )
            self.disease_model_path = target.name
            self.disease_uses_raw_255 = target == v2_path
        except Exception as exc:
            self.load_errors["disease_cnn"] = str(exc)

    def _load_densenet_model(self) -> None:
        model_path = MODELS_DIR / "eye_power_densenet.keras"
        meta_path = MODELS_DIR / "eye_power_densenet_meta.json"
        if not model_path.exists():
            return
        try:
            import tensorflow as tf

            self.densenet_model = tf.keras.models.load_model(str(model_path), compile=False)
            if meta_path.exists():
                self.densenet_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.load_errors["eye_power_densenet"] = str(exc)

    def _load_knn_model(self) -> None:
        model_path = MODELS_DIR / "eye_power_knn.joblib"
        meta_path = MODELS_DIR / "eye_power_knn_meta.json"
        if not model_path.exists():
            return
        try:
            self.knn_model = joblib.load(model_path)
            if meta_path.exists():
                self.knn_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.load_errors["eye_power_knn"] = str(exc)

    def _load_rf_model(self) -> None:
        rf_path = MODELS_DIR / "eye_disease_rf.joblib"
        if not rf_path.exists():
            return
        try:
            self.rf_model = joblib.load(rf_path)
        except Exception as exc:
            self.load_errors["random_forest"] = str(exc)

    def status(self) -> dict[str, Any]:
        return {
            "disease_cnn": {
                "loaded": self.disease_model is not None,
                "model_file": self.disease_model_path,
                "architecture": "MobileNetV2 (46 RFMiD labels, aligned)",
                "preprocessing": "mobilenet_v2.preprocess_input"
                if self.disease_uses_raw_255
                else "pixel / 255.0 (legacy checkpoint)",
                "error": self.load_errors.get("disease_cnn"),
            },
            "eye_power_densenet": {
                "loaded": self.densenet_model is not None,
                "architecture": "DenseNet121 (Red Reflex, 60% weight)",
                "mode": self.densenet_meta.get("mode") if self.densenet_meta else None,
                "metrics": self.densenet_meta.get("validation_metrics") if self.densenet_meta else None,
                "error": self.load_errors.get("eye_power_densenet"),
            },
            "eye_power_knn": {
                "loaded": self.knn_model is not None,
                "architecture": "StandardScaler + KNeighborsRegressor (Quiz, 40% weight)",
                "is_synthetic_demo": bool(self.knn_meta.get("is_synthetic_demo")) if self.knn_meta else False,
                "cv_mae_diopters": self.knn_meta.get("cv_mae_diopters") if self.knn_meta else None,
                "num_samples": self.knn_meta.get("num_samples") if self.knn_meta else None,
                "error": self.load_errors.get("eye_power_knn"),
            },
            "random_forest": {
                "loaded": self.rf_model is not None,
                "architecture": "RandomForestClassifier (optional slide-9 head)",
                "error": self.load_errors.get("random_forest"),
            },
            "supported_symptoms": list(ALL_SYMPTOMS),
        }

    def predict_disease(
        self,
        image_bytes: bytes,
        symptoms: list[str],
        threshold: float = 0.5,
        top_k: int = 6,
    ) -> dict[str, Any]:
        if self.disease_model is None:
            raise RuntimeError(self.load_errors.get("disease_cnn", "Disease model is not loaded."))

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        arr = np.asarray(img, dtype=np.float32)
        if not self.disease_uses_raw_255:
            arr = arr / 255.0
        batch = np.expand_dims(arr, axis=0)

        preds = np.asarray(self.disease_model.predict(batch, verbose=0)[0], dtype=np.float64)
        disease_risk = float(np.clip(preds[0], 0.0, 1.0))

        findings: list[dict[str, Any]] = []
        for idx in range(1, len(RFMID_LABELS)):
            lbl = RFMID_LABELS[idx]
            prob = float(np.clip(preds[idx], 0.0, 1.0))
            sym_match = calculate_symptom_match(symptoms, lbl)
            findings.append(
                {
                    "code": lbl.code,
                    "name": lbl.name,
                    "category": lbl.category,
                    "probability": round(prob, 4),
                    "percent": round(prob * 100.0, 1),
                    "symptom_match": round(sym_match, 3),
                    "associated_symptoms": list(lbl.symptom_keys),
                    "above_threshold": prob >= threshold,
                }
            )

        findings.sort(key=lambda item: item["probability"], reverse=True)
        top_findings = findings[:top_k]
        top_prob = top_findings[0]["probability"] if top_findings else 0.0
        flagged = [item for item in findings if item["above_threshold"]]
        is_normal = disease_risk < threshold and len(flagged) == 0

        if is_normal:
            severity = "Normal"
            primary_label = "Normal Retina (No strong abnormality detected)"
            recommendation = (
                "No high-confidence retinal abnormality was detected. Maintain routine annual eye check-ups."
            )
        elif disease_risk >= 0.75 or top_prob >= 0.75:
            severity = "High"
            primary_label = top_findings[0]["name"]
            recommendation = (
                "High screening risk detected. Schedule a prompt comprehensive exam with an ophthalmologist."
            )
        elif disease_risk >= 0.50 or top_prob >= 0.50:
            severity = "Moderate"
            primary_label = top_findings[0]["name"]
            recommendation = (
                "Possible retinal finding detected. Consider visiting an eye specialist within 1–2 weeks."
            )
        else:
            severity = "Low"
            primary_label = top_findings[0]["name"]
            recommendation = (
                "Mild/borderline signal observed. Routine follow-up or repeat fundus screening is advised."
            )

        surface_selected = sorted(set(symptoms) & SURFACE_SYMPTOMS)
        surface_note = (
            f"Reported {', '.join(surface_selected)} typically relate to anterior/surface eye issues "
            "(e.g., dry eye or conjunctivitis) which may not appear on a retinal fundus image."
            if surface_selected
            else None
        )

        return {
            "model_file": self.disease_model_path,
            "threshold": threshold,
            "disease_risk": round(disease_risk, 4),
            "disease_risk_percent": round(disease_risk * 100.0, 1),
            "is_normal": is_normal,
            "severity": severity,
            "primary_finding": primary_label,
            "flagged_count": len(flagged),
            "top_predictions": top_findings,
            "reported_symptoms": symptoms,
            "surface_symptom_note": surface_note,
            "recommendation": recommendation,
            "note": (
                "RFMiD focal-loss sigmoid outputs are uncalibrated screening scores, not confirmed clinical probabilities."
            ),
            "disclaimer": (
                "This AI system is for educational and screening purposes only. It does not replace professional medical advice."
            ),
        }

    def predict_eye_power(
        self,
        accuracy_large: float,
        accuracy_medium: float,
        accuracy_small: float,
        total_accuracy: float,
        avg_response_sec: float,
        red_reflex_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        # 1. KNN branch (40% weight in full fusion)
        features = np.array(
            [[accuracy_large, accuracy_medium, accuracy_small, total_accuracy, avg_response_sec]],
            dtype=np.float32,
        )
        if self.knn_model is not None:
            knn_diopter = float(self.knn_model.predict(features)[0])
            knn_source = (
                "synthetic_demo_knn"
                if (self.knn_meta and self.knn_meta.get("is_synthetic_demo"))
                else "trained_knn"
            )
        else:
            # Transparent heuristic fallback if joblib is missing
            penalty = (
                (1.0 - accuracy_small) * 2.2
                + (1.0 - accuracy_medium) * 1.4
                + (1.0 - accuracy_large) * 0.8
            )
            knn_diopter = -round(penalty, 2)
            knn_source = "heuristic_fallback"

        knn_diopter = round(max(-10.0, min(6.0, knn_diopter)), 2)

        # 2. DenseNet121 red reflex branch (60% weight in full fusion)
        cnn_result: dict[str, Any] = {
            "available": False,
            "diopter": None,
            "predicted_class": None,
            "probabilities": None,
            "message": (
                "DenseNet121 red reflex model is not yet trained. "
                "Train it with training/train_eye_power_cnn.py and save to models/eye_power_densenet.keras."
            ),
        }

        if red_reflex_bytes is not None and self.densenet_model is not None:
            img = Image.open(io.BytesIO(red_reflex_bytes)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            arr = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)
            raw_pred = np.asarray(self.densenet_model.predict(arr, verbose=0)[0], dtype=np.float64)
            mode = self.densenet_meta.get("mode", "regression") if self.densenet_meta else "regression"

            if mode == "regression":
                cnn_d = round(float(raw_pred[0]), 2)
                cnn_result = {
                    "available": True,
                    "mode": "regression",
                    "diopter": cnn_d,
                    "predicted_class": None,
                    "probabilities": None,
                    "message": "Predicted using trained DenseNet121 red reflex regressor.",
                }
            else:
                class_names = (
                    self.densenet_meta.get("class_names", []) if self.densenet_meta else []
                )
                top_idx = int(np.argmax(raw_pred))
                pred_cls = class_names[top_idx] if top_idx < len(class_names) else f"class_{top_idx}"
                probs = {
                    (class_names[i] if i < len(class_names) else f"class_{i}"): round(float(raw_pred[i]), 4)
                    for i in range(len(raw_pred))
                }
                cnn_result = {
                    "available": True,
                    "mode": "classification",
                    "diopter": None,
                    "predicted_class": pred_cls,
                    "probabilities": probs,
                    "message": "Predicted using trained DenseNet121 red reflex classifier.",
                }
        elif red_reflex_bytes is None and self.densenet_model is not None:
            cnn_result["message"] = "No red reflex image uploaded. Showing quiz KNN estimate only."

        # 3. 60/40 fusion when both output diopters
        if cnn_result["available"] and cnn_result.get("diopter") is not None:
            final_diopter = round(0.6 * float(cnn_result["diopter"]) + 0.4 * knn_diopter, 2)
            fusion_mode = "hybrid_60_densenet_40_knn"
        else:
            final_diopter = knn_diopter
            fusion_mode = "quiz_only_awaiting_densenet"

        condition, severity = classify_diopter(final_diopter)

        return {
            "final_diopter": final_diopter,
            "formatted_diopter": f"{final_diopter:+.2f} D",
            "condition": condition,
            "severity": severity,
            "fusion_mode": fusion_mode,
            "knn_branch": {
                "source": knn_source,
                "is_synthetic_demo": knn_source == "synthetic_demo_knn",
                "weight_in_full_fusion": 0.4,
                "diopter": knn_diopter,
                "features": {
                    "accuracy_large": round(accuracy_large, 3),
                    "accuracy_medium": round(accuracy_medium, 3),
                    "accuracy_small": round(accuracy_small, 3),
                    "total_accuracy": round(total_accuracy, 3),
                    "avg_response_sec": round(avg_response_sec, 2),
                },
            },
            "densenet_branch": {
                "weight_in_full_fusion": 0.6,
                **cnn_result,
            },
            "disclaimer": (
                "Screening estimate only. Confirm corrective lens prescription with an optometrist or ophthalmologist."
            ),
        }
