"""Upgraded RFMiD eye disease training script (MobileNetV2 + optional Random Forest head).

Fixes compared to root train.py:
  - Uses relative paths and tf.data (no 3+ GB float64 RAM spike)
  - Uses mobilenet_v2.preprocess_input ([-1, 1]) instead of / 255.0
  - Correct alpha-balanced focal loss (alpha for positives, 1 - alpha for negatives)
  - Keeps BatchNormalization frozen during fine-tuning
  - Evaluates on Test_Set and saves per-class ROC-AUC metrics JSON
  - Optional --train-rf fits a Random Forest on MobileNetV2 embeddings (matches PDF slide 9)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

ROOT = Path(__file__).resolve().parent.parent
IMG_SIZE = 224


def focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        alpha_t = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)
        return tf.reduce_mean(-alpha_t * tf.pow(1.0 - pt, gamma) * tf.math.log(pt))

    return loss


def load_split(csv_path: Path, img_dir: Path, batch_size: int, shuffle: bool, seed: int):
    df = pd.read_csv(csv_path)
    label_cols = list(df.columns[1:])
    paths = [str(img_dir / f"{img_id}.png") for img_id in df["ID"]]
    valid_mask = [Path(p).exists() for p in paths]
    paths = [p for p, ok in zip(paths, valid_mask) if ok]
    labels = df.loc[valid_mask, label_cols].to_numpy(dtype=np.float32)

    def _load(path, y):
        raw = tf.io.read_file(path)
        img = tf.io.decode_png(raw, channels=3)
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        return tf.cast(img, tf.float32), y

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), label_cols, labels


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base.trainable = False

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.06)(x)
    x = layers.RandomZoom(0.1)(x)
    x = preprocess_input(x)
    x = base(x, training=False)
    features = layers.GlobalAveragePooling2D(name="embedding")(x)
    x = layers.Dropout(0.4)(features)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="predictions")(x)
    return models.Model(inputs, outputs), base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "train")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-head", type=int, default=25)
    parser.add_argument("--epochs-fine", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-rf", action="store_true", help="Train RandomForest on MobileNetV2 embeddings.")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, label_cols, y_train = load_split(
        args.data_root / "Training_Set/Training_Set/RFMiD_Training_Labels.csv",
        args.data_root / "Training_Set/Training_Set/Training",
        args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    val_ds, _, _ = load_split(
        args.data_root / "Evaluation_Set/Evaluation_Set/RFMiD_Validation_Labels.csv",
        args.data_root / "Evaluation_Set/Evaluation_Set/Validation",
        args.batch_size,
        shuffle=False,
        seed=args.seed,
    )
    test_ds, _, y_test = load_split(
        args.data_root / "Test_Set/Test_Set/RFMiD_Testing_Labels.csv",
        args.data_root / "Test_Set/Test_Set/Test",
        args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    model, base = build_model(len(label_cols))
    ckpt_path = args.output_dir / "eye_disease_mobilenetv2_v2.keras"
    callbacks = [
        EarlyStopping(monitor="val_auc", mode="max", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=3),
        ModelCheckpoint(str(ckpt_path), monitor="val_auc", mode="max", save_best_only=True),
    ]

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss=focal_loss(),
        metrics=[tf.keras.metrics.AUC(name="auc", multi_label=False)],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, callbacks=callbacks)

    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss=focal_loss(),
        metrics=[tf.keras.metrics.AUC(name="auc", multi_label=False)],
    )
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_fine, callbacks=callbacks)

    best_model = tf.keras.models.load_model(str(ckpt_path), custom_objects={"loss": focal_loss()})
    y_pred = best_model.predict(test_ds)
    per_class_auc = {}
    for i, col in enumerate(label_cols):
        if len(np.unique(y_test[:, i])) == 2:
            per_class_auc[col] = round(float(roc_auc_score(y_test[:, i], y_pred[:, i])), 4)

    macro_auc = float(np.mean(list(per_class_auc.values()))) if per_class_auc else None
    meta = {
        "architecture": "MobileNetV2",
        "preprocessing": "mobilenet_v2.preprocess_input (embedded inside model graph)",
        "label_columns": label_cols,
        "test_macro_auc": round(macro_auc, 4) if macro_auc is not None else None,
        "test_disease_risk_auc": per_class_auc.get("Disease_Risk"),
        "per_class_test_auc": per_class_auc,
    }
    (args.output_dir / "eye_disease_mobilenetv2_v2_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Saved model: {ckpt_path} | Test macro AUC: {macro_auc:.4f}")

    if args.train_rf:
        print("Extracting MobileNetV2 embeddings for Random Forest head...")
        emb_model = models.Model(best_model.input, best_model.get_layer("embedding").output)
        X_tr_emb = emb_model.predict(train_ds.map(lambda x, y: (x, y)))
        X_te_emb = emb_model.predict(test_ds)
        rf = RandomForestClassifier(n_estimators=200, random_state=args.seed, n_jobs=-1, class_weight="balanced")
        rf.fit(X_tr_emb, y_train[:, 0].astype(int))
        rf_auc = float(roc_auc_score(y_test[:, 0].astype(int), rf.predict_proba(X_te_emb)[:, 1]))
        rf_path = args.output_dir / "eye_disease_rf.joblib"
        joblib.dump(rf, rf_path)
        print(f"Saved Random Forest (Disease_Risk) to {rf_path} | Test AUC: {rf_auc:.4f}")


if __name__ == "__main__":
    main()
