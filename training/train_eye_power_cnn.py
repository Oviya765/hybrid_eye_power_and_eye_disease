"""Train DenseNet121 on red reflex images for eye power prediction.

Supports both:
  - regression: predicts continuous diopter value (e.g., -1.25 D, +0.50 D)
  - classification: predicts refractive error class (e.g., Normal, Myopia, Hyperopia, Astigmatism)

Example usage (regression from CSV):
  python training/train_eye_power_cnn.py \
      --mode regression \
      --images-dir data/red_reflex/images \
      --labels-csv data/red_reflex/labels.csv \
      --image-col filename \
      --target-col diopter

Example usage (classification from class subfolders):
  python training/train_eye_power_cnn.py \
      --mode classification \
      --data-dir data/red_reflex/train \
      --val-dir data/red_reflex/val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

IMG_SIZE = 224
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def build_model(mode: str, num_classes: int, fine_tune: bool = False) -> tuple[tf.keras.Model, tf.keras.Model]:
    base = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = fine_tune

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomContrast(0.1)(x)
    x = preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)

    if mode == "regression":
        outputs = layers.Dense(1, activation="linear", name="diopter")(x)
    else:
        outputs = layers.Dense(num_classes, activation="softmax", name="refractive_class")(x)

    return models.Model(inputs=inputs, outputs=outputs), base


def load_image_tf(path: tf.Tensor) -> tf.Tensor:
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.cast(img, tf.float32)


def make_csv_datasets(
    images_dir: Path,
    labels_csv: Path,
    image_col: str,
    target_col: str,
    mode: str,
    batch_size: int,
    val_split: float,
    seed: int,
):
    df = pd.read_csv(labels_csv)
    df["full_path"] = df[image_col].astype(str).apply(lambda p: str(images_dir / p))
    df = df[df["full_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No matching images found in {images_dir} using {labels_csv}")

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    split_idx = int(len(df) * (1.0 - val_split))
    train_df, val_df = df.iloc[:split_idx], df.iloc[split_idx:]

    class_names: list[str] = []
    if mode == "classification":
        class_names = sorted(df[target_col].astype(str).unique().tolist())
        mapping = {name: i for i, name in enumerate(class_names)}
        y_train = train_df[target_col].astype(str).map(mapping).to_numpy(dtype=np.int32)
        y_val = val_df[target_col].astype(str).map(mapping).to_numpy(dtype=np.int32)
    else:
        y_train = train_df[target_col].to_numpy(dtype=np.float32)
        y_val = val_df[target_col].to_numpy(dtype=np.float32)

    def build_ds(paths, targets, shuffle: bool):
        ds = tf.data.Dataset.from_tensor_slices((paths, targets))
        if shuffle:
            ds = ds.shuffle(len(paths), seed=seed)
        ds = ds.map(lambda p, y: (load_image_tf(p), y), num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return (
        build_ds(train_df["full_path"].tolist(), y_train, shuffle=True),
        build_ds(val_df["full_path"].tolist(), y_val, shuffle=False),
        class_names,
    )


def make_dir_datasets(data_dir: Path, val_dir: Path | None, batch_size: int, val_split: float, seed: int):
    if val_dir:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size, seed=seed
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            val_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size, shuffle=False
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=val_split,
            subset="training",
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=batch_size,
            seed=seed,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=val_split,
            subset="validation",
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=batch_size,
            seed=seed,
        )
    class_names = list(train_ds.class_names)
    return train_ds.prefetch(tf.data.AUTOTUNE), val_ds.prefetch(tf.data.AUTOTUNE), class_names


def compile_model(model: tf.keras.Model, mode: str, lr: float):
    if mode == "regression":
        model.compile(
            optimizer=tf.keras.optimizers.Adam(lr),
            loss=tf.keras.losses.Huber(delta=1.0),
            metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
        )
    else:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(lr),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )


def main():
    parser = argparse.ArgumentParser(description="Train DenseNet121 red reflex eye-power model.")
    parser.add_argument("--mode", choices=["regression", "classification"], required=True)
    parser.add_argument("--data-dir", type=Path, help="Folder with class subfolders (classification).")
    parser.add_argument("--val-dir", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, help="Folder containing images (CSV mode).")
    parser.add_argument("--labels-csv", type=Path, help="CSV with image filenames and targets.")
    parser.add_argument("--image-col", default="filename")
    parser.add_argument("--target-col", default="diopter")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs-head", type=int, default=20)
    parser.add_argument("--epochs-fine", type=int, default=15)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.labels_csv and args.images_dir:
        train_ds, val_ds, class_names = make_csv_datasets(
            args.images_dir, args.labels_csv, args.image_col, args.target_col, args.mode,
            args.batch_size, args.val_split, args.seed,
        )
    elif args.data_dir and args.mode == "classification":
        train_ds, val_ds, class_names = make_dir_datasets(
            args.data_dir, args.val_dir, args.batch_size, args.val_split, args.seed
        )
    else:
        raise SystemExit("Provide (--images-dir and --labels-csv) or (--data-dir with --mode classification).")

    model, base = build_model(args.mode, num_classes=max(len(class_names), 1))
    monitor = "val_mae" if args.mode == "regression" else "val_accuracy"
    monitor_mode = "min" if args.mode == "regression" else "max"
    model_path = args.output_dir / "eye_power_densenet.keras"

    callbacks = [
        EarlyStopping(monitor=monitor, mode=monitor_mode, patience=7, restore_best_weights=True),
        ReduceLROnPlateau(monitor=monitor, mode=monitor_mode, factor=0.5, patience=3),
        ModelCheckpoint(str(model_path), monitor=monitor, mode=monitor_mode, save_best_only=True),
    ]

    print(f"\nPhase 1: Training DenseNet121 head ({args.mode})...")
    compile_model(model, args.mode, lr=1e-4)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, callbacks=callbacks)

    print("\nPhase 2: Fine-tuning top DenseNet121 layers (BatchNorm frozen)...")
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    compile_model(model, args.mode, lr=1e-5)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_fine, callbacks=callbacks)

    best_model = tf.keras.models.load_model(str(model_path))
    eval_results = dict(zip(best_model.metrics_names, map(float, best_model.evaluate(val_ds))))

    meta = {
        "architecture": "DenseNet121",
        "mode": args.mode,
        "img_size": IMG_SIZE,
        "preprocessing": "densenet.preprocess_input (embedded inside model graph)",
        "class_names": class_names,
        "validation_metrics": eval_results,
    }
    meta_path = args.output_dir / "eye_power_densenet_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved best model to {model_path}")
    print(f"Saved metadata to {meta_path}")
    print("Validation metrics:", eval_results)


if __name__ == "__main__":
    main()
