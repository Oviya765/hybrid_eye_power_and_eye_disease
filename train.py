import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =========================
# CONFIG
# =========================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 25
EPOCHS_FINE = 20

TRAIN_IMG_PATH = "E:/eye_disease_project/data/train/Training_Set/Training_Set/Training/"
TRAIN_CSV = "E:/eye_disease_project/data/train/Training_Set/Training_Set/RFMiD_Training_Labels.csv"

VAL_IMG_PATH = "E:/eye_disease_project/data/train/Evaluation_Set/Evaluation_Set/Validation/"
VAL_CSV = "E:/eye_disease_project/data/train/Evaluation_Set/Evaluation_Set/RFMiD_Validation_Labels.csv"

# =========================
# FOCAL LOSS
# =========================
def focal_loss(gamma=2., alpha=0.25):
    def loss(y_true, y_pred):
        bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
        pt = tf.exp(-bce)
        return alpha * tf.pow(1 - pt, gamma) * bce
    return loss

# =========================
# LOAD DATA
# =========================
def load_images(df, img_dir):
    images, labels = [], []

    for _, row in df.iterrows():
        img_path = os.path.join(img_dir, f"{row['ID']}.png")

        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        images.append(img)
        labels.append(row[1:].values)

    return np.array(images), np.array(labels)

# Load CSVs
df_train = pd.read_csv(TRAIN_CSV)
df_val = pd.read_csv(VAL_CSV)

NUM_CLASSES = df_train.shape[1] - 1

X_train, y_train = load_images(df_train, TRAIN_IMG_PATH)
X_val, y_val = load_images(df_val, VAL_IMG_PATH)

print("Train:", X_train.shape, y_train.shape)
print("Val:", X_val.shape, y_val.shape)

# =========================
# DATA AUGMENTATION (TRAIN ONLY)
# =========================
train_datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

# =========================
# MODEL
# =========================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze backbone
for layer in base_model.layers:
    layer.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.4)(x)
output = Dense(NUM_CLASSES, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(1e-4),
    loss=focal_loss(),
    metrics=[tf.keras.metrics.AUC(name="auc")]
)

model.summary()

# =========================
# CALLBACKS
# =========================
callbacks = [
    EarlyStopping(
        monitor="val_auc",
        patience=8,
        mode="max",
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "best_eye_disease_model.keras",
        monitor="val_auc",
        mode="max",
        save_best_only=True
    )
]

# =========================
# PHASE 1: TRAIN CLASSIFIER
# =========================
print("\n🔹 Phase 1: Training classifier head...\n")

model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_val, y_val),
    epochs=EPOCHS_HEAD,
    callbacks=callbacks
)

# =========================
# PHASE 2: FINE TUNING
# =========================
print("\n🔹 Phase 2: Fine-tuning MobileNetV2...\n")

for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(
    optimizer=Adam(1e-5),
    loss=focal_loss(),
    metrics=[tf.keras.metrics.AUC(name="auc")]
)

model.fit(
    train_datagen.flow(X_train, y_train, batch_size=16),
    validation_data=(X_val, y_val),
    epochs=EPOCHS_FINE,
    callbacks=callbacks
)

# =========================
# SAVE FINAL MODEL
# =========================
model.save("final_eye_disease_model.keras")
print("\n✅ Training complete. Final model saved.")
