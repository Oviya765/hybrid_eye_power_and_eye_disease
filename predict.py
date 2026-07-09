import numpy as np
import cv2
from tensorflow.keras.models import load_model

model = load_model("eye_disease_model.h5")

disease_names = [
    "Diabetic Retinopathy",
    "Glaucoma",
    "Cataract",
    "Macular Degeneration",
    ...
]

def predict_disease(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)[0]

    max_index = np.argmax(preds)
    disease = disease_names[max_index]
    confidence = preds[max_index] * 100

    return disease, confidence
