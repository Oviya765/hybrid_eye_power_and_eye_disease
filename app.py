import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Eye Disease Detector",
    page_icon="👁️",
    layout="wide"
)

st.title("👁️ AI-Based Eye Disease Detection System")
st.write("Upload a retinal image and select symptoms to get an AI-assisted eye health assessment.")

# ================= FOCAL LOSS =================
def focal_loss(gamma=2., alpha=0.25):
    def loss(y_true, y_pred):
        bce = tf.keras.backend.binary_crossentropy(y_true, y_pred)
        pt = tf.exp(-bce)
        return alpha * tf.pow(1 - pt, gamma) * bce
    return loss

# ================= LOAD MODEL =================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "final_eye_disease_model.keras",
        custom_objects={"loss": focal_loss()}
    )

model = load_model()

# ================= LOAD LABELS =================
with open("labels.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

# ================= IMAGE PREPROCESS =================
def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ================= CONFIDENCE TEXT =================
def confidence_text(conf):
    if conf >= 85:
        return "🟢 Very High Confidence"
    elif conf >= 65:
        return "🟡 Moderate Confidence"
    else:
        return "🔴 Low Confidence"

# ================= SYMPTOMS UI =================
st.subheader("🧾 Select Symptoms (Optional)")

symptoms = {
    "Blurred Vision": st.checkbox("Blurred Vision"),
    "Eye Redness": st.checkbox("Eye Redness"),
    "Eye Pain": st.checkbox("Eye Pain"),
    "Night Vision Difficulty": st.checkbox("Difficulty Seeing at Night"),
    "Floaters": st.checkbox("Black spots / Floaters"),
    "Dry Eyes": st.checkbox("Dry Eyes")
}

# ================= SYMPTOM SCORING =================
def calculate_symptom_score(symptoms_dict, disease):
    disease_symptoms = {
        "Diabetic Retinopathy": ["Blurred Vision", "Floaters"],
        "Glaucoma": ["Eye Pain", "Night Vision Difficulty"],
        "Cataract": ["Blurred Vision", "Night Vision Difficulty"],
        "Macular Degeneration": ["Blurred Vision", "Floaters"]
    }

    if disease not in disease_symptoms:
        return 0.0

    selected = disease_symptoms[disease]
    matched = sum(symptoms_dict[s] for s in selected)

    return matched / len(selected)

# ================= IMAGE UPLOAD =================
uploaded_file = st.file_uploader(
    "📤 Upload Eye Fundus Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_column_width=True)

    with col2:
        st.subheader("🔍 Prediction Result")

        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)[0]

        # Skip Normal class (index 0)
        disease_probs = predictions[1:] * 100
        disease_names = class_names[1:]

        max_index = np.argmax(disease_probs)
        predicted_disease = disease_names[max_index]
        image_confidence = disease_probs[max_index] / 100

        # ================= 80/20 FUSION =================
        symptom_confidence = calculate_symptom_score(symptoms, predicted_disease)
        final_confidence = (0.8 * image_confidence) + (0.2 * symptom_confidence)
        final_conf_percent = final_confidence * 100

        st.markdown("### 🧠 AI Diagnosis")

        st.error(f"🔴 Detected Disease: {predicted_disease}")
        st.write(f"**Image Confidence:** {image_confidence * 100:.2f}%")
        st.write(f"**Symptom Match:** {symptom_confidence * 100:.2f}%")

        st.markdown("### ✅ Final Confidence (80% Image + 20% Symptoms)")
        st.write(f"**Final Confidence:** {final_conf_percent:.2f}%")
        st.progress(int(final_conf_percent))
        st.caption(confidence_text(final_conf_percent))

        # ================= DOCTOR RECOMMENDATION =================
        st.markdown("### 🩺 AI Doctor Recommendation")

        if final_conf_percent >= 85:
            st.error("⚠️ Immediate consultation with an ophthalmologist is recommended.")
        elif final_conf_percent >= 65:
            st.warning("🟡 Please visit an eye specialist within 1–2 weeks.")
        else:
            st.success("🟢 Routine eye check-up is recommended.")

# ================= DISCLAIMER =================
st.markdown("---")
st.caption("⚠️ This AI system is for educational and screening purposes only. It does not replace professional medical advice.")
