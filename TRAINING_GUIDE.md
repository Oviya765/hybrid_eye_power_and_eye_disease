# OptiCare AI — Setup & Training Guide

## Architecture

- **Frontend (`frontend/`)**: React + Vite + TypeScript + Tailwind CSS on `http://localhost:5173` (no Streamlit chrome).
- **Backend (`backend/`)**: FastAPI + Uvicorn on `http://127.0.0.1:8000` (JSON + base64 images; no `python-multipart` required).
- **Training (`training/`)**:
  - `train_eye_power_cnn.py`: **DenseNet121** on red reflex images (60% eye-power branch).
  - `train_eye_power_knn.py`: **StandardScaler + KNeighborsRegressor** on visual acuity quiz CSV (40% eye-power branch).
  - `train_disease_fixed.py`: Upgraded **MobileNetV2** on RFMiD fundus images with `mobilenet_v2.preprocess_input`, corrected alpha-balanced focal loss, frozen BatchNorm during fine-tuning, `Test_Set` evaluation, and optional `--train-rf` Random Forest head.

## Running the App

1. **Start FastAPI backend**:
   ```powershell
   python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start React frontend**:
   ```powershell
   npm --prefix frontend run dev
   ```
3. Open **http://localhost:5173** in your browser.

## Training Your Eye Power Models

### 1. Red Reflex → DenseNet121 (`models/eye_power_densenet.keras`)

**Regression mode (recommended for diopter output like `-0.54 D`)**:
```powershell
python training/train_eye_power_cnn.py `
  --mode regression `
  --images-dir data/red_reflex/images `
  --labels-csv data/red_reflex/labels.csv `
  --image-col filename `
  --target-col diopter
```

**Classification mode (`Normal`, `Myopia`, `Hyperopia`, `Astigmatism`)**:
```powershell
python training/train_eye_power_cnn.py `
  --mode classification `
  --data-dir data/red_reflex/train `
  --val-dir data/red_reflex/val
```

### 2. Visual Acuity Quiz → KNN (`models/eye_power_knn.joblib`)

Prepare a CSV with columns:
`accuracy_large,accuracy_medium,accuracy_small,total_accuracy,avg_response_sec,target_diopter`

Then run:
```powershell
python training/train_eye_power_knn.py --csv data/quiz/visual_acuity_quiz.csv
```

> Note: A synthetic demo model (`models/eye_power_knn.joblib`) is currently pre-generated so the full quiz-to-report pipeline can be tested immediately. Replace it with real collected data before final evaluation/deployment.

### 3. Retinal Disease → Upgraded MobileNetV2 (+ optional Random Forest)

```powershell
python training/train_disease_fixed.py --train-rf
```

When `models/eye_disease_mobilenetv2_v2.keras` exists, the backend automatically switches from the legacy root checkpoint (`best_eye_disease_model.keras`) to the upgraded model.
