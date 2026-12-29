# OptiCare AI — Hybrid Eye Power & Eye Disease Prediction System

Full-stack AI screening system combining **FastAPI** (Python) and **React + Vite + Tailwind CSS**:

- **Phase 1 — Visual Acuity & Eye Power**
  - Voice-assisted 10-question clarity test (**KNN** regressor, 40% weight; demo checkpoint included until real quiz CSV is trained)
  - Optional red reflex eye image upload (**DenseNet121** CNN, 60% weight — see [TRAINING_GUIDE.md](TRAINING_GUIDE.md))
- **Phase 2 — Retinal Disease Analysis**
  - Fundus image screening with **MobileNetV2** across all 46 aligned RFMiD labels (`Disease_Risk` + 45 conditions)
  - Optional symptom checklist + anterior-surface irritation note
- **Authentication**
  - Doctor Sign In / Sign Up with salted PBKDF2-SHA256 hashing and signed session tokens stored in local SQLite (`backend/opticare.db`)

## Quick Start

### 1. Backend (FastAPI)
```powershell
pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
API docs: `http://127.0.0.1:8000/docs`

### 2. Frontend (React + Vite)
```powershell
cd frontend
npm install
npm run dev
```
Open: `http://localhost:5173`

## Training Models

See [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for exact commands to train:
- `training/train_eye_power_cnn.py` (DenseNet121 red reflex model)
- `training/train_eye_power_knn.py` (KNN quiz regressor)
- `training/train_disease_fixed.py` (upgraded MobileNetV2 + optional Random Forest head)

> **Note:** Trained `.keras` weights (e.g., `best_eye_disease_model.keras`) and the RFMiD `data/` dataset are excluded from Git via `.gitignore`. Place `best_eye_disease_model.keras` in the project root (or `models/eye_disease_mobilenetv2_v2.keras`) before running retinal disease inference.
>
> **Disclaimer:** For educational and screening purposes only. Not a substitute for professional medical diagnosis.
