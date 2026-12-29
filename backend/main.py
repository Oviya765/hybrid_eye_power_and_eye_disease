"""FastAPI backend for OptiCare AI (Eye Power + Retinal Disease Screening).

Includes doctor approval authentication via opticare765@gmail.com (SMTP SSL)
and JSON/base64 inference endpoints (no python-multipart dependency required).
"""

from __future__ import annotations

import base64
import binascii
import html
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from backend.auth_service import (
    approve_doctor_by_token,
    authenticate_doctor,
    decline_doctor_by_token,
    get_config,
    init_db,
    register_doctor_direct,
    verify_session_token,
)
from backend.model_service import OptiCareModels, generate_quiz_questions

models = OptiCareModels()


def _decode_base64_image(data: str, field_name: str) -> bytes:
    """Decode a raw base64 string or data URL (data:image/...;base64,...) into bytes."""
    payload = data.split(",", 1)[1] if "," in data else data
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image in '{field_name}'.") from exc
    if not raw:
        raise HTTPException(status_code=400, detail=f"Image in '{field_name}' is empty.")
    return raw


def _require_doctor(authorization: str | None = Header(default=None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Doctor authentication required.")
    token = authorization.split(" ", 1)[1].strip()
    payload = verify_session_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Session expired or invalid. Please sign in again.")
    return payload


def _action_result_html(ok: bool, title: str, message: str, email_note: str | None) -> str:
    accent = "#10b981" if ok else "#ef4444"
    t = html.escape(title)
    m = html.escape(message)
    extra = (
        f'<p style="margin:14px 0 0 0;font-size:13px;color:#94a3b8;">{html.escape(email_note)}</p>'
        if email_note
        else ""
    )
    return f"""<!doctype html>
<html>
  <head><meta charset="utf-8"><title>OptiCare AI — {t}</title></head>
  <body style="margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0b1220;font-family:Segoe UI,Arial,sans-serif;color:#f1f5f9;padding:24px;">
    <div style="max-width:480px;width:100%;background:#111b2e;border:1px solid #23324f;border-radius:16px;padding:32px;text-align:center;">
      <div style="width:52px;height:52px;margin:0 auto 16px;border-radius:999px;background:{accent}22;color:{accent};display:flex;align-items:center;justify-content:center;font-size:26px;font-weight:700;">
        {'✓' if ok else '!'}
      </div>
      <h1 style="margin:0 0 10px 0;font-size:22px;color:#ffffff;">{t}</h1>
      <p style="margin:0;font-size:15px;color:#cbd5e1;line-height:1.6;">{m}</p>
      {extra}
    </div>
  </body>
</html>"""


class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: str = Field(min_length=5, max_length=180)
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=180)
    password: str = Field(min_length=1, max_length=128)


class DiseasePredictRequest(BaseModel):
    image_base64: str
    symptoms: list[str] = Field(default_factory=list)
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class EyePowerPredictRequest(BaseModel):
    accuracy_large: float = Field(ge=0.0, le=1.0)
    accuracy_medium: float = Field(ge=0.0, le=1.0)
    accuracy_small: float = Field(ge=0.0, le=1.0)
    total_accuracy: float = Field(ge=0.0, le=1.0)
    avg_response_sec: float = Field(default=2.5, ge=0.1, le=60.0)
    red_reflex_base64: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    models.load_all()
    yield


app = FastAPI(
    title="OptiCare AI API",
    version="1.1.0",
    description="Hybrid Eye Power (DenseNet121 + KNN) and Retinal Disease (MobileNetV2) screening API with doctor approval workflow.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/status")
def status():
    cfg = get_config()
    data = models.status()
    data["auth"] = {
        "admin_email": cfg["admin_email"],
        "smtp_configured": bool(cfg["smtp_app_password"]),
    }
    return data


@app.post("/api/auth/register")
def auth_register(req: RegisterRequest):
    try:
        return register_doctor_direct(name=req.name, email=req.email, password=req.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/login")
def auth_login(req: LoginRequest):
    try:
        return authenticate_doctor(email=req.email, password=req.password)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/api/auth/me")
def auth_me(doctor: dict = Depends(_require_doctor)):
    return {"doctor": {"id": doctor["sub"], "name": doctor["name"], "email": doctor["email"]}}


@app.get("/api/auth/approve", response_class=HTMLResponse)
def auth_approve(token: str = Query(...)):
    res = approve_doctor_by_token(token)
    email_note = res.get("email_delivery", {}).get("message") if res.get("ok") else None
    return HTMLResponse(
        content=_action_result_html(
            ok=bool(res["ok"]),
            title=res["title"],
            message=res["message"],
            email_note=email_note,
        ),
        status_code=200 if res["ok"] else 400,
    )


@app.get("/api/auth/decline", response_class=HTMLResponse)
def auth_decline(token: str = Query(...)):
    res = decline_doctor_by_token(token)
    email_note = res.get("email_delivery", {}).get("message") if res.get("ok") else None
    return HTMLResponse(
        content=_action_result_html(
            ok=bool(res["ok"]),
            title=res["title"],
            message=res["message"],
            email_note=email_note,
        ),
        status_code=200 if res["ok"] else 400,
    )


@app.get("/api/quiz-questions")
def quiz_questions(
    count: Annotated[int, Query(ge=5, le=20)] = 10,
    _: dict = Depends(_require_doctor),
):
    return {"questions": generate_quiz_questions(count=count)}


@app.post("/api/predict/disease")
def predict_disease(req: DiseasePredictRequest, _: dict = Depends(_require_doctor)):
    image_bytes = _decode_base64_image(req.image_base64, "image_base64")
    try:
        return models.predict_disease(
            image_bytes=image_bytes,
            symptoms=req.symptoms,
            threshold=req.threshold,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc


@app.post("/api/predict/eye-power")
def predict_eye_power(req: EyePowerPredictRequest, _: dict = Depends(_require_doctor)):
    reflex_bytes: bytes | None = None
    if req.red_reflex_base64:
        reflex_bytes = _decode_base64_image(req.red_reflex_base64, "red_reflex_base64")

    try:
        return models.predict_eye_power(
            accuracy_large=req.accuracy_large,
            accuracy_medium=req.accuracy_medium,
            accuracy_small=req.accuracy_small,
            total_accuracy=req.total_accuracy,
            avg_response_sec=req.avg_response_sec,
            red_reflex_bytes=reflex_bytes,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Eye power prediction failed: {exc}") from exc
