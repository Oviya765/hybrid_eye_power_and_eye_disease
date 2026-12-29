"""Doctor authentication, SQLite storage, password generation, and Gmail SMTP approval flow.

Uses only Python standard library modules (sqlite3, hashlib, hmac, secrets, smtplib, email).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import os
import secrets
import smtplib
import sqlite3
import string
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(__file__).resolve().parent / "opticare.db"
OUTBOX_DIR = Path(__file__).resolve().parent / "mail_outbox"
ENV_PATH = ROOT / ".env"

SPECIAL_CHARS = "!@#$%^&*()-_=+"


def _load_dotenv_if_present() -> None:
    """Minimal .env loader (does not override already-set environment variables)."""
    if not ENV_PATH.exists():
        return
    for raw_line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv_if_present()


def get_config() -> dict[str, str]:
    _load_dotenv_if_present()
    smtp_email = os.environ.get("SMTP_EMAIL", "opticare765@gmail.com").strip()
    admin_email = os.environ.get("ADMIN_EMAIL", smtp_email).strip()
    smtp_app_password = os.environ.get("SMTP_APP_PASSWORD", "").strip()
    api_base_url = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    frontend_url = os.environ.get("FRONTEND_URL", "http://127.0.0.1:5173").rstrip("/")
    return {
        "smtp_email": smtp_email,
        "admin_email": admin_email,
        "smtp_app_password": smtp_app_password,
        "api_base_url": api_base_url,
        "frontend_url": frontend_url,
    }


@contextmanager
def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS doctors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                dob TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                password_hash TEXT,
                approval_token TEXT,
                created_at TEXT NOT NULL,
                decided_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_secrets (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _get_auth_secret() -> bytes:
    env_secret = os.environ.get("AUTH_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    init_db()
    with _get_conn() as conn:
        row = conn.execute("SELECT value FROM app_secrets WHERE key = 'hmac_secret'").fetchone()
        if row:
            return str(row["value"]).encode("utf-8")
        generated = secrets.token_hex(32)
        conn.execute(
            "INSERT INTO app_secrets (key, value) VALUES ('hmac_secret', ?)", (generated,)
        )
        conn.commit()
        return generated.encode("utf-8")


def generate_secure_password(length: int = 8) -> str:
    """Generate a random password guaranteed to contain upper, lower, digit, and special char."""
    if length < 8:
        length = 8
    rng = secrets.SystemRandom()
    chars = [
        secrets.choice(string.ascii_uppercase),
        secrets.choice(string.ascii_lowercase),
        secrets.choice(string.digits),
        secrets.choice(SPECIAL_CHARS),
    ]
    pool = string.ascii_uppercase + string.ascii_lowercase + string.digits + SPECIAL_CHARS
    chars.extend(secrets.choice(pool) for _ in range(length - 4))
    rng.shuffle(chars)
    return "".join(chars)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored: str | None) -> bool:
    if not stored or "$" not in stored:
        return False
    salt_b64, hash_b64 = stored.split("$", 1)
    try:
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(hash_b64)
    except Exception:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return hmac.compare_digest(actual, expected)


def create_session_token(doctor_id: int, name: str, email: str, ttl_seconds: int = 86_400 * 7) -> str:
    payload = {
        "sub": doctor_id,
        "name": name,
        "email": email,
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).rstrip(b"=")
    sig = hmac.new(_get_auth_secret(), raw, hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).rstrip(b"=")
    return f"{raw.decode()}.{sig_b64.decode()}"


def verify_session_token(token: str) -> dict[str, Any] | None:
    if "." not in token:
        return None
    raw_part, sig_part = token.split(".", 1)
    expected_sig = base64.urlsafe_b64encode(
        hmac.new(_get_auth_secret(), raw_part.encode("utf-8"), hashlib.sha256).digest()
    ).rstrip(b"=").decode()
    if not hmac.compare_digest(sig_part, expected_sig):
        return None
    padded = raw_part + "=" * (-len(raw_part) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    except Exception:
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    return payload


def _send_html_email(to_email: str, subject: str, html_body: str, text_body: str) -> dict[str, Any]:
    """Send HTML email via Gmail SMTP SSL; falls back to saving HTML preview in backend/mail_outbox/."""
    cfg = get_config()
    if not cfg["smtp_app_password"]:
        OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        safe_to = "".join(c if c.isalnum() else "_" for c in to_email)
        preview_path = OUTBOX_DIR / f"{stamp}_{safe_to}.html"
        preview_path.write_text(html_body, encoding="utf-8")
        return {
            "sent": False,
            "mode": "local_preview",
            "preview_file": str(preview_path),
            "message": (
                "SMTP_APP_PASSWORD is not configured in .env yet. "
                "Email HTML preview was saved locally in backend/mail_outbox/."
            ),
        }

    msg = EmailMessage()
    msg["From"] = f"OptiCare AI <{cfg['smtp_email']}>"
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as smtp:
            smtp.login(cfg["smtp_email"], cfg["smtp_app_password"])
            smtp.send_message(msg)
        return {"sent": True, "mode": "gmail_smtp", "message": f"Email sent to {to_email}."}
    except Exception as exc:
        OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        safe_to = "".join(c if c.isalnum() else "_" for c in to_email)
        preview_path = OUTBOX_DIR / f"{stamp}_{safe_to}_failed.html"
        preview_path.write_text(html_body, encoding="utf-8")
        return {
            "sent": False,
            "mode": "smtp_error",
            "preview_file": str(preview_path),
            "message": f"SMTP delivery failed: {exc}",
        }


def _approval_request_email_html(name: str, email: str, dob: str, approve_url: str, decline_url: str) -> str:
    n = html.escape(name)
    e = html.escape(email)
    d = html.escape(dob)
    a_url = html.escape(approve_url, quote=True)
    d_url = html.escape(decline_url, quote=True)
    return f"""<!doctype html>
<html>
  <body style="margin:0;padding:24px;background:#111315;font-family:Segoe UI,Arial,sans-serif;color:#f1f5f9;">
    <div style="max-width:560px;margin:0 auto;background:#181a1f;border:1px solid #2b303a;border-radius:12px;padding:28px;">
      <h2 style="margin:0 0 10px 0;font-size:24px;color:#ffffff;">New Doctor Registration Request</h2>
      <p style="margin:0 0 20px 0;font-size:15px;color:#cbd5e1;">
        A new clinic professional has requested access to OptiCare AI.
      </p>
      <div style="background:#20232a;border-radius:10px;padding:18px;margin-bottom:22px;font-size:15px;line-height:1.9;">
        <div><strong style="color:#ffffff;">Name:</strong> <span style="color:#e2e8f0;">{n}</span></div>
        <div><strong style="color:#ffffff;">Email:</strong> <span style="color:#60a5fa;">{e}</span></div>
        <div><strong style="color:#ffffff;">DOB:</strong> <span style="color:#e2e8f0;">{d}</span></div>
      </div>
      <div style="margin-top:12px;">
        <a href="{a_url}" style="display:inline-block;margin:0 10px 10px 0;padding:12px 22px;background:#10b981;color:#ffffff;text-decoration:none;font-weight:600;border-radius:8px;font-size:15px;">
          Approve &amp; Generate Password
        </a>
        <a href="{d_url}" style="display:inline-block;margin:0 0 10px 0;padding:12px 22px;background:#ef4444;color:#ffffff;text-decoration:none;font-weight:600;border-radius:8px;font-size:15px;">
          Decline Request
        </a>
      </div>
    </div>
  </body>
</html>"""


def _approved_email_html(name: str, email: str, password: str, login_url: str) -> str:
    n = html.escape(name)
    e = html.escape(email)
    p = html.escape(password)
    l_url = html.escape(login_url, quote=True)
    return f"""<!doctype html>
<html>
  <body style="margin:0;padding:24px;background:#f4f7fb;font-family:Segoe UI,Arial,sans-serif;color:#0f172a;">
    <div style="max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #dbe4ef;border-radius:12px;padding:28px;">
      <h2 style="margin:0 0 10px 0;color:#0284c7;">Welcome to OptiCare AI, Dr. {n}!</h2>
      <p style="margin:0 0 18px 0;font-size:15px;color:#334155;">
        Your clinical registration has been approved by the administration.
      </p>
      <div style="background:#f1f5f9;border-left:4px solid #0284c7;border-radius:8px;padding:16px;margin-bottom:20px;font-size:15px;line-height:1.8;">
        <div><strong>Login Email:</strong> {e}</div>
        <div><strong>Generated Password:</strong> <code style="font-size:16px;background:#e2e8f0;padding:2px 6px;border-radius:4px;">{p}</code></div>
      </div>
      <p style="margin:0 0 20px 0;font-size:14px;color:#475569;">
        Please log in to your dashboard to begin conducting AI eye assessments.
      </p>
      <a href="{l_url}" style="display:inline-block;padding:11px 22px;background:#0284c7;color:#ffffff;text-decoration:none;font-weight:600;border-radius:8px;">
        Login to OptiCare AI
      </a>
    </div>
  </body>
</html>"""


def _declined_email_html(name: str, email: str) -> str:
    n = html.escape(name)
    e = html.escape(email)
    return f"""<!doctype html>
<html>
  <body style="margin:0;padding:24px;background:#f4f7fb;font-family:Segoe UI,Arial,sans-serif;color:#0f172a;">
    <div style="max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #fecaca;border-radius:12px;padding:28px;">
      <h2 style="margin:0 0 10px 0;color:#dc2626;">OptiCare AI — Registration Declined</h2>
      <p style="margin:0 0 14px 0;font-size:15px;color:#334155;">
        Dear Dr. {n},
      </p>
      <p style="margin:0 0 14px 0;font-size:15px;color:#334155;">
        We regret to inform you that your registration request for <strong>{e}</strong> has been declined by the OptiCare AI administration.
      </p>
      <p style="margin:0;font-size:13px;color:#64748b;">
        If you believe this was a mistake, please contact opticare765@gmail.com.
      </p>
    </div>
  </body>
</html>"""


def register_doctor_direct(name: str, email: str, password: str) -> dict[str, Any]:
    """Create an immediately active doctor account and return a signed session token."""
    init_db()
    clean_name = name.strip()
    clean_email = email.strip().lower()
    if not clean_name or len(clean_name) < 2:
        raise ValueError("Please enter a valid name.")
    if not clean_email or "@" not in clean_email:
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    pw_hash = hash_password(password)
    now = datetime.now(timezone.utc).isoformat()

    with _get_conn() as conn:
        existing = conn.execute(
            "SELECT id, status FROM doctors WHERE email = ?", (clean_email,)
        ).fetchone()
        if existing:
            if existing["status"] == "approved":
                raise ValueError("An account with this email already exists. Please sign in.")
            conn.execute(
                "UPDATE doctors SET name = ?, dob = '', status = 'approved', password_hash = ?, approval_token = NULL, decided_at = ? WHERE id = ?",
                (clean_name, pw_hash, now, existing["id"]),
            )
            doctor_id = int(existing["id"])
        else:
            cur = conn.execute(
                "INSERT INTO doctors (name, email, dob, status, password_hash, created_at, decided_at) VALUES (?, ?, '', 'approved', ?, ?, ?)",
                (clean_name, clean_email, pw_hash, now, now),
            )
            doctor_id = int(cur.lastrowid)
        conn.commit()

    token = create_session_token(doctor_id, clean_name, clean_email)
    return {
        "token": token,
        "doctor": {
            "id": doctor_id,
            "name": clean_name,
            "email": clean_email,
        },
    }


def register_doctor(name: str, email: str, dob: str) -> dict[str, Any]:
    init_db()
    clean_name = name.strip()
    clean_email = email.strip().lower()
    clean_dob = dob.strip()
    if not clean_name or not clean_email or "@" not in clean_email or not clean_dob:
        raise ValueError("Please provide a valid name, email address, and date of birth.")

    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc).isoformat()

    with _get_conn() as conn:
        existing = conn.execute(
            "SELECT id, status FROM doctors WHERE email = ?", (clean_email,)
        ).fetchone()
        if existing:
            status = str(existing["status"])
            if status == "approved":
                raise ValueError("This email is already approved. Please sign in instead.")
            if status == "pending":
                conn.execute(
                    "UPDATE doctors SET name = ?, dob = ?, approval_token = ?, created_at = ? WHERE id = ?",
                    (clean_name, clean_dob, token, now, existing["id"]),
                )
            else:
                # Previously declined: allow submitting a fresh request
                conn.execute(
                    "UPDATE doctors SET name = ?, dob = ?, status = 'pending', password_hash = NULL, approval_token = ?, created_at = ?, decided_at = NULL WHERE id = ?",
                    (clean_name, clean_dob, token, now, existing["id"]),
                )
        else:
            conn.execute(
                "INSERT INTO doctors (name, email, dob, status, approval_token, created_at) VALUES (?, ?, ?, 'pending', ?, ?)",
                (clean_name, clean_email, clean_dob, token, now),
            )
        conn.commit()

    cfg = get_config()
    approve_url = f"{cfg['api_base_url']}/api/auth/approve?token={token}"
    decline_url = f"{cfg['api_base_url']}/api/auth/decline?token={token}"
    email_res = _send_html_email(
        to_email=cfg["admin_email"],
        subject="OptiCare AI - Doctor Approval Required",
        html_body=_approval_request_email_html(
            clean_name, clean_email, clean_dob, approve_url, decline_url
        ),
        text_body=(
            f"New Doctor Registration Request\n\n"
            f"Name: {clean_name}\nEmail: {clean_email}\nDOB: {clean_dob}\n\n"
            f"Approve & Generate Password: {approve_url}\n"
            f"Decline Request: {decline_url}\n"
        ),
    )

    return {
        "status": "pending",
        "message": (
            f"Registration request submitted and sent to {cfg['admin_email']} for approval. "
            "Once approved, your login password will be emailed to you."
        ),
        "email_delivery": email_res,
    }


def authenticate_doctor(email: str, password: str) -> dict[str, Any]:
    init_db()
    clean_email = email.strip().lower()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, email, status, password_hash FROM doctors WHERE email = ?",
            (clean_email,),
        ).fetchone()
    if not row:
        raise ValueError("Invalid email or password.")
    if row["status"] == "pending":
        raise PermissionError("Your account is pending approval from OptiCare AI administration.")
    if row["status"] == "declined":
        raise PermissionError("Your registration request was declined by the administration.")
    if not verify_password(password, row["password_hash"]):
        raise ValueError("Invalid email or password.")

    token = create_session_token(int(row["id"]), str(row["name"]), str(row["email"]))
    return {
        "token": token,
        "doctor": {
            "id": int(row["id"]),
            "name": str(row["name"]),
            "email": str(row["email"]),
        },
    }


def approve_doctor_by_token(token: str) -> dict[str, Any]:
    init_db()
    if not token:
        return {"ok": False, "title": "Invalid Link", "message": "Missing approval token."}

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, email, status FROM doctors WHERE approval_token = ?", (token,)
        ).fetchone()
        if not row:
            return {
                "ok": False,
                "title": "Link Expired or Already Used",
                "message": "This approval request has already been processed or is invalid.",
            }
        if row["status"] != "pending":
            return {
                "ok": False,
                "title": "Already Processed",
                "message": f"Dr. {row['name']} is already marked as '{row['status']}'.",
            }

        generated_pw = generate_secure_password(8)
        pw_hash = hash_password(generated_pw)
        decided_at = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE doctors SET status = 'approved', password_hash = ?, approval_token = NULL, decided_at = ? WHERE id = ?",
            (pw_hash, decided_at, row["id"]),
        )
        conn.commit()

    cfg = get_config()
    email_res = _send_html_email(
        to_email=str(row["email"]),
        subject="Welcome to OptiCare AI — Account Approved",
        html_body=_approved_email_html(
            str(row["name"]), str(row["email"]), generated_pw, cfg["frontend_url"]
        ),
        text_body=(
            f"Welcome to OptiCare AI, Dr. {row['name']}!\n\n"
            f"Your registration has been approved.\n"
            f"Login Email: {row['email']}\n"
            f"Generated Password: {generated_pw}\n\n"
            f"Login URL: {cfg['frontend_url']}\n"
        ),
    )

    return {
        "ok": True,
        "title": "Doctor Approved",
        "message": (
            f"Dr. {row['name']} ({row['email']}) has been approved and an 8-character password was generated."
        ),
        "email_delivery": email_res,
        "doctor_email": str(row["email"]),
        "doctor_name": str(row["name"]),
    }


def decline_doctor_by_token(token: str) -> dict[str, Any]:
    init_db()
    if not token:
        return {"ok": False, "title": "Invalid Link", "message": "Missing approval token."}

    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, email, status FROM doctors WHERE approval_token = ?", (token,)
        ).fetchone()
        if not row:
            return {
                "ok": False,
                "title": "Link Expired or Already Used",
                "message": "This approval request has already been processed or is invalid.",
            }
        if row["status"] != "pending":
            return {
                "ok": False,
                "title": "Already Processed",
                "message": f"Dr. {row['name']} is already marked as '{row['status']}'.",
            }

        decided_at = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE doctors SET status = 'declined', approval_token = NULL, decided_at = ? WHERE id = ?",
            (decided_at, row["id"]),
        )
        conn.commit()

    email_res = _send_html_email(
        to_email=str(row["email"]),
        subject="OptiCare AI — Registration Request Declined",
        html_body=_declined_email_html(str(row["name"]), str(row["email"])),
        text_body=(
            f"Dear Dr. {row['name']},\n\n"
            f"Your registration request for OptiCare AI ({row['email']}) has been declined by the administration.\n"
        ),
    )

    return {
        "ok": True,
        "title": "Request Declined",
        "message": f"Dr. {row['name']} ({row['email']}) has been declined.",
        "email_delivery": email_res,
        "doctor_email": str(row["email"]),
        "doctor_name": str(row["name"]),
    }
