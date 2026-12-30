# -*- coding: utf-8 -*-
"""Central Configuration for NEXTRONIC Live Translator v3 (Raspberry Pi + Cloud 24/7)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ENV_FILE = BASE_DIR / ".env"
SETTINGS_FILE = BASE_DIR / "translator_settings.json"
DB_PATH = BASE_DIR / "translator_archive.db"
MODEL_PATH = MODELS_DIR / "lang_id_model.joblib"
FAST_FOREST_PATH = MODELS_DIR / "fast_lang_forest.py"
METRICS_JSON_PATH = REPORTS_DIR / "metrics_summary.json"
SNAPSHOT_PATH = BASE_DIR / "snapshot.json"
TUNNEL_PATH = BASE_DIR / "tunnel.json"

BRAND_NAME = "NEXTRONIC LIVE TRANSLATOR"
BRAND_BADGE = "NX"
BRAND_SUBTITLE = "Bidirectional Gemini Live Interpreter • Edge Language AI • Raspberry Pi Hardware"

INPUT_RATE = 16_000   # Gemini Live PCM16 mono input
OUTPUT_RATE = 24_000  # Gemini Live PCM16 mono output
FRAME_MS = 40
PLAY_BUFFER_MS = 80
MAX_MIC_QUEUE = 48
MAX_RAW_MIC_QUEUE = 16
MAX_PLAY_QUEUE = 240

WEB_PORT = int(os.getenv("WEB_PORT", "8080"))
WS_PORT = int(os.getenv("WS_PORT", "8765"))

DEFAULT_GH_REPO = "mamdouh2000-2000/nextronic-live-translator"
GEMINI_CHAT_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.5-pro",
]

LANG_CLASSES = [
    "Arabic_MSA",
    "Arabic_Egyptian",
    "English",
    "French",
    "German",
    "Spanish",
    "Turkish",
    "Code_Switched_AR_EN",
]

LANG_CLASS_LABELS_AR = {
    "Arabic_MSA": "العربية الفصحى (MSA)",
    "Arabic_Egyptian": "العربية المصرية (Egyptian)",
    "English": "الإنجليزية (English)",
    "French": "الفرنسية (Français)",
    "German": "الألمانية (Deutsch)",
    "Spanish": "الإسبانية (Español)",
    "Turkish": "التركية (Türkçe)",
    "Code_Switched_AR_EN": "مزيج عربي-إنجليزي (Mixed)",
}


def load_env_file() -> dict[str, str]:
    out: dict[str, str] = {}
    if not ENV_FILE.is_file():
        return out
    try:
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return out
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
            if v and k not in os.environ:
                os.environ[k] = v
    return out


def save_env_key(key: str, value: str) -> None:
    os.environ[key] = value
    lines: list[str] = []
    if ENV_FILE.is_file():
        try:
            lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            lines = []
    updated: list[str] = []
    found = False
    for raw in lines:
        stripped = raw.strip()
        clean = stripped[7:].strip() if stripped.startswith("export ") else stripped
        if clean.startswith("#") and f"{key}=" in clean and not found:
            updated.append(f"{key}={value}")
            found = True
            continue
        if "=" in clean and not clean.startswith("#"):
            k = clean.split("=", 1)[0].strip()
            if k == key:
                updated.append(f"{key}={value}")
                found = True
                continue
        updated.append(raw)
    if not found:
        updated.append(f"{key}={value}")
    try:
        ENV_FILE.write_text("\n".join(updated) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"[CONFIG] Could not write .env: {exc}", flush=True)


def save_env_devices(input_id: int | None, output_id: int | None) -> None:
    """Persist INPUT_DEVICE and OUTPUT_DEVICE into .env (empty = Pi system default)."""
    save_env_key("INPUT_DEVICE", "" if input_id is None else str(input_id))
    save_env_key("OUTPUT_DEVICE", "" if output_id is None else str(output_id))


def load_settings() -> dict[str, Any]:
    env_m = load_env_file()
    defaults: dict[str, Any] = {
        "gemini_api_key": os.getenv("GEMINI_API_KEY", env_m.get("GEMINI_API_KEY", "")).strip(),
        "gemini_model": os.getenv("GEMINI_MODEL", env_m.get("GEMINI_MODEL", "gemini-3.8-live")).strip() or "gemini-3.8-live",
        "gemini_api_version": os.getenv("GEMINI_API_VERSION", env_m.get("GEMINI_API_VERSION", "v1alpha")).strip() or "v1alpha",
        "gemini_voice": os.getenv("GEMINI_VOICE", env_m.get("GEMINI_VOICE", "Puck")).strip() or "Puck",
        "github_repo": os.getenv("GITHUB_REPO", env_m.get("GITHUB_REPO", DEFAULT_GH_REPO)).strip() or DEFAULT_GH_REPO,
        "github_token": os.getenv("GITHUB_TOKEN", env_m.get("GITHUB_TOKEN", "")).strip(),
        "telegram_token": os.getenv("TELEGRAM_BOT_TOKEN", env_m.get("TELEGRAM_BOT_TOKEN", "")).strip(),
        "telegram_chat_id": os.getenv("TELEGRAM_CHAT_ID", env_m.get("TELEGRAM_CHAT_ID", "")).strip(),
        "telegram_enabled": True,
        "telegram_auto_summary_on_stop": False,
        "language_a": "Arabic",
        "language_b": "English",
    }
    if SETTINGS_FILE.is_file():
        try:
            saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if v is not None and v != "":
                        defaults[k] = v
                    elif k in ("telegram_enabled", "telegram_auto_summary_on_stop"):
                        defaults[k] = bool(v)
        except Exception:
            pass
    return defaults


def save_settings(patch: dict[str, Any]) -> dict[str, Any]:
    cur = load_settings()
    secret_keys = ("gemini_api_key", "github_token", "telegram_token")
    for k, v in patch.items():
        if v is None:
            continue
        if k in secret_keys and str(v).strip() == "":
            continue
        cur[k] = v
    SETTINGS_FILE.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
    # Sync key fields to .env for consistency
    if patch.get("telegram_token"):
        save_env_key("TELEGRAM_BOT_TOKEN", str(patch["telegram_token"]).strip())
    if patch.get("telegram_chat_id") is not None and str(patch.get("telegram_chat_id")).strip():
        save_env_key("TELEGRAM_CHAT_ID", str(patch["telegram_chat_id"]).strip())
    if patch.get("github_repo"):
        save_env_key("GITHUB_REPO", str(patch["github_repo"]).strip())
    if patch.get("github_token"):
        save_env_key("GITHUB_TOKEN", str(patch["github_token"]).strip())
    if patch.get("gemini_api_key"):
        save_env_key("GEMINI_API_KEY", str(patch["gemini_api_key"]).strip())
    return cur
