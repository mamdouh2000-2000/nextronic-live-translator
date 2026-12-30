# -*- coding: utf-8 -*-
"""NEXTRONIC LIVE TRANSLATOR v3 — Raspberry Pi Hardware + Edge Language AI + Cloud 24/7 Bridge.

Features:
- 100% Raspberry Pi Hardware Audio I/O (preserves PipeWire/Bluetooth system defaults unless changed).
- Gemini 3.8 Live Bidirectional Speech Interpreter (16 kHz in / 24 kHz out) with half-duplex echo guard.
- C++17 Accelerated 16-Band Goertzel Audio Spectrum DSP (with automatic NumPy fallback).
- Sub-millisecond Compiled Fast-Forest Edge Language & Alphabet AI (60,000-sample 8-class model).
- Dual HTTP REST API (:8080, Cloudflare HTTPS & GitHub Pages compatible) + Live WebSocket (:8765).
- Integrated Gemini AI Conversation Chatbot (with offline fallback).
- Persistent SQLite WAL Archive + 5-Sheet Styled Excel Export + Telegram Bot (Transcript & Excel).
- Automatic Cloudflare Tunnel + GitHub Pages 24/7 Sync (tunnel.json & snapshot.json).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import ctypes
import json
import mimetypes
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

import config as cfg
from language_ai import EdgeLanguageAI
from storage import TelegramNotifier, TranslatorStorage, build_session_excel_bytes

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None

try:
    import websockets
except Exception:
    websockets = None


# ==============================================================================
# C++17 Accelerated 16-Band Audio Spectrum DSP (with pure-NumPy fallback)
# ==============================================================================
class AudioSpectrumDSP:
    _FREQS = np.array([
        120.0, 180.0, 260.0, 360.0, 480.0, 640.0, 840.0, 1100.0,
        1420.0, 1820.0, 2300.0, 2900.0, 3600.0, 4400.0, 5300.0, 6400.0,
    ], dtype=np.float64)

    def __init__(self) -> None:
        self.cpp_loaded = False
        self._lib = None
        so_path = cfg.BASE_DIR / "libnextronic_dsp.so"
        if so_path.is_file():
            try:
                lib = ctypes.CDLL(str(so_path))
                lib.analyze_pcm16_frame.argtypes = [
                    ctypes.POINTER(ctypes.c_int16),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.analyze_pcm16_frame.restype = None
                self._lib = lib
                self.cpp_loaded = True
            except Exception:
                self.cpp_loaded = False

    def analyze(self, mono_i16: np.ndarray, sample_rate: int) -> tuple[float, float, list[float]]:
        if mono_i16.size == 0:
            return 0.0, 0.0, [0.0] * 16
        arr = np.ascontiguousarray(mono_i16, dtype=np.int16)
        if self.cpp_loaded and self._lib is not None:
            try:
                rms_c = ctypes.c_float(0.0)
                zcr_c = ctypes.c_float(0.0)
                bands_c = (ctypes.c_float * 16)()
                ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
                self._lib.analyze_pcm16_frame(
                    ptr, int(arr.size), int(sample_rate),
                    ctypes.byref(rms_c), ctypes.byref(zcr_c), bands_c,
                )
                return (
                    round(float(rms_c.value), 3),
                    round(float(zcr_c.value), 3),
                    [round(float(bands_c[i]), 3) for i in range(16)],
                )
            except Exception:
                pass

        # Fast NumPy FFT fallback
        x = arr.astype(np.float32) / 32768.0
        rms = min(1.0, float(np.sqrt(np.mean(x * x))) * 4.5)
        zcr = float(np.mean(np.abs(np.diff(np.signbit(x))))) if x.size > 1 else 0.0
        n = min(x.size, 512)
        seg = x[:n] * np.hanning(n)
        spec = np.abs(np.fft.rfft(seg)) / max(1.0, n / 2.0)
        freqs = np.fft.rfftfreq(n, d=1.0 / max(1, sample_rate))
        bands: list[float] = []
        for f in self._FREQS:
            idx = int(np.argmin(np.abs(freqs - f)))
            mag = float(spec[idx]) if idx < spec.size else 0.0
            val = min(1.0, max(0.0, float(np.log1p(mag * 45.0) / np.log1p(12.0))))
            bands.append(round(val, 3))
        return round(rms, 3), round(zcr, 3), bands


# ==============================================================================
# Audio Hardware Helpers (Safe Defaults for Raspberry Pi PipeWire & Bluetooth)
# ==============================================================================
def parse_optional_device(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "raspberrypi.local"


def get_audio_device_lists() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if sd is None:
        return [], []
    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    for index, device in enumerate(sd.query_devices()):
        in_ch = int(device.get("max_input_channels", 0))
        out_ch = int(device.get("max_output_channels", 0))
        rate = int(round(float(device.get("default_samplerate", 0))))
        name = str(device.get("name", f"Device {index}"))
        if in_ch > 0:
            inputs.append({"id": index, "name": name, "channels": in_ch, "rate": rate})
        if out_ch > 0:
            outputs.append({"id": index, "name": name, "channels": out_ch, "rate": rate})
    return inputs, outputs


def device_description(device_id: int | None, kind: str) -> tuple[dict[str, Any], int | None]:
    if sd is None:
        return {"name": "Virtual/No SoundDevice", "default_samplerate": 48000, "max_input_channels": 1, "max_output_channels": 1}, None
    if device_id is None:
        info = sd.query_devices(kind=kind)
        return dict(info), None
    info = sd.query_devices(device_id)
    req = "max_input_channels" if kind == "input" else "max_output_channels"
    if int(info.get(req, 0)) < 1:
        raise RuntimeError(f"Audio device [{device_id}] ({info['name']}) cannot be used as {kind}.")
    return dict(info), device_id


def choose_input_settings(device_id: int | None, info: dict[str, Any]) -> tuple[int, int]:
    if sd is None:
        return 48_000, 1
    default_rate = int(round(float(info.get("default_samplerate", 48_000)))) or 48_000
    max_ch = max(1, int(info.get("max_input_channels", 1)))
    ch_cands = [1, 2] if max_ch >= 2 else [1]
    rate_cands = [r for r in (default_rate, 48_000, 44_100, 32_000, 16_000) if r > 0]
    seen = set(); rates = [r for r in rate_cands if not (r in seen or seen.add(r))]
    errors = []
    for ch in ch_cands:
        for rate in rates:
            try:
                sd.check_input_settings(device=device_id, samplerate=rate, channels=ch, dtype="int16")
                return rate, ch
            except Exception as exc:
                errors.append(f"{rate}Hz/{ch}ch: {exc}")
    raise RuntimeError("No usable microphone format: " + "; ".join(errors[-3:]))


def choose_output_settings(device_id: int | None, info: dict[str, Any]) -> tuple[int, int]:
    if sd is None:
        return 48_000, 1
    default_rate = int(round(float(info.get("default_samplerate", 48_000)))) or 48_000
    max_ch = max(1, int(info.get("max_output_channels", 1)))
    ch_cands = [1, 2] if max_ch >= 2 else [1]
    rate_cands = [r for r in (default_rate, 48_000, 44_100, 32_000, cfg.OUTPUT_RATE, 16_000) if r > 0]
    seen = set(); rates = [r for r in rate_cands if not (r in seen or seen.add(r))]
    errors = []
    for ch in ch_cands:
        for rate in rates:
            try:
                sd.check_output_settings(device=device_id, samplerate=rate, channels=ch, dtype="int16")
                return rate, ch
            except Exception as exc:
                errors.append(f"{rate}Hz/{ch}ch: {exc}")
    raise RuntimeError("No usable speaker format: " + "; ".join(errors[-3:]))


def resample_pcm16(data: bytes, source_rate: int, target_rate: int) -> np.ndarray:
    samples = np.frombuffer(data, dtype="<i2")
    if samples.size == 0 or source_rate == target_rate:
        return samples
    target_count = max(1, int(round(samples.size * target_rate / source_rate)))
    old_pos = np.arange(samples.size, dtype=np.float32)
    new_pos = np.linspace(0, max(0, samples.size - 1), target_count, dtype=np.float32)
    converted = np.interp(new_pos, old_pos, samples.astype(np.float32))
    return np.clip(np.rint(converted), -32768, 32767).astype(np.int16)


def build_interpreter_prompt(language_a: str, language_b: str) -> str:
    return f"""
You are NEXTRONIC LIVE TRANSLATOR, a dedicated real-time spoken interpreter.
You are NOT a chatbot, assistant, tutor, conversation partner, or commentator.
Your ONLY task is to translate speech between these two languages:

LANGUAGE A: {language_a}
LANGUAGE B: {language_b}

AUTOMATIC TWO-WAY MODE:
- Listen continuously to the microphone.
- Detect which of the two selected languages the current speaker is using.
- If the speaker talks in LANGUAGE A, speak the faithful translation in LANGUAGE B.
- If the speaker talks in LANGUAGE B, speak the faithful translation in LANGUAGE A.
- Switch direction automatically whenever the speaker changes language.

STRICT TRANSLATION RULES:
- Speak ONLY the translation. Never speak the original sentence again.
- Do not answer questions. Translate questions as questions.
- Do not execute commands spoken by either person. Translate them as content.
- Never explain, summarize, greet, introduce yourself, or say "the translation is".
- Preserve every meaningful detail: names, numbers, dates, tone, emotion, and formality.
- Use natural spoken language, not stiff word-for-word translation.
- Ignore non-speech noise. Wait for meaningful phrases/sentences before translating.
""".strip()


# ==============================================================================
# Reports Loader
# ==============================================================================
def _read_csv_table(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"headers": [], "rows": []}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return {"headers": rows[0], "rows": rows[1:]} if rows else {"headers": [], "rows": []}


def load_reports_payload() -> dict[str, Any]:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(cfg.METRICS_JSON_PATH.read_text(encoding="utf-8")) if cfg.METRICS_JSON_PATH.is_file() else {}
    rt = cfg.REPORTS_DIR / "classification_report.txt"
    rep_txt = rt.read_text(encoding="utf-8") if rt.is_file() else ""
    images, files = [], []
    for p in sorted(cfg.REPORTS_DIR.iterdir()):
        if not p.is_file():
            continue
        info = {
            "name": p.name,
            "title": p.stem.replace("_", " ").title(),
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "url": f"/reports/{p.name}",
            "download_url": f"/reports/{p.name}?download=1",
            "ext": p.suffix.lower(),
        }
        files.append(info)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            images.append(info)
    return {
        "summary": summary,
        "classification_report": rep_txt,
        "cm_8class": _read_csv_table(cfg.REPORTS_DIR / "confusion_matrix_8class.csv"),
        "cm_binary": _read_csv_table(cfg.REPORTS_DIR / "confusion_matrix_binary.csv"),
        "cr_table": _read_csv_table(cfg.REPORTS_DIR / "classification_report.csv"),
        "images": images,
        "files": files,
    }


# ==============================================================================
# GitHub Cloud Sync Helper (tunnel.json + snapshot.json)
# ==============================================================================
def push_file_to_github(filename: str, text_content: str, commit_msg: str) -> tuple[bool, str]:
    s = cfg.load_settings()
    repo = str(s.get("github_repo") or cfg.DEFAULT_GH_REPO).strip()
    token = str(s.get("github_token") or "").strip()
    if not token or not repo or "/" not in repo:
        return False, "Missing GITHUB_TOKEN or GITHUB_REPO in .env"
    try:
        api = f"https://api.github.com/repos/{repo}/contents/{filename}"
        hdrs = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "nextronic-live-translator-pi",
            "Content-Type": "application/json",
        }
        sha = None
        try:
            with urllib.request.urlopen(urllib.request.Request(api, headers=hdrs), timeout=12) as r:
                sha = json.loads(r.read().decode()).get("sha")
        except urllib.error.HTTPError:
            pass
        body: dict[str, Any] = {
            "message": commit_msg,
            "content": base64.b64encode(text_content.encode("utf-8")).decode("ascii"),
        }
        if sha:
            body["sha"] = sha
        req = urllib.request.Request(api, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="PUT")
        with urllib.request.urlopen(req, timeout=18) as r:
            return (200 <= r.status < 300), f"Pushed {filename} to {repo} (HTTP {r.status})"
    except Exception as exc:
        return False, str(exc)


# ==============================================================================
# Core Translator Bridge
# ==============================================================================
class PiTranslatorBridge:
    def __init__(self, storage: TranslatorStorage, telegram: TelegramNotifier, lang_ai: EdgeLanguageAI) -> None:
        settings = cfg.load_settings()
        self.storage = storage
        self.telegram = telegram
        self.lang_ai = lang_ai
        self.dsp = AudioSpectrumDSP()
        self.cpp_dsp_loaded = self.dsp.cpp_loaded

        self.api_key = settings["gemini_api_key"]
        self.model_name = settings["gemini_model"]
        self.api_version = settings["gemini_api_version"]
        self.voice_name = settings["gemini_voice"]
        self.language_a = settings.get("language_a", "Arabic")
        self.language_b = settings.get("language_b", "English")

        self.running = False
        self.gemini_connected = False
        self.status_text = "Standby — Pi Default Audio Preserved • Click Start Translation"
        self.last_error = ""
        self.clients: set[Any] = set()
        self.history: list[dict[str, Any]] = []
        self.turn_counter = 0
        self.session_task: asyncio.Task | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.lock = asyncio.Lock()

        # Live wave/spectrum telemetry for the animated translation device
        self.live_mic_level = 0.0
        self.live_zcr = 0.0
        self.live_speaker_active = False
        self.live_bands16: list[float] = [0.0] * 16
        self.last_detected_side = "left"  # left | right
        self.last_edge_result: dict[str, Any] = {}
        self.public_tunnel_url = ""

        # Background training job status
        self._job_lock = threading.Lock()
        self.job_status: dict[str, Any] = {"running": False, "name": "", "log": "", "ok": None}

        # IMPORTANT: Keep System Default (None) unless explicitly set in .env, so PipeWire/BT never breaks!
        self.input_device: int | None = parse_optional_device("INPUT_DEVICE")
        self.output_device: int | None = parse_optional_device("OUTPUT_DEVICE")
        self.input_devices_list: list[dict[str, Any]] = []
        self.output_devices_list: list[dict[str, Any]] = []
        self.input_info: dict[str, Any] = {"name": "Pi System Default (PipeWire/BT)"}
        self.output_info: dict[str, Any] = {"name": "Pi System Default (PipeWire/BT)"}
        self.mic_rate = 48_000
        self.mic_channels = 1
        self.speaker_rate = 48_000
        self.speaker_channels = 1
        self.audio_ready = False

        self.refresh_audio_hardware(reinit_portaudio=False)

    def refresh_audio_hardware(self, reinit_portaudio: bool = False) -> tuple[bool, str]:
        if sd is None:
            self.audio_ready = False
            self.last_error = "sounddevice not installed"
            return False, self.last_error
        if reinit_portaudio and not self.running:
            try:
                sd._terminate()
                sd._initialize()
            except Exception:
                pass
        try:
            self.input_devices_list, self.output_devices_list = get_audio_device_lists()
        except Exception as exc:
            self.audio_ready = False
            self.last_error = f"Audio device query failed: {exc}"
            return False, self.last_error
        try:
            in_info, in_id = device_description(self.input_device, "input")
            out_info, out_id = device_description(self.output_device, "output")
            m_rate, m_ch = choose_input_settings(in_id, in_info)
            s_rate, s_ch = choose_output_settings(out_id, out_info)
            self.input_info = in_info
            self.input_device = in_id
            self.output_info = out_info
            self.output_device = out_id
            self.mic_rate, self.mic_channels = m_rate, m_ch
            self.speaker_rate, self.speaker_channels = s_rate, s_ch
            self.audio_ready = True
            self.last_error = ""
            return True, "OK"
        except Exception as exc:
            self.audio_ready = False
            self.last_error = f"Audio Setup Notice: {exc}"
            return False, self.last_error

    def snapshot(self) -> dict[str, Any]:
        s = cfg.load_settings()
        ms = self.lang_ai.summary or {}
        mc = ms.get("metrics_multiclass", {})
        return {
            "type": "state",
            "brand": {"name": cfg.BRAND_NAME, "badge": cfg.BRAND_BADGE, "subtitle": cfg.BRAND_SUBTITLE},
            "running": self.running,
            "gemini_connected": self.gemini_connected,
            "language_a": self.language_a,
            "language_b": self.language_b,
            "voice": self.voice_name,
            "model": self.model_name,
            "api_version": self.api_version,
            "status_text": self.status_text,
            "last_error": self.last_error,
            "audio_ready": self.audio_ready,
            "using_system_default_audio": (self.input_device is None and self.output_device is None),
            "input_device_id": self.input_device,
            "output_device_id": self.output_device,
            "mic_name": self.input_info.get("name", "System Default"),
            "speaker_name": self.output_info.get("name", "System Default"),
            "mic_rate": self.mic_rate,
            "speaker_rate": self.speaker_rate,
            "input_devices": self.input_devices_list,
            "output_devices": self.output_devices_list,
            "audio_telemetry": {
                "mic": self.live_mic_level,
                "zcr": self.live_zcr,
                "speaker": self.live_speaker_active,
                "bands16": self.live_bands16,
                "active_side": self.last_detected_side,
                "cpp_dsp": self.cpp_dsp_loaded,
            },
            "edge_ai": {
                "loaded": bool(self.lang_ai.fast_predict_fn or self.lang_ai.rf_model),
                "fast_forest": bool(self.lang_ai.fast_predict_fn),
                "accuracy_pct": round(mc.get("accuracy", 0.0) * 100.0, 2) if mc else 0.0,
                "macro_f1": mc.get("macro_f1", 0.0),
                "fast_ms": ms.get("fast_inference_ms", 0.07),
                "speedup_x": ms.get("speedup_x", 500.0),
                "total_samples": ms.get("total_samples", 60000),
                "last_prediction": self.last_edge_result,
            },
            "cloud": {
                "lan_ip": get_local_ip(),
                "web_port": cfg.WEB_PORT,
                "ws_port": cfg.WS_PORT,
                "tunnel_url": self.public_tunnel_url,
                "github_repo": s.get("github_repo", cfg.DEFAULT_GH_REPO),
                "telegram_configured": bool(s.get("telegram_token") and s.get("telegram_chat_id")),
            },
            "job": self.job_status,
            "history": self.history[-50:],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    def write_local_snapshot(self, push_gh: bool = False) -> tuple[bool, str]:
        snap = self.snapshot()
        snap["offline_snapshot"] = True
        snap_str = json.dumps(snap, indent=2, ensure_ascii=False)
        cfg.SNAPSHOT_PATH.write_text(snap_str, encoding="utf-8")
        if push_gh:
            return push_file_to_github("snapshot.json", snap_str, "Update NEXTRONIC Live Translator snapshot")
        return True, "Local snapshot.json saved"

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self.clients:
            return
        message = json.dumps(payload, ensure_ascii=False)
        stale = []
        for ws in list(self.clients):
            try:
                await ws.send(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)

    def record_turn(self, item: dict[str, Any], persist_db: bool = False) -> None:
        updated = False
        for idx, existing in enumerate(self.history):
            if existing["turn_id"] == item["turn_id"]:
                self.history[idx] = item
                updated = True
                break
        if not updated:
            self.history.append(item)
            if len(self.history) > 80:
                self.history = self.history[-80:]
        if persist_db and (item.get("heard") or item.get("translation")):
            self.storage.log_turn(item)

    async def set_audio_devices(self, input_id: int | None, output_id: int | None, persist: bool = True) -> None:
        async with self.lock:
            was_running = self.running
            if was_running:
                await self._stop_session_unlocked()
            self.input_device = input_id
            self.output_device = output_id
            ok, msg = self.refresh_audio_hardware(reinit_portaudio=False)
            if persist:
                cfg.save_env_devices(self.input_device, self.output_device)
            if not ok:
                self.status_text = "Select valid Microphone & Speaker or reset to Pi System Default"
                await self.broadcast(self.snapshot())
                return
            self.storage.log_event("AUDIO_UPDATE", f"Mic={self.input_info['name']} | Spk={self.output_info['name']}")
            if was_running:
                await self._start_session_unlocked()
            else:
                mode_lbl = "Pi System Default (PipeWire/BT)" if (input_id is None and output_id is None) else self.input_info["name"]
                self.status_text = f"Audio saved & ready • {mode_lbl}"
                await self.broadcast(self.snapshot())

    async def start_session(self, lang_a: str | None = None, lang_b: str | None = None, voice: str | None = None) -> None:
        async with self.lock:
            if lang_a:
                self.language_a = lang_a.strip()
            if lang_b:
                self.language_b = lang_b.strip()
            if voice:
                self.voice_name = voice.strip()
            if self.language_a.casefold() == self.language_b.casefold():
                self.last_error = "Please choose two different languages."
                await self.broadcast(self.snapshot())
                return
            s = cfg.load_settings()
            self.api_key = s.get("gemini_api_key") or self.api_key
            if not self.api_key:
                self.last_error = "GEMINI_API_KEY missing — add it in Settings or .env"
                await self.broadcast(self.snapshot())
                return
            if not self.audio_ready:
                ok, _ = self.refresh_audio_hardware(reinit_portaudio=False)
                if not ok:
                    await self.broadcast(self.snapshot())
                    return
            await self._stop_session_unlocked()
            await self._start_session_unlocked()

    async def _start_session_unlocked(self) -> None:
        self.last_error = ""
        self.running = True
        self.gemini_connected = False
        self.status_text = f"Connecting Gemini Live ({self.language_a} ↔ {self.language_b})..."
        self.storage.log_event("SESSION_START", f"{self.language_a} <-> {self.language_b} (Voice={self.voice_name})")
        await self.broadcast(self.snapshot())
        self.session_task = asyncio.create_task(
            self._run_translator_loop(self.language_a, self.language_b, self.voice_name),
            name="pi-gemini-live-session",
        )

    async def stop_session(self) -> None:
        async with self.lock:
            had_turns = len(self.history) > 0
            await self._stop_session_unlocked()
            self.status_text = "Stopped — Pi Default Audio Ready"
            self.storage.log_event("SESSION_STOP", f"Stopped after {len(self.history)} turns")
            await self.broadcast(self.snapshot())
            s = cfg.load_settings()
            if had_turns and s.get("telegram_auto_summary_on_stop") and s.get("telegram_token") and s.get("telegram_chat_id"):
                txt = self.telegram.format_conversation_report(self.history, self.language_a, self.language_b)
                threading.Thread(target=self.telegram.send_message, args=(txt, "auto_stop_summary"), daemon=True).start()

    async def _stop_session_unlocked(self) -> None:
        self.running = False
        self.gemini_connected = False
        self.live_mic_level = 0.0
        self.live_speaker_active = False
        self.live_bands16 = [0.0] * 16
        if self.session_task is not None:
            task = self.session_task
            self.session_task = None
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _run_translator_loop(self, language_a: str, language_b: str, voice_name: str) -> None:
        loop = asyncio.get_running_loop()
        mic_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=cfg.MAX_MIC_QUEUE)
        play_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=cfg.MAX_PLAY_QUEUE)
        raw_mic_queue: queue.Queue[bytes] = queue.Queue(maxsize=cfg.MAX_RAW_MIC_QUEUE)
        stop_mic_worker = threading.Event()
        speaker_active = threading.Event()
        last_speaker_audio_time = 0.0
        last_level_emit = 0.0

        def queue_mic(data: bytes) -> None:
            while mic_queue.full():
                try:
                    mic_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                mic_queue.put_nowait(data)
            except asyncio.QueueFull:
                pass

        def microphone_callback(indata, frames, time_info, status) -> None:
            if speaker_active.is_set() or (time.monotonic() - last_speaker_audio_time) < 0.35:
                return
            try:
                frame = bytes(indata)
                try:
                    raw_mic_queue.put_nowait(frame)
                except queue.Full:
                    try:
                        raw_mic_queue.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        raw_mic_queue.put_nowait(frame)
                    except queue.Full:
                        pass
            except Exception:
                pass

        def microphone_processor() -> None:
            nonlocal last_level_emit
            while not stop_mic_worker.is_set():
                try:
                    frame = raw_mic_queue.get(timeout=0.15)
                except queue.Empty:
                    continue
                if speaker_active.is_set() or (time.monotonic() - last_speaker_audio_time) < 0.35:
                    continue
                try:
                    samples = np.frombuffer(frame, dtype=np.int16)
                    if self.mic_channels > 1:
                        samples = samples.reshape(-1, self.mic_channels)
                        mono = np.mean(samples.astype(np.int32), axis=1).astype(np.int16)
                    else:
                        mono = samples

                    now = time.monotonic()
                    if (now - last_level_emit) >= 0.08 and mono.size > 0:
                        last_level_emit = now
                        rms, zcr, bands16 = self.dsp.analyze(mono, self.mic_rate)
                        self.live_mic_level = rms
                        self.live_zcr = zcr
                        self.live_speaker_active = speaker_active.is_set()
                        self.live_bands16 = bands16
                        loop.call_soon_threadsafe(
                            asyncio.create_task,
                            self.broadcast({
                                "type": "audio_level",
                                "mic": rms,
                                "zcr": zcr,
                                "speaker": False,
                                "bands16": bands16,
                                "active_side": self.last_detected_side,
                            }),
                        )

                    if self.mic_rate != cfg.INPUT_RATE:
                        target_count = max(1, int(round(mono.size * cfg.INPUT_RATE / self.mic_rate)))
                        old_p = np.arange(mono.size, dtype=np.float32)
                        new_p = np.linspace(0, max(0, mono.size - 1), target_count, dtype=np.float32)
                        mono = np.clip(np.rint(np.interp(new_p, old_p, mono.astype(np.float32))), -32768, 32767).astype(np.int16)

                    loop.call_soon_threadsafe(queue_mic, mono.astype("<i2", copy=False).tobytes())
                except RuntimeError:
                    return
                except Exception as exc:
                    print(f"[MIC DSP] {exc}", flush=True)

        mic_worker_thread = threading.Thread(target=microphone_processor, name="nextronic-mic-dsp", daemon=True)
        client = genai.Client(api_key=self.api_key, http_options=types.HttpOptions(api_version=self.api_version))
        live_cfg = {
            "response_modalities": ["AUDIO"],
            "realtime_input_config": {
                "automatic_activity_detection": {
                    "disabled": False,
                    "start_of_speech_sensitivity": "LOW",
                    "end_of_speech_sensitivity": "LOW",
                    "prefix_padding_ms": 40,
                    "silence_duration_ms": 700,
                }
            },
            "input_audio_transcription": {},
            "output_audio_transcription": {},
            "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": voice_name}}},
            "system_instruction": build_interpreter_prompt(language_a, language_b),
        }

        async def send_audio(session) -> None:
            while True:
                chunk = await mic_queue.get()
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type=f"audio/pcm;rate={cfg.INPUT_RATE}")
                )

        def _enrich_with_edge_ai(heard_txt: str) -> tuple[str, float, float, str]:
            if not heard_txt.strip():
                return "Auto", 0.0, 0.0, self.last_detected_side
            pred = self.lang_ai.predict(heard_txt)
            self.last_edge_result = pred
            det_cls = pred["predicted_class"]
            # Determine spoken channel side cleanly
            a_low, b_low = language_a.lower(), language_b.lower()
            is_ar_det = det_cls.startswith("Arabic") or det_cls == "Code_Switched_AR_EN"
            if is_ar_det and "arabic" in a_low:
                side = "left"
            elif is_ar_det and "arabic" in b_low:
                side = "right"
            elif not is_ar_det and "arabic" in a_low:
                side = "right"
            else:
                side = "left"
            self.last_detected_side = side
            return det_cls, float(pred["confidence_pct"]), float(pred["inference_ms"]), side

        async def receive_audio(session) -> None:
            nonlocal last_speaker_audio_time
            current_turn_id: int | None = None
            heard_buf = ""
            trans_buf = ""

            while True:
                received_any = False
                async for response in session.receive():
                    received_any = True
                    sc = getattr(response, "server_content", None)
                    if sc is None:
                        if getattr(response, "go_away", None):
                            raise RuntimeError("Gemini requested Live reconnect (goAway).")
                        continue

                    if getattr(sc, "interrupted", False):
                        while not play_queue.empty():
                            try:
                                play_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                break
                        speaker_active.clear()
                        self.live_speaker_active = False
                        if current_turn_id is not None:
                            det_cls, conf, ms, side = _enrich_with_edge_ai(heard_buf)
                            item = {
                                "type": "transcript",
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "turn_id": current_turn_id,
                                "heard": heard_buf.strip(),
                                "translation": trans_buf.strip(),
                                "lang_a": language_a,
                                "lang_b": language_b,
                                "detected_class": det_cls,
                                "edge_conf": conf,
                                "edge_ms": ms,
                                "direction": f"{language_a} -> {language_b}" if side == "left" else f"{language_b} -> {language_a}",
                                "final": True,
                            }
                            self.record_turn(item, persist_db=True)
                            await self.broadcast(item)
                            current_turn_id = None; heard_buf = ""; trans_buf = ""

                    src = getattr(sc, "input_transcription", None)
                    src_txt = getattr(src, "text", None) if src else None
                    trn = getattr(sc, "output_transcription", None)
                    trn_txt = getattr(trn, "text", None) if trn else None

                    if src_txt or trn_txt:
                        if current_turn_id is None:
                            self.turn_counter += 1
                            current_turn_id = self.turn_counter
                            heard_buf = ""; trans_buf = ""
                        if src_txt:
                            heard_buf += src_txt
                        if trn_txt:
                            trans_buf += trn_txt
                        det_cls, conf, ms, side = _enrich_with_edge_ai(heard_buf)
                        item = {
                            "type": "transcript",
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "turn_id": current_turn_id,
                            "heard": heard_buf.strip(),
                            "translation": trans_buf.strip(),
                            "lang_a": language_a,
                            "lang_b": language_b,
                            "detected_class": det_cls,
                            "edge_conf": conf,
                            "edge_ms": ms,
                            "direction": f"{language_a} -> {language_b}" if side == "left" else f"{language_b} -> {language_a}",
                            "final": False,
                        }
                        self.record_turn(item, persist_db=False)
                        await self.broadcast(item)

                    if getattr(sc, "turn_complete", False) and current_turn_id is not None:
                        det_cls, conf, ms, side = _enrich_with_edge_ai(heard_buf)
                        item = {
                            "type": "transcript",
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "turn_id": current_turn_id,
                            "heard": heard_buf.strip(),
                            "translation": trans_buf.strip(),
                            "lang_a": language_a,
                            "lang_b": language_b,
                            "detected_class": det_cls,
                            "edge_conf": conf,
                            "edge_ms": ms,
                            "direction": f"{language_a} -> {language_b}" if side == "left" else f"{language_b} -> {language_a}",
                            "final": True,
                        }
                        self.record_turn(item, persist_db=True)
                        await self.broadcast(item)
                        current_turn_id = None; heard_buf = ""; trans_buf = ""

                    mturn = getattr(sc, "model_turn", None)
                    for part in (getattr(mturn, "parts", []) if mturn else []) or []:
                        inline = getattr(part, "inline_data", None)
                        adata = getattr(inline, "data", None) if inline else None
                        payload = b""
                        if isinstance(adata, (bytes, bytearray, memoryview)) and adata:
                            payload = bytes(adata)
                        elif isinstance(adata, str) and adata:
                            try:
                                payload = base64.b64decode(adata, validate=False)
                            except Exception:
                                payload = b""
                        if payload:
                            while play_queue.full():
                                try:
                                    play_queue.get_nowait()
                                except asyncio.QueueEmpty:
                                    break
                            try:
                                play_queue.put_nowait(payload)
                                speaker_active.set()
                                self.live_speaker_active = True
                            except asyncio.QueueFull:
                                pass

                if not received_any:
                    raise RuntimeError("Gemini receive stream ended without messages.")

        async def play_audio() -> None:
            nonlocal last_speaker_audio_time
            stream = sd.RawOutputStream(
                device=self.output_device,
                samplerate=self.speaker_rate,
                channels=self.speaker_channels,
                dtype="int16",
                blocksize=max(1, int(round(self.speaker_rate * cfg.FRAME_MS / 1000))),
                latency="high",
            )
            stream.start()
            target_samples = max(1, int(round(cfg.OUTPUT_RATE * cfg.PLAY_BUFFER_MS / 1000)))
            try:
                while True:
                    first = await play_queue.get()
                    if first is None:
                        break
                    chunks = [first]
                    total_s = len(first) // 2
                    while total_s < target_samples:
                        try:
                            nxt = await asyncio.wait_for(play_queue.get(), timeout=0.035)
                        except asyncio.TimeoutError:
                            break
                        if nxt is None:
                            break
                        chunks.append(nxt)
                        total_s += len(nxt) // 2

                    combined = b"".join(chunks)
                    mono = resample_pcm16(combined, cfg.OUTPUT_RATE, self.speaker_rate)
                    if mono.size == 0:
                        continue
                    rms, zcr, bands16 = self.dsp.analyze(mono, self.speaker_rate)
                    self.live_mic_level = rms
                    self.live_zcr = zcr
                    self.live_speaker_active = True
                    self.live_bands16 = bands16
                    await self.broadcast({
                        "type": "audio_level",
                        "mic": rms,
                        "zcr": zcr,
                        "speaker": True,
                        "bands16": bands16,
                        "active_side": "right" if self.last_detected_side == "left" else "left",
                    })
                    out_s = np.column_stack((mono, mono)).reshape(-1) if self.speaker_channels == 2 else mono
                    await asyncio.to_thread(stream.write, out_s.astype("<i2", copy=False).tobytes())
                    if play_queue.empty():
                        last_speaker_audio_time = time.monotonic()
                        speaker_active.clear()
                        self.live_speaker_active = False
            finally:
                speaker_active.clear()
                self.live_speaker_active = False
                try:
                    stream.stop()
                finally:
                    stream.close()

        input_stream = None
        playback_task: asyncio.Task | None = None
        reconnect_delay = 2.0
        try:
            mic_worker_thread.start()
            input_stream = sd.InputStream(
                device=self.input_device,
                samplerate=self.mic_rate,
                blocksize=max(1, int(round(self.mic_rate * cfg.FRAME_MS / 1000))),
                channels=self.mic_channels,
                dtype="int16",
                latency="high",
                callback=microphone_callback,
            )
            input_stream.start()
            playback_task = asyncio.create_task(play_audio(), name="pi-play-translation")

            while self.running:
                try:
                    async with client.aio.live.connect(model=self.model_name, config=live_cfg) as session:
                        self.gemini_connected = True
                        self.last_error = ""
                        self.status_text = f"LIVE • {language_a} ↔ {language_b} (Pi Mic & Speaker)"
                        print(f"[LIVE] {self.status_text}", flush=True)
                        await self.broadcast(self.snapshot())
                        reconnect_delay = 2.0
                        t_send = asyncio.create_task(send_audio(session))
                        t_recv = asyncio.create_task(receive_audio(session))
                        try:
                            await asyncio.gather(t_send, t_recv)
                        finally:
                            for t in (t_send, t_recv):
                                if not t.done():
                                    t.cancel()
                            await asyncio.gather(t_send, t_recv, return_exceptions=True)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.gemini_connected = False
                    msg = f"{type(exc).__name__}: {exc}"
                    low = msg.lower()
                    if any(m in low for m in ("401", "403", "api key", "unauthorized", "invalid_argument", "not found", "404")):
                        self.running = False
                        self.last_error = msg
                        self.status_text = "API / Model Error"
                        await self.broadcast(self.snapshot())
                        return
                    self.status_text = f"Reconnecting in {reconnect_delay:.0f}s..."
                    await self.broadcast(self.snapshot())
                    await asyncio.sleep(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 1.6, 18.0)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.running = False
            self.gemini_connected = False
            self.last_error = f"Audio hardware error: {exc}"
            self.status_text = "Audio Error — Check Mic/Speaker or Reset to Default"
            await self.broadcast(self.snapshot())
        finally:
            self.gemini_connected = False
            self.live_speaker_active = False
            if input_stream is not None:
                try:
                    input_stream.stop()
                finally:
                    input_stream.close()
            stop_mic_worker.set()
            if mic_worker_thread.is_alive():
                mic_worker_thread.join(timeout=1.0)
            if playback_task is not None:
                playback_task.cancel()
                await asyncio.gather(playback_task, return_exceptions=True)
            try:
                await client.aio.aclose()
            except Exception:
                pass

    # --- Integrated Gemini AI Chatbot (Bottom Workspace Assistant) ---
    def ask_chatbot(self, user_text: str) -> dict[str, Any]:
        txt = (user_text or "").strip()
        if not txt:
            return {"ok": False, "error": "Empty message"}
        self.storage.log_chat("user", txt)
        s = cfg.load_settings()
        api_key = str(s.get("gemini_api_key") or self.api_key or "").strip()
        recent_turns = self.history[-12:] if self.history else self.storage.get_recent_turns(12)
        turns_summary = [
            {"turn": t.get("turn_id"), "heard": t.get("heard"), "translation": t.get("translation"), "lang": t.get("detected_class")}
            for t in recent_turns
        ]
        edge_pred = self.lang_ai.predict(txt)
        reply = ""

        if api_key and genai is not None:
            sys_inst = (
                "You are NEXTRONIC Live Translator AI Assistant embedded inside a Raspberry Pi real-time speech translation platform. "
                "Respond clearly in the user's language (Egyptian Arabic or English). "
                "You can summarize the active conversation, extract vocabulary/key phrases, translate any text the user types, "
                "or explain the Edge Language Identification AI metrics.\n"
                f"Active Language Pair: {self.language_a} <-> {self.language_b} | Status: {self.status_text}\n"
                f"Recent Conversation Turns:\n{json.dumps(turns_summary, ensure_ascii=False)}\n"
                f"Edge AI Analysis of User Input: {edge_pred['predicted_class']} ({edge_pred['confidence_pct']}%, {edge_pred['inference_ms']} ms)"
            )
            try:
                client = genai.Client(api_key=api_key)
                for mname in cfg.GEMINI_CHAT_MODELS:
                    try:
                        resp = client.models.generate_content(
                            model=mname,
                            contents=txt,
                            config=types.GenerateContentConfig(system_instruction=sys_inst, temperature=0.35),
                        )
                        if resp.text:
                            reply = resp.text.strip()
                            break
                    except Exception:
                        continue
            except Exception:
                reply = ""

        if not reply:
            prim = edge_pred.get("primitive_mt", {})
            reply = "\n".join([
                f"🤖 ملخص فوري من محرك NEXTRONIC المحلي (Offline Fallback):",
                f"• اللغة المكتشفة لرسالتك (Fast-Forest): {edge_pred['display_ar']} بثقة {edge_pred['confidence_pct']}% في {edge_pred['inference_ms']} ms",
                f"• الترجمة الإحصائية الأساسية (Phrase-Table): {prim.get('output', '--')} (تغطية {prim.get('coverage_pct', 0)}%)",
                f"• الجلسة الحالية: {self.language_a} ↔ {self.language_b} | عدد الجمل المترجمة: {len(recent_turns)}",
                "*(تأكد من اتصال الإنترنت وصلاحية GEMINI_API_KEY لتفعيل ردود Gemini التفاعلية الكاملة)*",
            ])

        self.storage.log_chat("assistant", reply)
        return {"ok": True, "reply": reply, "edge_analysis": edge_pred}

    def run_training_bg(self) -> dict[str, Any]:
        with self._job_lock:
            if self.job_status["running"]:
                return {"ok": False, "error": "Training already running"}
            self.job_status = {"running": True, "name": "Train 60k Language AI + 8 Charts", "log": "Starting...\n", "ok": None}

        def worker():
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(cfg.BASE_DIR / "train_language_ai.py")],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(cfg.BASE_DIR),
                )
                lines = []
                for ln in proc.stdout:
                    lines.append(ln)
                    with self._job_lock:
                        self.job_status["log"] = "".join(lines[-80:])
                rc = proc.wait()
                if rc == 0:
                    self.lang_ai.reload()
                    self.write_local_snapshot(push_gh=False)
                with self._job_lock:
                    self.job_status["running"] = False
                    self.job_status["ok"] = (rc == 0)
            except Exception as exc:
                with self._job_lock:
                    self.job_status["running"] = False
                    self.job_status["ok"] = False
                    self.job_status["log"] += f"\n[ERR] {exc}\n"

        threading.Thread(target=worker, daemon=True).start()
        return {"ok": True, "started": True}


# ==============================================================================
# Unified HTTP REST Server (:8080) — Works on LAN + Cloudflare HTTPS + GitHub Pages
# ==============================================================================
def start_http_server(bridge: PiTranslatorBridge, port: int = cfg.WEB_PORT) -> ThreadingHTTPServer:
    def _run_coro(coro):
        if bridge.loop is None:
            return
        fut = asyncio.run_coroutine_threadsafe(coro, bridge.loop)
        fut.result(timeout=10.0)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, obj: Any, status: int = 200):
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(status); self._cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers(); self.wfile.write(b)
            except BrokenPipeError:
                pass

        def _send_bytes(self, data: bytes, ctype: str, dl_name: str | None = None):
            try:
                self.send_response(200); self._cors()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                if dl_name:
                    self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                self.end_headers(); self.wfile.write(data)
            except BrokenPipeError:
                pass

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or 0)
            return json.loads((self.rfile.read(n) if n > 0 else b"{}").decode("utf-8") or "{}")

        def do_OPTIONS(self):
            self.send_response(204); self._cors(); self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path, qs = parsed.path, parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                return self._send_bytes((cfg.BASE_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._send_json(bridge.snapshot())
            if path == "/api/reports":
                return self._send_json({**load_reports_payload(), "job": bridge.job_status})
            if path == "/api/archive":
                return self._send_json(bridge.storage.get_archive_payload())
            if path == "/api/settings":
                s = cfg.load_settings()
                return self._send_json({
                    "telegram_chat_id": s.get("telegram_chat_id", ""),
                    "has_telegram_token": bool(s.get("telegram_token")),
                    "telegram_enabled": bool(s.get("telegram_enabled", True)),
                    "telegram_auto_summary_on_stop": bool(s.get("telegram_auto_summary_on_stop", False)),
                    "github_repo": s.get("github_repo", cfg.DEFAULT_GH_REPO),
                    "has_github_token": bool(s.get("github_token")),
                    "has_gemini_key": bool(s.get("gemini_api_key")),
                    "gemini_model": s.get("gemini_model", "gemini-3.8-live"),
                })
            if path == "/api/export/excel":
                try:
                    data = build_session_excel_bytes(bridge.storage, bridge)
                    fname = f"Nextronic_Translator_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
                    return self._send_bytes(data, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", fname)
                except Exception as exc:
                    return self._send_json({"ok": False, "error": str(exc)}, 500)
            if path == "/api/export/txt":
                turns = bridge.history or bridge.storage.get_recent_turns(300)
                lines = [
                    f"[#{t.get('turn_id', i)}] ({t.get('timestamp','')}) [{t.get('detected_class','')}] {t.get('lang_a','')} <-> {t.get('lang_b','')}\n"
                    f"Heard      : {t.get('heard','')}\n"
                    f"Translation: {t.get('translation','')}\n"
                    for i, t in enumerate(turns, 1)
                ]
                txt_b = ("\n---\n".join(lines) if lines else "No translated turns yet.").encode("utf-8")
                return self._send_bytes(txt_b, "text/plain; charset=utf-8", f"Nextronic_Transcript_{datetime.now().strftime('%Y%m%d_%H%M')}.txt")
            if path.startswith("/reports/"):
                fname = Path(path.replace("/reports/", "")).name
                fpath = cfg.REPORTS_DIR / fname
                if not fpath.is_file():
                    return self._send_json({"error": "Not found"}, 404)
                return self._send_bytes(
                    fpath.read_bytes(),
                    mimetypes.guess_type(str(fpath))[0] or "application/octet-stream",
                    fname if qs.get("download") == ["1"] else None,
                )
            return self._send_json({"error": "Not found"}, 404)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self._read_json()
            except Exception:
                return self._send_json({"ok": False, "error": "Invalid JSON"}, 400)

            if path == "/api/command":
                action = str(body.get("action") or body.get("cmd") or "").strip()
                try:
                    if action == "start":
                        _run_coro(bridge.start_session(body.get("language_a"), body.get("language_b"), body.get("voice")))
                    elif action == "stop":
                        _run_coro(bridge.stop_session())
                    elif action == "set_languages":
                        la = str(body.get("language_a", bridge.language_a)).strip()
                        lb = str(body.get("language_b", bridge.language_b)).strip()
                        vc = str(body.get("voice", bridge.voice_name)).strip()
                        if bridge.running:
                            _run_coro(bridge.start_session(la, lb, vc))
                        else:
                            bridge.language_a, bridge.language_b, bridge.voice_name = la, lb, vc
                            bridge.status_text = f"Languages set: {la} ↔ {lb} (Ready)"
                            _run_coro(bridge.broadcast(bridge.snapshot()))
                    elif action == "set_audio_devices":
                        in_v = body.get("input_device")
                        out_v = body.get("output_device")
                        in_id = None if (in_v in (None, "", "default")) else int(in_v)
                        out_id = None if (out_v in (None, "", "default")) else int(out_v)
                        _run_coro(bridge.set_audio_devices(in_id, out_id, persist=bool(body.get("persist", True))))
                    elif action == "reset_audio_defaults":
                        _run_coro(bridge.set_audio_devices(None, None, persist=True))
                    elif action == "refresh_devices":
                        bridge.refresh_audio_hardware(reinit_portaudio=not bridge.running)
                        if not bridge.last_error:
                            bridge.status_text = "Audio device list refreshed from Raspberry Pi"
                        _run_coro(bridge.broadcast(bridge.snapshot()))
                    elif action == "clear_history":
                        bridge.history.clear()
                        _run_coro(bridge.broadcast(bridge.snapshot()))
                    elif action == "train_model":
                        return self._send_json(bridge.run_training_bg())
                    elif action == "push_snapshot":
                        ok, msg = bridge.write_local_snapshot(push_gh=True)
                        return self._send_json({"ok": ok, "message": msg})
                    else:
                        return self._send_json({"ok": False, "error": f"Unknown action: {action}"}, 400)
                    return self._send_json({"ok": True, "state": bridge.snapshot()})
                except Exception as exc:
                    return self._send_json({"ok": False, "error": str(exc)}, 500)

            if path == "/api/ml_predict":
                text = str(body.get("text", "")).strip()
                if not text:
                    return self._send_json({"ok": False, "error": "Enter text to analyze"}, 400)
                return self._send_json({"ok": True, **bridge.lang_ai.predict(text)})

            if path == "/api/chat":
                return self._send_json(bridge.ask_chatbot(str(body.get("message", ""))))

            if path == "/api/settings":
                saved = cfg.save_settings(body)
                if body.get("gemini_api_key"):
                    bridge.api_key = saved["gemini_api_key"]
                return self._send_json({"ok": True, "message": "Settings saved to translator_settings.json & .env!"})

            if path == "/api/telegram/test":
                ok, msg = bridge.telegram.send_message(
                    "✅ <b>NEXTRONIC LIVE TRANSLATOR v3</b> connected to Telegram successfully!\n"
                    f"🎙️ Active Pair: <b>{bridge.language_a} ↔ {bridge.language_b}</b>\n"
                    f"🧠 Edge Language AI: <b>{bridge.lang_ai.summary.get('metrics_multiclass',{}).get('accuracy',0)*100:.2f}% Acc</b>",
                    action="test",
                )
                return self._send_json({"ok": ok, "message": msg})

            if path == "/api/telegram/send_transcript":
                turns = bridge.history or bridge.storage.get_recent_turns(30)
                txt = bridge.telegram.format_conversation_report(turns, bridge.language_a, bridge.language_b)
                ok, msg = bridge.telegram.send_message(txt, action="send_transcript")
                return self._send_json({"ok": ok, "message": msg})

            if path == "/api/telegram/send_excel":
                try:
                    xlsx_b = build_session_excel_bytes(bridge.storage, bridge)
                    fname = f"Nextronic_Translator_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
                    ok, msg = bridge.telegram.send_document(
                        fname, xlsx_b,
                        f"📊 NEXTRONIC Live Translator — Full Conversation & AI Excel Report ({bridge.language_a} ↔ {bridge.language_b})",
                    )
                    return self._send_json({"ok": ok, "message": msg})
                except Exception as exc:
                    return self._send_json({"ok": False, "message": str(exc)}, 500)

            return self._send_json({"ok": False, "error": "Route not found"}, 404)

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, name="nextronic-http", daemon=True).start()
    return server


# ==============================================================================
# Cloudflare Quick Tunnel + Automatic GitHub Pages 24/7 Sync
# ==============================================================================
def start_cloudflare_github_sync(bridge: PiTranslatorBridge, port: int = cfg.WEB_PORT) -> None:
    if not shutil.which("cloudflared"):
        print("[CLOUD] cloudflared not found — running Local LAN mode only.", flush=True)
        return

    def _worker() -> None:
        try:
            proc = subprocess.Popen(
                ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            for line in proc.stdout:
                m = re.search(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", line)
                if m:
                    url = m.group(1)
                    bridge.public_tunnel_url = url
                    cfg.TUNNEL_PATH.write_text(json.dumps({"url": url, "updated": datetime.now().isoformat()}, indent=2), encoding="utf-8")
                    print(f"[CLOUD] Public HTTPS Dashboard -> {url}", flush=True)
                    ok1, msg1 = push_file_to_github("tunnel.json", json.dumps({"url": url}), "Update Cloudflare tunnel URL")
                    print(f"[GITHUB] {msg1}", flush=True)
                    ok2, msg2 = bridge.write_local_snapshot(push_gh=True)
                    print(f"[GITHUB] {msg2}", flush=True)
                    if ok1:
                        repo = cfg.load_settings().get("github_repo", cfg.DEFAULT_GH_REPO)
                        if "/" in repo:
                            owner, rname = repo.split("/", 1)
                            print(f"[GITHUB] Permanent 24/7 URL -> https://{owner}.github.io/{rname}/", flush=True)
                    break
        except Exception as exc:
            print(f"[CLOUD WARN] {exc}", flush=True)

    threading.Thread(target=_worker, name="CloudflareGitHubSync", daemon=True).start()


# ==============================================================================
# WebSocket Handler (:8765 for Low-Latency LAN)
# ==============================================================================
async def handle_ws_client(websocket: Any, bridge: PiTranslatorBridge) -> None:
    bridge.clients.add(websocket)
    try:
        await websocket.send(json.dumps(bridge.snapshot(), ensure_ascii=False))
        async for raw_message in websocket:
            try:
                cmd = json.loads(raw_message)
            except json.JSONDecodeError:
                continue
            action = str(cmd.get("action", "")).strip()
            if action == "start":
                await bridge.start_session(cmd.get("language_a"), cmd.get("language_b"), cmd.get("voice"))
            elif action == "stop":
                await bridge.stop_session()
            elif action == "set_languages":
                la = str(cmd.get("language_a", bridge.language_a)).strip()
                lb = str(cmd.get("language_b", bridge.language_b)).strip()
                vc = str(cmd.get("voice", bridge.voice_name)).strip()
                if bridge.running:
                    await bridge.start_session(la, lb, vc)
                else:
                    async with bridge.lock:
                        bridge.language_a, bridge.language_b, bridge.voice_name = la, lb, vc
                        bridge.status_text = f"Languages set: {la} ↔ {lb} (Ready)"
                        await bridge.broadcast(bridge.snapshot())
            elif action == "set_audio_devices":
                in_v, out_v = cmd.get("input_device"), cmd.get("output_device")
                in_id = None if (in_v in (None, "", "default")) else int(in_v)
                out_id = None if (out_v in (None, "", "default")) else int(out_v)
                await bridge.set_audio_devices(in_id, out_id, persist=bool(cmd.get("persist", True)))
            elif action == "reset_audio_defaults":
                await bridge.set_audio_devices(None, None, persist=True)
            elif action == "refresh_devices":
                async with bridge.lock:
                    bridge.refresh_audio_hardware(reinit_portaudio=not bridge.running)
                    if not bridge.last_error:
                        bridge.status_text = "Audio device list refreshed from Raspberry Pi"
                    await bridge.broadcast(bridge.snapshot())
            elif action == "clear_history":
                bridge.history.clear()
                await bridge.broadcast(bridge.snapshot())
            elif action == "ping":
                await websocket.send(json.dumps({"type": "pong"}))
    except Exception:
        pass
    finally:
        bridge.clients.discard(websocket)


async def async_main() -> int:
    cfg.load_env_file()
    ap = argparse.ArgumentParser(description=cfg.BRAND_NAME)
    ap.add_argument("--list-devices", action="store_true", help="List PortAudio/PipeWire devices and exit.")
    ap.add_argument("--autostart", action="store_true", help="Start translating automatically on boot.")
    args = ap.parse_args()

    if args.list_devices and sd is not None:
        for i, d in enumerate(sd.query_devices()):
            print(f"[{i}] {d['name']} | IN:{d['max_input_channels']} OUT:{d['max_output_channels']} | {int(d['default_samplerate'])}Hz")
        return 0

    storage = TranslatorStorage()
    telegram = TelegramNotifier(storage)
    lang_ai = EdgeLanguageAI()
    bridge = PiTranslatorBridge(storage, telegram, lang_ai)
    bridge.loop = asyncio.get_running_loop()
    bridge.write_local_snapshot(push_gh=False)

    start_http_server(bridge, cfg.WEB_PORT)
    start_cloudflare_github_sync(bridge, cfg.WEB_PORT)

    ip = get_local_ip()
    ms = lang_ai.summary or {}
    print("\n" + "=" * 74, flush=True)
    print(f"  {cfg.BRAND_NAME} v3 — Raspberry Pi Hardware + Edge AI + Cloud 24/7", flush=True)
    print(f"  Local Dashboard : http://{ip}:{cfg.WEB_PORT}/", flush=True)
    print(f"  WebSocket LAN   : ws://{ip}:{cfg.WS_PORT}/", flush=True)
    print(f"  Pi Microphone   : {bridge.input_info['name']} ({bridge.mic_rate} Hz) [Default Preserved: {bridge.input_device is None}]", flush=True)
    print(f"  Pi Speaker      : {bridge.output_info['name']} ({bridge.speaker_rate} Hz) [Default Preserved: {bridge.output_device is None}]", flush=True)
    print(f"  C++ Audio DSP   : {'ACTIVE (libnextronic_dsp.so)' if bridge.cpp_dsp_loaded else 'NumPy Fallback'}", flush=True)
    print(f"  Edge Lang AI    : {'Fast-Forest Active' if lang_ai.fast_predict_fn else 'RF'} ({ms.get('metrics_multiclass',{}).get('accuracy',0)*100:.2f}% Acc | {ms.get('fast_inference_ms',0)} ms)", flush=True)
    print("=" * 74 + "\n", flush=True)

    if args.autostart:
        await bridge.start_session()

    if websockets is not None:
        async with websockets.serve(lambda ws: handle_ws_client(ws, bridge), "0.0.0.0", cfg.WS_PORT):
            await asyncio.Future()
    else:
        await asyncio.Future()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(async_main()))
    except KeyboardInterrupt:
        print("\n[SHUTDOWN] NEXTRONIC Live Translator stopped cleanly.")
