# -*- coding: utf-8 -*-
"""Persistent SQLite WAL Archive + 5-Sheet Styled Excel Exporter + Telegram Bot Dispatcher
for NEXTRONIC Live Translator v3."""
from __future__ import annotations

import io
import sqlite3
import threading
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import config as cfg

try:
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
except Exception:
    openpyxl = None


class TranslatorStorage:
    def __init__(self, db_path: Path = cfg.DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_tables(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    turn_id INTEGER,
                    lang_a TEXT,
                    lang_b TEXT,
                    detected_class TEXT,
                    edge_conf REAL DEFAULT 0.0,
                    edge_ms REAL DEFAULT 0.0,
                    direction TEXT,
                    heard TEXT,
                    translation TEXT
                );
                CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS system_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS telegram_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    action TEXT NOT NULL,
                    ok INTEGER DEFAULT 0,
                    details TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_turns_id ON conversation_turns(id DESC);
                CREATE INDEX IF NOT EXISTS idx_chat_id ON chat_logs(id DESC);
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def log_turn(self, turn: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_turns
                (timestamp, turn_id, lang_a, lang_b, detected_class, edge_conf, edge_ms, direction, heard, translation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn.get("timestamp") or self._now(),
                    int(turn.get("turn_id", 0)),
                    str(turn.get("lang_a", "")),
                    str(turn.get("lang_b", "")),
                    str(turn.get("detected_class", "Unknown")),
                    float(turn.get("edge_conf", 0.0)),
                    float(turn.get("edge_ms", 0.0)),
                    str(turn.get("direction", "")),
                    str(turn.get("heard", "")),
                    str(turn.get("translation", "")),
                ),
            )

    def log_chat(self, role: str, content: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO chat_logs (timestamp, role, content) VALUES (?, ?, ?)",
                (self._now(), str(role), str(content)),
            )

    def log_event(self, event_type: str, details: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO system_events (timestamp, event_type, details) VALUES (?, ?, ?)",
                (self._now(), str(event_type), str(details)),
            )

    def log_telegram(self, action: str, ok: bool, details: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO telegram_logs (timestamp, action, ok, details) VALUES (?, ?, ?, ?)",
                (self._now(), str(action), 1 if ok else 0, str(details)),
            )

    def get_recent_turns(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversation_turns ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def get_recent_chats(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_logs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def get_recent_events(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM system_events ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_telegram(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM telegram_logs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_archive_payload(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            n_turns = conn.execute("SELECT COUNT(*) FROM conversation_turns").fetchone()[0]
            n_chats = conn.execute("SELECT COUNT(*) FROM chat_logs").fetchone()[0]
            n_tg = conn.execute("SELECT COUNT(*) FROM telegram_logs").fetchone()[0]
            return {
                "counts": {"turns": n_turns, "chats": n_chats, "telegram": n_tg},
                "turns": self.get_recent_turns(120),
                "chats": self.get_recent_chats(60),
                "events": self.get_recent_events(60),
                "telegram_logs": self.get_recent_telegram(30),
            }


class TelegramNotifier:
    def __init__(self, storage: TranslatorStorage) -> None:
        self.storage = storage

    def send_message(self, text: str, action: str = "sendMessage") -> tuple[bool, str]:
        s = cfg.load_settings()
        tok = str(s.get("telegram_token", "")).strip()
        cid = str(s.get("telegram_chat_id", "")).strip()
        if not tok or not cid:
            msg = "Missing Telegram Bot Token or Chat ID in Settings."
            self.storage.log_telegram(action, False, msg)
            return False, msg
        try:
            url = f"https://api.telegram.org/bot{tok}/sendMessage"
            data = urllib.parse.urlencode(
                {"chat_id": cid, "text": text[:4000], "parse_mode": "HTML"}
            ).encode("utf-8")
            with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=15) as r:
                ok = r.status == 200
                msg = "Sent to Telegram successfully!" if ok else f"HTTP {r.status}"
                self.storage.log_telegram(action, ok, msg)
                return ok, msg
        except Exception as exc:
            self.storage.log_telegram(action, False, str(exc))
            return False, str(exc)

    def send_document(self, filename: str, file_bytes: bytes, caption: str = "") -> tuple[bool, str]:
        s = cfg.load_settings()
        tok = str(s.get("telegram_token", "")).strip()
        cid = str(s.get("telegram_chat_id", "")).strip()
        if not tok or not cid:
            msg = "Missing Telegram Bot Token or Chat ID in Settings."
            self.storage.log_telegram("sendDocument", False, msg)
            return False, msg
        try:
            boundary = "----NextronicTranslatorBoundary7721"
            crlf = b"\r\n"
            b_line = ("--" + boundary).encode()
            parts = [
                b_line + crlf + b'Content-Disposition: form-data; name="chat_id"' + crlf + crlf + cid.encode() + crlf
            ]
            if caption:
                parts.append(
                    b_line + crlf + b'Content-Disposition: form-data; name="caption"' + crlf + crlf
                    + caption.encode("utf-8") + crlf
                )
            parts.append(
                b_line + crlf
                + f'Content-Disposition: form-data; name="document"; filename="{filename}"'.encode("utf-8") + crlf
                + b"Content-Type: application/octet-stream" + crlf + crlf
                + file_bytes + crlf + b_line + b"--" + crlf
            )
            body = b"".join(parts)
            url = f"https://api.telegram.org/bot{tok}/sendDocument"
            req = urllib.request.Request(
                url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
            )
            with urllib.request.urlopen(req, timeout=25) as r:
                ok = r.status == 200
                msg = f"Sent {filename} to Telegram!" if ok else f"HTTP {r.status}"
                self.storage.log_telegram("sendDocument", ok, msg)
                return ok, msg
        except Exception as exc:
            self.storage.log_telegram("sendDocument", False, str(exc))
            return False, str(exc)

    def format_conversation_report(self, turns: list[dict[str, Any]], lang_a: str, lang_b: str) -> str:
        header = [
            f"🌐 <b>NEXTRONIC LIVE TRANSLATOR — Conversation Summary</b>",
            f"🗣️ <b>Pair:</b> {lang_a} ↔ {lang_b} | <b>Turns:</b> {len(turns)}",
            f"🕒 <b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "━━━━━━━━━━━━━━━━━━━━",
        ]
        if not turns:
            header.append("<i>No translated turns recorded yet in this session.</i>")
            return "\n".join(header)

        body: list[str] = []
        for idx, t in enumerate(turns[-18:], 1):
            heard = str(t.get("heard", "")).replace("<", "&lt;").replace(">", "&gt;")
            trans = str(t.get("translation", "")).replace("<", "&lt;").replace(">", "&gt;")
            det = t.get("detected_class") or ""
            badge = f" [{det}]" if det else ""
            body.append(f"<b>#{idx}{badge}</b>\n• <i>Heard:</i> {heard}\n• <i>Translated:</i> {trans}")
        return "\n".join(header + body)[:3950]


def build_session_excel_bytes(storage: TranslatorStorage, bridge: Any) -> bytes:
    if openpyxl is None:
        raise RuntimeError("openpyxl is not installed. Run: pip install openpyxl")

    wb = openpyxl.Workbook()
    hdr_fill = PatternFill("solid", fgColor="0F172A")
    hdr_font = Font(bold=True, color="FFFFFF", size=10)
    zebra_fill = PatternFill("solid", fgColor="F1F5F9")
    accent_fill = PatternFill("solid", fgColor="ECFDF5")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    def style_sheet(ws, headers, rows, highlight_col: int | None = None):
        ws.append(headers)
        for ci in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=ci)
            c.fill = hdr_fill; c.font = hdr_font; c.border = border
            c.alignment = Alignment(horizontal="center", vertical="center")
        for ri, row in enumerate(rows, start=2):
            ws.append(row)
            for ci in range(1, len(headers) + 1):
                c = ws.cell(row=ri, column=ci)
                c.border = border
                c.alignment = Alignment(vertical="top", wrap_text=True)
                if highlight_col is not None and ci - 1 == highlight_col:
                    c.fill = accent_fill
                elif ri % 2 == 0:
                    c.fill = zebra_fill
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ml = max((len(str(cell.value or "")) for cell in col), default=10)
            ws.column_dimensions[col[0].column_letter].width = min(48, max(13, ml + 3))

    turns = storage.get_recent_turns(500)
    if not turns and getattr(bridge, "history", None):
        turns = list(bridge.history)
    chats = storage.get_recent_chats(120)
    ms = getattr(bridge.lang_ai, "summary", {}) if getattr(bridge, "lang_ai", None) else {}
    mc = ms.get("metrics_multiclass", {})

    # 1. Executive Summary
    ws1 = wb.active
    ws1.title = "Executive_Summary"
    style_sheet(ws1, ["Metric", "Value", "Technical Notes"], [
        ["Platform", cfg.BRAND_NAME, "Bidirectional Gemini Live + Edge Language AI"],
        ["Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Exported from Raspberry Pi"],
        ["Active Language Pair", f"{bridge.language_a} ↔ {bridge.language_b}", f"Voice: {bridge.voice_name}"],
        ["Live Speech Model", bridge.model_name, f"API: {bridge.api_version} (16kHz in / 24kHz out)"],
        ["Total Archived Turns", len(turns), "Stored in SQLite WAL (translator_archive.db)"],
        ["Chatbot Interactions", len(chats), "Gemini Assistant + Offline Deterministic Fallback"],
        ["Edge Language AI Model", ms.get("model_type", "Fast-Forest"), f"{ms.get('total_samples', 60000):,} multilingual samples"],
        ["Edge 8-Class Accuracy", f"{mc.get('accuracy', 0)*100:.2f}%" if mc else "N/A", f"Macro F1: {mc.get('macro_f1', 'N/A')} | AUC: {mc.get('macro_roc_auc', 'N/A')}"],
        ["Edge Inference Latency", f"{ms.get('fast_inference_ms', 'N/A')} ms", f"{ms.get('speedup_x', 'N/A')}x faster than Scikit-learn"],
        ["Active Pi Microphone", bridge.input_info.get("name", "System Default"), f"{bridge.mic_rate} Hz ({bridge.mic_channels}ch)"],
        ["Active Pi Speaker", bridge.output_info.get("name", "System Default"), f"{bridge.speaker_rate} Hz ({bridge.speaker_channels}ch)"],
        ["C++ Audio DSP Accel", "ACTIVE (libnextronic_dsp.so)" if bridge.cpp_dsp_loaded else "NumPy Fallback", "16-Band Goertzel Spectrum + RMS/ZCR"],
    ])

    # 2. Conversation Transcript
    ws2 = wb.create_sheet("Conversation_Transcript")
    turn_rows = [
        [
            t.get("timestamp", ""),
            t.get("turn_id", i),
            f"{t.get('lang_a', bridge.language_a)} ↔ {t.get('lang_b', bridge.language_b)}",
            t.get("detected_class", "Auto"),
            f"{float(t.get('edge_conf', 0.0)):.1f}%",
            f"{float(t.get('edge_ms', 0.0)):.4f} ms",
            t.get("heard", ""),
            t.get("translation", ""),
        ]
        for i, t in enumerate(turns, 1)
    ] or [["No conversation turns recorded yet", "", "", "", "", "", "", ""]]
    style_sheet(
        ws2,
        ["Timestamp", "Turn #", "Language Pair", "Edge AI Detected", "Edge Conf", "Edge Latency", "Original Speech (Heard)", "Live Translation"],
        turn_rows,
        highlight_col=7 if turns else None,
    )

    # 3. Language Analytics
    ws3 = wb.create_sheet("Language_Analytics")
    cnt = Counter(t.get("detected_class", "Unknown") for t in turns) if turns else Counter()
    total_t = max(1, len(turns))
    analytics_rows = [
        [cls, c, f"{(c / total_t) * 100.0:.1f}%", cfg.LANG_CLASS_LABELS_AR.get(cls, cls)]
        for cls, c in cnt.most_common()
    ] or [["No turns analyzed yet", 0, "0.0%", "Start a live session to populate analytics"]]
    style_sheet(ws3, ["Detected Class", "Turn Count", "Share (%)", "Arabic Label"], analytics_rows)

    # 4. Edge AI Model Metrics
    ws4 = wb.create_sheet("Edge_AI_Metrics")
    fi = ms.get("feature_importances", {})
    fi_rows = [[i, k, f"{v*100:.3f}%"] for i, (k, v) in enumerate(sorted(fi.items(), key=lambda x: -x[1])[:20], 1)] or [["N/A", "Run train_language_ai.py", "0%"]]
    style_sheet(ws4, ["Rank", "Alphabet / N-Gram Feature", "Importance (%)"], fi_rows)

    # 5. Chatbot & System Logs
    ws5 = wb.create_sheet("Chatbot_&_System_Logs")
    chat_rows = [[c["timestamp"], f"CHAT ({c['role'].upper()})", c["content"]] for c in chats]
    ev_rows = [[e["timestamp"], f"SYS ({e['event_type']})", e["details"]] for e in storage.get_recent_events(80)]
    all_logs = chat_rows + ev_rows or [["No events yet", "INFO", "Ready"]]
    style_sheet(ws5, ["Timestamp", "Category", "Message / Details"], all_logs)

    bio = io.BytesIO()
    wb.save(bio)
    return bio.getvalue()
