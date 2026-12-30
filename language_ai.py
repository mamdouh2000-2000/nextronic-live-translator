# -*- coding: utf-8 -*-
"""Edge Language Identification AI (38 Alphabet & N-Gram Features + Compiled Fast-Forest)
& Primitive Statistical Phrase-Alignment Translator (IBM Model-1 Educational Engine)."""
from __future__ import annotations

import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

import config as cfg

try:
    import joblib
except Exception:
    joblib = None

FEATURE_NAMES_38: list[str] = [
    # 0..7: Script & Alphabet Macro Ratios
    "ar_char_ratio", "latin_char_ratio", "mixed_script_score", "digit_ratio",
    "fr_accent_ratio", "de_special_ratio", "es_special_ratio", "tr_special_ratio",
    # 8..17: Arabic Alphabet & Dialectal Letter Signatures (10)
    "ar_alef", "ar_lam", "ar_meem", "ar_yaa", "ar_noon",
    "ar_taa", "ar_waw", "ar_sheen", "ar_jeem_gaf", "ar_marbuta_ha",
    # 18..27: English/Latin Core Alphabet Letter Signatures (10)
    "lat_e", "lat_t", "lat_a", "lat_o", "lat_i",
    "lat_n", "lat_s", "lat_r", "lat_h", "lat_u",
    # 28..34: Character N-Gram & Morphological Language Markers (7)
    "ngram_en_score", "ngram_fr_score", "ngram_de_score", "ngram_es_score",
    "ngram_tr_score", "ngram_msa_score", "ngram_egy_score",
    # 35..37: Structural Text Features (3)
    "avg_word_len", "vowel_ratio", "char_len_norm",
]

_AR_RANGE = re.compile(r"[\u0600-\u06FF]")
_LAT_RANGE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿğışİçöüĞİŞÇÖÜß]")

_EN_MARKERS = re.compile(r"\b(the|is|are|was|were|have|has|this|that|with|from|what|how|you|your|please|hello|thank|translate|system|today|project|good|morning|can|will|not)\b|th|ing|tion|wh")
_FR_MARKERS = re.compile(r"\b(le|la|les|des|est|sont|je|vous|nous|merci|bonjour|comment|pour|avec|dans|une|pas|mais|très|bien|oui)\b|qu|eau|eux|ment|ç|[éèêëàâùûîïœ]")
_DE_MARKERS = re.compile(r"\b(der|die|das|und|ich|ist|nicht|wie|bitte|danke|wir|sie|ein|eine|mit|für|auf|gut|hallo|haben|können|über)\b|sch|ch|ei|ie|tz|ck|[äöüß]")
_ES_MARKERS = re.compile(r"\b(el|la|los|las|que|como|cómo|gracias|hola|por|para|está|estoy|buenos|días|con|una|muy|bien|favor|donde|dónde)\b|ción|ll|rr|ñ|[áéíóúñ¿¡]")
_TR_MARKERS = re.compile(r"\b(ve|bir|bu|ne|nasıl|teşekkür|merhaba|evet|hayır|için|çok|güzel|ben|sen|biz|değil|lütfen|günaydın|tamam)\b|lar|ler|yor|mı|mi|mu|[ğışİçöü]")
_MSA_MARKERS = re.compile(r"\b(الذي|التي|هذا|هذه|نحن|سوف|إن|أن|لقد|يمكن|يجب|من|إلى|على|في|عن|مع|حول|بشكل|نموذج|الترجمة|الذكاء|الاصطناعي|مرحبا|شكرا|كيف|حالك|اليوم|النظام)\b|ال")
_EGY_MARKERS = re.compile(r"\b(عايز|عايزة|إزاي|ازاي|إيه|ايه|كده|كدا|مش|دي|ده|دول|بتاع|بتاعة|عشان|علشان|دلوقتي|أوي|اوي|طبعا|يعني|يا|عم|حبيبي|تمام|أهلا|عامل|ايه|فين|إمتى|لسه|خالص|برضه|كمان|هنا|هناك|يلا|ماشي)\b|مش|بتاع|عايز|كده")


def extract_language_features_38(text: str) -> np.ndarray:
    """Extract 38 normalized alphabet, character n-gram & script features from any utterance."""
    raw = (text or "").strip()
    if not raw:
        return np.zeros((1, 38), dtype=np.float32)

    low = raw.lower()
    n_total = max(1, len(raw))
    no_space = re.sub(r"\s+", "", low)
    n_chars = max(1, len(no_space))

    ar_chars = _AR_RANGE.findall(raw)
    lat_chars = _LAT_RANGE.findall(low)
    n_ar = len(ar_chars)
    n_lat = len(lat_chars)
    n_digits = sum(c.isdigit() for c in raw)

    ar_ratio = n_ar / n_chars
    lat_ratio = n_lat / n_chars
    # Peaks at 1.0 when text is ~50% Arabic and ~50% Latin (Code-Switching)
    mixed_score = min(ar_ratio, lat_ratio) * 2.0
    digit_ratio = n_digits / n_chars

    fr_spec = sum(low.count(c) for c in "éèêëàâçùûîïœ") / n_chars
    de_spec = sum(low.count(c) for c in "äöüß") / n_chars
    es_spec = sum(low.count(c) for c in "ñáíóú¿¡") / n_chars
    tr_spec = sum(low.count(c) for c in "ğışçöü") + raw.count("İ")
    tr_spec = tr_spec / n_chars

    # Arabic alphabet letter frequencies (normalized by Arabic count + 1)
    ar_den = max(1.0, float(n_ar))
    ar_alef = sum(raw.count(c) for c in "اأإآ") / ar_den
    ar_lam = raw.count("ل") / ar_den
    ar_meem = raw.count("م") / ar_den
    ar_yaa = (raw.count("ي") + raw.count("ى")) / ar_den
    ar_noon = raw.count("ن") / ar_den
    ar_taa = raw.count("ت") / ar_den
    ar_waw = (raw.count("و") + raw.count("ؤ")) / ar_den
    ar_sheen = raw.count("ش") / ar_den
    ar_jeem = (raw.count("ج") + raw.count("ق") + raw.count("ك")) / ar_den
    ar_marb = (raw.count("ة") + raw.count("ه")) / ar_den

    # Latin core alphabet frequencies (normalized by Latin count + 1)
    lat_den = max(1.0, float(n_lat))
    lat_e = low.count("e") / lat_den
    lat_t = low.count("t") / lat_den
    lat_a = low.count("a") / lat_den
    lat_o = low.count("o") / lat_den
    lat_i = low.count("i") / lat_den
    lat_n = low.count("n") / lat_den
    lat_s = low.count("s") / lat_den
    lat_r = low.count("r") / lat_den
    lat_h = low.count("h") / lat_den
    lat_u = low.count("u") / lat_den

    words = [w for w in re.split(r"\s+", low) if w]
    n_words = max(1.0, float(len(words)))

    ngram_en = min(1.0, len(_EN_MARKERS.findall(low)) / (n_words * 1.4))
    ngram_fr = min(1.0, len(_FR_MARKERS.findall(low)) / (n_words * 1.4))
    ngram_de = min(1.0, len(_DE_MARKERS.findall(low)) / (n_words * 1.4))
    ngram_es = min(1.0, len(_ES_MARKERS.findall(low)) / (n_words * 1.4))
    ngram_tr = min(1.0, len(_TR_MARKERS.findall(low)) / (n_words * 1.4))
    ngram_msa = min(1.0, len(_MSA_MARKERS.findall(raw)) / (n_words * 1.3))
    ngram_egy = min(1.0, len(_EGY_MARKERS.findall(raw)) / (n_words * 1.2))

    avg_word_len = min(1.0, (sum(len(w) for w in words) / n_words) / 12.0)
    vowels = sum(low.count(c) for c in "aeiouäöüéèêàáíóúıاويى")
    vowel_ratio = vowels / n_chars
    char_len_norm = min(1.0, n_total / 120.0)

    vec = np.array([[
        ar_ratio, lat_ratio, mixed_score, digit_ratio,
        fr_spec, de_spec, es_spec, tr_spec,
        ar_alef, ar_lam, ar_meem, ar_yaa, ar_noon,
        ar_taa, ar_waw, ar_sheen, ar_jeem, ar_marb,
        lat_e, lat_t, lat_a, lat_o, lat_i,
        lat_n, lat_s, lat_r, lat_h, lat_u,
        ngram_en, ngram_fr, ngram_de, ngram_es,
        ngram_tr, ngram_msa, ngram_egy,
        avg_word_len, vowel_ratio, char_len_norm,
    ]], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


# ==============================================================================
# Primitive Statistical Phrase-Alignment Translator (Educational IBM Model-1 Demo)
# ==============================================================================
_BILINGUAL_PHRASES_EN_AR: dict[str, tuple[str, float]] = {
    "good morning": ("صباح الخير", 0.98),
    "good evening": ("مساء الخير", 0.98),
    "how are you": ("كيف حالك", 0.97),
    "thank you": ("شكراً لك", 0.99),
    "thank you very much": ("شكراً جزيلاً", 0.99),
    "nice to meet you": ("تشرفت بمقابلتك", 0.96),
    "my name is": ("اسمي هو", 0.97),
    "i need help": ("أحتاج إلى مساعدة", 0.96),
    "where is the": ("أين يوجد", 0.94),
    "live translator": ("المترجم الفوري", 0.98),
    "artificial intelligence": ("الذكاء الاصطناعي", 0.99),
    "raspberry pi": ("راسبيري باي", 0.99),
    "speech translation": ("ترجمة الكلام", 0.97),
    "welcome to": ("مرحباً بكم في", 0.97),
    "hello": ("مرحباً", 0.99),
    "welcome": ("أهلاً وسهلاً", 0.97),
    "please": ("من فضلك", 0.98),
    "sorry": ("آسف", 0.97),
    "yes": ("نعم", 0.99),
    "no": ("لا", 0.99),
    "water": ("ماء", 0.98),
    "hospital": ("مستشفى", 0.98),
    "doctor": ("طبيب", 0.98),
    "airport": ("مطار", 0.98),
    "hotel": ("فندق", 0.98),
    "project": ("مشروع", 0.98),
    "system": ("نظام", 0.97),
    "language": ("لغة", 0.98),
    "arabic": ("العربية", 0.99),
    "english": ("الإنجليزية", 0.99),
    "voice": ("صوت", 0.97),
    "microphone": ("ميكروفون", 0.98),
    "speaker": ("سماعة", 0.97),
    "today": ("اليوم", 0.98),
    "tomorrow": ("غداً", 0.98),
    "friend": ("صديق", 0.97),
    "student": ("طالب", 0.97),
    "engineer": ("مهندس", 0.98),
    "translation": ("ترجمة", 0.98),
    "fast": ("سريع", 0.96),
    "smart": ("ذكي", 0.97),
    "real time": ("في الوقت الحقيقي", 0.96),
    "good": ("جيد", 0.95),
    "great": ("رائع", 0.96),
}

_BILINGUAL_PHRASES_AR_EN: dict[str, tuple[str, float]] = {
    "صباح الخير": ("Good morning", 0.98),
    "مساء الخير": ("Good evening", 0.98),
    "السلام عليكم": ("Peace be upon you", 0.99),
    "كيف حالك": ("How are you", 0.97),
    "عامل إيه": ("How are you doing", 0.96),
    "عامل ايه": ("How are you doing", 0.96),
    "شكراً جزيلاً": ("Thank you very much", 0.99),
    "شكرا جزيلا": ("Thank you very much", 0.99),
    "شكراً": ("Thank you", 0.99),
    "شكرا": ("Thank you", 0.99),
    "من فضلك": ("Please", 0.98),
    "لو سمحت": ("Excuse me / Please", 0.96),
    "مرحباً": ("Hello", 0.99),
    "مرحبا": ("Hello", 0.99),
    "أهلاً": ("Welcome", 0.98),
    "اهلا": ("Welcome", 0.98),
    "الذكاء الاصطناعي": ("Artificial Intelligence", 0.99),
    "المترجم الفوري": ("Live Translator", 0.98),
    "راسبيري باي": ("Raspberry Pi", 0.99),
    "أحتاج مساعدة": ("I need help", 0.96),
    "عايز مساعدة": ("I need help", 0.96),
    "اسمي": ("My name is", 0.97),
    "مشروع": ("project", 0.98),
    "نظام": ("system", 0.97),
    "ترجمة": ("translation", 0.98),
    "لغة": ("language", 0.98),
    "العربية": ("Arabic", 0.99),
    "الإنجليزية": ("English", 0.99),
    "صوت": ("voice", 0.97),
    "ميكروفون": ("microphone", 0.98),
    "سماعة": ("speaker", 0.97),
    "اليوم": ("today", 0.98),
    "غداً": ("tomorrow", 0.98),
    "بكرة": ("tomorrow", 0.95),
    "مستشفى": ("hospital", 0.98),
    "طبيب": ("doctor", 0.98),
    "مطار": ("airport", 0.98),
    "فندق": ("hotel", 0.98),
    "ماء": ("water", 0.98),
    "نعم": ("yes", 0.99),
    "أيوة": ("yes", 0.96),
    "لا": ("no", 0.99),
    "لأ": ("no", 0.96),
    "جيد": ("good", 0.95),
    "ممتاز": ("excellent", 0.97),
    "ذكي": ("smart", 0.97),
    "سريع": ("fast", 0.96),
    "عايز": ("want", 0.94),
    "أريد": ("want", 0.95),
    "هنا": ("here", 0.96),
    "هناك": ("there", 0.96),
}


def primitive_statistical_translate(text: str) -> dict[str, Any]:
    """Educational IBM Model-1 / Phrase-Table statistical baseline translator (AR <-> EN)."""
    t0 = time.perf_counter()
    clean = (text or "").strip()
    if not clean:
        return {"direction": "N/A", "output": "", "alignments": [], "coverage_pct": 0.0, "latency_ms": 0.0}

    ar_count = len(_AR_RANGE.findall(clean))
    lat_count = len(_LAT_RANGE.findall(clean))
    ar_to_en = ar_count >= lat_count
    table = _BILINGUAL_PHRASES_AR_EN if ar_to_en else _BILINGUAL_PHRASES_EN_AR
    direction = "AR -> EN (Statistical Phrase Table)" if ar_to_en else "EN -> AR (Statistical Phrase Table)"

    # Normalize & tokenize
    norm = re.sub(r"[^\w\s\u0600-\u06FF]", " ", clean.lower())
    tokens = [w for w in norm.split() if w]
    alignments: list[dict[str, Any]] = []
    out_parts: list[str] = []
    matched_tokens = 0
    i = 0
    while i < len(tokens):
        matched = False
        # Longest-phrase-first matching (3-gram -> 2-gram -> 1-gram)
        for span in (3, 2, 1):
            if i + span <= len(tokens):
                phrase = " ".join(tokens[i : i + span])
                if phrase in table:
                    tgt, prob = table[phrase]
                    out_parts.append(tgt)
                    alignments.append({"source": phrase, "target": tgt, "prob": prob, "ngram": span})
                    matched_tokens += span
                    i += span
                    matched = True
                    break
        if not matched:
            tok = tokens[i]
            out_parts.append(f"[{tok}]")
            alignments.append({"source": tok, "target": f"[{tok}]", "prob": 0.0, "ngram": 1})
            i += 1

    cov = round((matched_tokens / max(1, len(tokens))) * 100.0, 1)
    ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {
        "direction": direction,
        "output": " ".join(out_parts),
        "alignments": alignments,
        "coverage_pct": cov,
        "latency_ms": ms,
        "note": (
            "Demonstrates classical Statistical Phrase-Based MT (exact token alignment + probability lookup), "
            "highlighting why Gemini 3.8 Live neural end-to-end speech models achieve vastly superior fluency."
        ),
    }


class EdgeLanguageAI:
    """Sub-millisecond Raspberry Pi Edge Language & Script Classifier (Fast-Forest + RF fallback)."""

    def __init__(self) -> None:
        self.fast_predict_fn = None
        self.rf_model = None
        self.classes: list[str] = list(cfg.LANG_CLASSES)
        self.summary: dict[str, Any] = {}
        self.reload()

    def reload(self) -> bool:
        self.fast_predict_fn = None
        self.rf_model = None
        if cfg.METRICS_JSON_PATH.is_file():
            try:
                self.summary = json.loads(cfg.METRICS_JSON_PATH.read_text(encoding="utf-8"))
            except Exception:
                self.summary = {}
        if cfg.FAST_FOREST_PATH.is_file():
            try:
                spec = importlib.util.spec_from_file_location("fast_lang_forest", str(cfg.FAST_FOREST_PATH))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    self.fast_predict_fn = mod.fast_predict_proba
            except Exception:
                self.fast_predict_fn = None
        if joblib is not None and cfg.MODEL_PATH.is_file():
            try:
                obj = joblib.load(cfg.MODEL_PATH)
                self.rf_model = obj.get("model") if isinstance(obj, dict) else obj
                if isinstance(obj, dict) and obj.get("classes"):
                    self.classes = list(obj["classes"])
            except Exception:
                self.rf_model = None
        return bool(self.fast_predict_fn or self.rf_model)

    def predict(self, text: str) -> dict[str, Any]:
        feats = extract_language_features_38(text)
        vec = [float(v) for v in feats[0]]
        t0 = time.perf_counter()
        if self.fast_predict_fn is not None:
            probs = [float(x) for x in self.fast_predict_fn(tuple(vec))]
            engine = "Compiled Fast-Forest"
        elif self.rf_model is not None:
            probs = [float(x) for x in self.rf_model.predict_proba(feats)[0]]
            engine = "Scikit-Learn RF"
        else:
            probs = [1.0 / len(self.classes)] * len(self.classes)
            engine = "Fallback"
        inf_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        total = sum(probs) or 1.0
        probs = [p / total for p in probs]
        best_idx = int(np.argmax(probs))
        best_cls = self.classes[best_idx]
        conf_pct = round(probs[best_idx] * 100.0, 2)

        # Alphabet activation breakdown for UI visualization
        ar_top = {
            "ا/أ": round(vec[8] * 100, 1), "ل": round(vec[9] * 100, 1),
            "م": round(vec[10] * 100, 1), "ي": round(vec[11] * 100, 1),
            "ن": round(vec[12] * 100, 1), "ت": round(vec[13] * 100, 1),
            "و": round(vec[14] * 100, 1), "ش": round(vec[15] * 100, 1),
        }
        en_top = {
            "E": round(vec[18] * 100, 1), "T": round(vec[19] * 100, 1),
            "A": round(vec[20] * 100, 1), "O": round(vec[21] * 100, 1),
            "I": round(vec[22] * 100, 1), "N": round(vec[23] * 100, 1),
            "S": round(vec[24] * 100, 1), "R": round(vec[25] * 100, 1),
        }
        prob_map = {cls: round(p * 100.0, 2) for cls, p in zip(self.classes, probs)}
        return {
            "predicted_class": best_cls,
            "display_ar": cfg.LANG_CLASS_LABELS_AR.get(best_cls, best_cls),
            "confidence_pct": conf_pct,
            "inference_ms": inf_ms,
            "engine": engine,
            "probabilities": prob_map,
            "script_profile": {
                "arabic_pct": round(vec[0] * 100.0, 1),
                "latin_pct": round(vec[1] * 100.0, 1),
                "mixed_score_pct": round(vec[2] * 100.0, 1),
            },
            "alphabet_activations": {"arabic": ar_top, "latin": en_top},
            "primitive_mt": primitive_statistical_translate(text),
        }
