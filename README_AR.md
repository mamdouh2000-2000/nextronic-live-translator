# NEXTRONIC LIVE TRANSLATOR v3 — Raspberry Pi Edition

نظام الترجمة الصوتية الفورية ثنائي الاتجاه على **Raspberry Pi** بواجهة مستوحاة من **Eco Classify AI**، يجمع بين:
- **Gemini 3.8 Live** للترجمة الصوتية الفورية ثنائية الاتجاه (`16 kHz` إدخال / `24 kHz` إخراج) مع حماية الصدى (`Half-Duplex Echo Guard`).
- **الحفاظ الكامل على أجهزة الصوت الافتراضية على الراسبيري باي (PipeWire / Bluetooth):** لا يغيّر المايك أو سماعة البلوتوث الافتراضية إلا لو اخترت جهازاً يدوياً من تبويب `03 Audio & Hardware Lab`.
- **موديل ذكاء اصطناعي محلي مُدرّب مسبقاً (Edge Language & Alphabet AI):** مُدرّب على **60,000 جملة** عبر **8 لغات ولهجات** (`Arabic_MSA`, `Arabic_Egyptian`, `English`, `French`, `German`, `Spanish`, `Turkish`, `Code_Switched_AR_EN`) بـ **38 ميزة** للحروف الأبجدية والـ Character N-Grams، ومُترجم إلى كود بايثون نقي (`models/fast_lang_forest.py`) بزمن استدلال **0.069 ms** ودقة **99.05%** + **8 جرافات** ومصفوفات الالتباس (`Confusion Matrices`) + محرك ترجمة إحصائي بدائي (**IBM Model-1 Phrase Alignment**) لشرح أساسيات الترجمة للجنة التحكيم.
- **مسرّع C++17 للـ Audio DSP (`dsp_accel.cpp`):** لحساب طيف الصوت `16-Band Goertzel Spectrum` وتشغيل جهاز الترجمة المتحرك وموجات الصوت في الواجهة بـ 60 إطار/ثانية (مع بديل NumPy تلقائي).
- **شات بوت ذكي أسفل المنصة** (Gemini + بديل أوفلاين) لتلخيص المحادثة واستخراج الكلمات وترجمة النصوص.
- **أرشيف SQLite WAL + تصدير Excel من 5 شيتات + ربط Telegram Bot** لإرسال نص المحادثة وملف الإكسيل بضغطة زر.
- **مزامنة سحابية 24/7 عبر Cloudflare Tunnel + GitHub Pages** (`tunnel.json` و `snapshot.json`).

## التشغيل السريع على Raspberry Pi
```bash
git clone https://github.com/mamdouh2000-2000/nextronic-live-translator.git
cd nextronic-live-translator
bash install_pi.sh
bash run_pi.sh
```
*(تأكد من وجود ملف `.env` بمفاتيح `GEMINI_API_KEY` و `GITHUB_TOKEN` و `GITHUB_REPO` على الراسبيري باي).*
