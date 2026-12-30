<h1 align="center">🌐 AI Multilingual Indian Language Translator</h1>

<p align="center">
  <b>Neural machine translation across English and 9 major Indian languages using AI4Bharat IndicTrans2 — with speech-to-speech translation and SacreBLEU evaluation.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
</p>

---

## 📌 Overview

A deep-learning neural machine translation system built on real pretrained Transformer models from **AI4Bharat IndicTrans2**. It translates between English and 9 major scheduled Indian languages with script-aware tokenization, entity-preserving normalization, and standard SacreBLEU metric evaluation — no hardcoded mappings or Google Translate wrappers.

## 🌟 Key Highlights

- **Genuine neural machine translation** — Real sequence-to-sequence Transformer models (`en-indic-200M`, `indic-en-200M`, `indic-indic-320M` distilled checkpoints from AI4Bharat / IIT Madras).
- **Speech-to-speech pipeline** — User speech → faster-whisper ASR (microphone & audio upload) → IndicTrans2 translation → multilingual TTS with audio playback and MP3 download, plus an editable transcription buffer.
- **Dynamic model routing** — Automatically picks the right model pair (English→Indic, Indic→English, or Indic→Indic), with identity pass-through for same-language requests.
- **Advanced preprocessing** — `IndicProcessor` for Brahmi script transliteration, Indic numeral normalization, and entity protection (URLs, emails, and numbers preserved via placeholders).
- **Objective evaluation** — Real **BLEU** and **chrF++** scores computed with **SacreBLEU**, including a 7-pair benchmark suite.
- **Streamlit dashboard** — Multi-page interface: translator workspace, voice conversation, benchmarks, translation history with CSV export, and system settings.

## 📚 Supported Languages

English, Hindi, Gujarati, Marathi, Tamil, Telugu, Bengali, Punjabi, Kannada, and Malayalam — each with its native script and IndicTrans2 FLORES code (e.g. `hin_Deva`, `tam_Taml`).

## 🏗️ Pretrained Models

| Direction | Hugging Face Model ID | Parameters |
|---|---|---|
| English → Indic | `ai4bharat/indictrans2-en-indic-dist-200M` | ~200M |
| Indic → English | `ai4bharat/indictrans2-indic-en-dist-200M` | ~200M |
| Indic → Indic | `ai4bharat/indictrans2-indic-indic-dist-320M` | ~320M |

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Deep learning | PyTorch, Hugging Face Transformers |
| NLP | IndicTrans2, IndicTransToolkit, SentencePiece, indic-nlp-library |
| Speech | faster-whisper (ASR), gTTS (TTS) |
| Evaluation | SacreBLEU |
| UI | Streamlit |

## 📂 Project Structure

```
ai-multilingual-indian-translator-/
├── app.py                    # Main Streamlit dashboard
├── model_engine/             # Translation, speech recognition & TTS engines
│   ├── config.py             # Language mappings, FLORES codes, model IDs
│   ├── translator.py         # Seq2Seq inference, caching, device management
│   ├── speech_recognition.py # faster-whisper ASR
│   └── text_to_speech.py     # Multilingual TTS
├── IndicTransToolkit_src/    # AI4Bharat preprocessing toolkit
├── evaluation/               # SacreBLEU evaluator + benchmark suite & results
├── tests/                    # Unit tests (routing, preprocessing, engine, speech)
├── docs/architecture.md      # Model architecture documentation
└── requirements.txt          # Python dependencies
```

## 📊 Benchmark Results

All 7 benchmark pairs were executed locally with the actual IndicTrans2 distilled models and evaluated with SacreBLEU (full results in `evaluation/benchmark_results.json`):

| Language Pair | BLEU | chrF++ | Latency |
|---|---:|---:|---:|
| English → Hindi | 72.46 | 93.30 | 4.13s |
| Hindi → English | 100.00 | 100.00 | 0.82s |
| English → Gujarati | 100.00 | 100.00 | 1.04s |
| English → Marathi | 10.60 | 49.74 | 1.22s |
| Hindi → Gujarati | 63.40 | 73.03 | 1.15s |
| Marathi → English | 14.26 | 61.21 | 0.55s |
| Tamil → Hindi | 70.71 | 80.63 | 0.84s |

> In morphologically rich Indian languages, word-level BLEU can be lower when synonyms or different case inflections are chosen; chrF++ captures subword/character-level accuracy and correlates better with human translation quality.

## ▶️ How to Run

**Prerequisites:** Python 3.11, minimum 8 GB RAM (16 GB optimal for the 320M model). The AI4Bharat models are gated on Hugging Face — accept the terms for the three model repos above and create a free Read access token, then paste it into the app sidebar or set it as the `HF_TOKEN` environment variable.

```bash
git clone https://github.com/ashish412004/ai-multilingual-indian-translator-.git
cd ai-multilingual-indian-translator-

python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

**Run the tests:**

```bash
python -m unittest discover tests
```

## 📜 Academic Attribution

- Gala et al., *"IndicTrans2: Towards High-Quality and Accessible Machine Translation Models for all 22 Scheduled Indian Languages"*, AI4Bharat, 2023.
- Matt Post, *"A Call for Clarity in Reporting BLEU Scores"*, ACL 2018 (SacreBLEU).

## 👨‍💻 Author

**Ashish Shukla** — Final-year B.Tech CSE (Specialization in Big Data Analytics) @ SRM Institute of Science and Technology, Chennai

- GitHub: [@ashish412004](https://github.com/ashish412004)
- Email: hhshukla241099@gmail.com
