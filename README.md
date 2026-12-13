# Vayal AI (വയൽ AI)

**Your Intelligent Farming Companion** — A modular, provider-independent Malayalam, English & Manglish farming voice AI assistant powered by **Sarvam AI (STT & TTS)** and **Google Gemini Flash (LLM)**, served via **FastAPI** with a voice-first conversational web interface (`index.html`).

---

## Architecture Pipeline

```text
User Microphone (index.html)
    │  Push-to-Talk (POST /api/voice)
    ▼
Sarvam STT (Saaras) ──► Kerala Farming RAG ──► Gemini Flash (google-genai) ──► Sarvam TTS (Bulbul)
(ml / en / mixed)       (KB Context + Format)   (Multilingual + History)         (ml-IN / en-IN Audio)
```

Each service sits behind an abstract base class in `backend/app/services/`, allowing STT, LLM, TTS, and Knowledge/RAG providers to be swapped independently without changing routes or the frontend.

---

## Kerala Farming RAG & Farmer-Friendly Formats

- **Knowledge Base (`knowledge_base/kerala_farming_kb.json`)**: Bilingual (Malayalam + English) Kerala agriculture reference snippets covering monsoon seasons (ഇടവപ്പാതി / തുലാവർഷം), soil liming & organic care, paddy, coconut, banana, black pepper, vegetables, spices, rubber, and Krishi Bhavan / AIMS / crop insurance support.
- **Retriever (`backend/app/services/knowledge/kerala_farming.py`)**: Lightweight bilingual keyword/stem retriever (`LocalKeralaFarmingKnowledgeProvider`) implementing `KnowledgeProvider` ABC, including follow-up context fallback across recent turns.
- **Supporting Farmer Prompts (`GET /api/prompts`)**: Pre-built Malayalam and Manglish starter questions shown as suggestion chips when starting a new conversation.
- **Response Formats (`backend/app/prompts/farmer_prompts.py`)**:
  - `action_steps` *(default)*: 1-line summary + numbered practical steps + Krishi Bhavan safety reminder (no markdown symbols for clean TTS playback).
  - `quick_voice`: 2–3 short spoken sentences.
  - `problem_solution`: `പ്രശ്നം / കാരണം / പരിഹാരം / ശ്രദ്ധിക്കാൻ` (or English equivalents).
  - `crop_calendar`: Season timing, fertilizer/soil care, and field care.

---

## Project Structure

```text
Kerala/
├── backend/app/
│   ├── main.py                 # FastAPI app initialization, CORS, routes & UI serving
│   ├── config.py               # Centralized environment variable configuration
│   ├── pipeline.py             # Shared Voice & Chat orchestration with isolated errors
│   ├── routes/
│   │   ├── voice.py            # POST /api/voice + preserved POST /api/stt, POST /api/tts
│   │   ├── chat.py             # POST /api/chat, GET /api/prompts, DELETE /api/chat/{session_id}
│   │   └── health.py           # GET /api/health (readiness without exposing secrets)
│   ├── prompts/
│   │   └── farmer_prompts.py   # Supporting farmer prompts & response format builders
│   ├── data/
│   │   └── kerala_farming_kb.json # Curated Kerala agriculture knowledge snippets
│   ├── services/
│   │   ├── stt/                # STTProvider ABC + SarvamSTTProvider
│   │   ├── llm/                # LLMProvider ABC + GeminiLLMProvider
│   │   ├── tts/                # TTSProvider ABC + SarvamTTSProvider
│   │   └── knowledge/          # KnowledgeProvider ABC + LocalKeralaFarmingKnowledgeProvider
│   ├── conversation/
│   │   └── manager.py          # Session-isolated history + SessionStore extension point
│   └── utils/
│       ├── audio.py            # Audio MIME/size validation & TTS language routing
│       └── usage_logger.py     # Structured JSON usage & latency logger
├── app.py                      # Root launcher (`python app.py` / `uvicorn app:app`)
├── index.html                  # Voice-first conversational UI (Profile, Docs, Voice & Text Chat)
├── tests/
│   ├── test_voice_pipeline.py  # Unit & provider failure-isolation tests
│   └── live_e2e_verify.py      # Live end-to-end API verification script
├── Dockerfile                  # Container definition for Cloud Run / cloud hosting
├── requirements.txt            # Python dependencies
├── .env.example                # Environment template
└── .gitignore                  # Excludes .env, audio artifacts, and caches
```

---

## Setup & Installation

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:
```powershell
Copy-Item .env.example .env
```

Required variables:
- `SARVAM_API_KEY`: Your Sarvam AI API subscription key (used for STT & TTS).
- `GEMINI_API_KEY`: Your Google Gemini API key.
- `GEMINI_MODEL`: Supported Gemini Flash model ID (e.g., `gemini-3.5-flash-lite` or `gemini-3.8-flash`).

Optional settings (defaults shown in `.env.example`):
- `SARVAM_STT_MODEL` (`saaras:v3`), `SARVAM_STT_LANGUAGE_CODE` (`unknown` for auto Malayalam/English/mixed), `SARVAM_STT_MODE` (`transcribe`)
- `SARVAM_TTS_MODEL` (`bulbul:v3`), `SARVAM_TTS_SPEAKER` (`kavya`), `SARVAM_TTS_LANGUAGE_CODE` (`ml-IN`), `SARVAM_TTS_CODEC` (`mp3`)
- `GEMINI_TEMPERATURE` (`0.4`), `GEMINI_MAX_OUTPUT_TOKENS` (`600`)
- `MAX_HISTORY_TURNS` (`10`), `MAX_AUDIO_FILE_MB` (`15`), `API_TIMEOUT_SECONDS` (`30`)
- `KNOWLEDGE_ENABLED` (`true`), `KNOWLEDGE_TOP_K` (`3`), `DEFAULT_RESPONSE_FORMAT` (`action_steps`)
- `FRONTEND_ORIGIN` (comma-separated CORS origins, e.g. `http://localhost:8000,http://127.0.0.1:8000`)

---

## Running Locally

```powershell
python app.py
```
Then open **`http://localhost:8000`** in your browser.

---

## Farmer Profiles & Local Agricultural Document Repository

### 1. Farmer & Farm Profiles (SQLite)
- Click **👤 Farmer Profile** in the top header to create, edit, switch, or delete farmer profiles.
- Supports multiple **farms** per farmer (`acre`, `hectare`, `cent`, soil type, optional soil pH, irrigation, water source, organic/conventional/mixed) and multiple **crops** per farm (variety, area, planting date, growth stage, harvest period, notes).
- Stored persistently in SQLite (`backend/app/data/farmer_profiles.db`) across restarts and sessions.
- Profile context is automatically included for farming/farm-relevant questions without forcing farm details onto unrelated general questions.

### 2. Adding New Agricultural Documents (`knowledge_base/`)
Supported formats: **PDF**, **TXT**, **DOCX**, **CSV**, and **XLSX** (with optional Tesseract OCR fallback for scanned PDFs when `tesseract` is installed on PATH).

**Option A — Upload via UI / Admin API:**
1. Click **📚 Docs** in the top header (or call `POST /api/admin/documents/upload`).
2. Choose the category folder (`crops`, `disease_management`, `pest_management`, `soil`, `fertilizers`, `irrigation`, `organic_farming`, `government_schemes`, `crop_calendars`, `general_agriculture`), fill optional metadata (`title`, `source`, `crops`, `topics`), and upload.

**Option B — Drop Files Manually into Folders:**
1. Place files inside the matching subfolder under `knowledge_base/documents/<category>/`.
2. Call `POST /api/admin/documents/sync` (or click **🔄 Sync Folder Index** in the **📚 Docs** modal, or restart the server).
3. Both `knowledge_base/knowledge_index.json` and `knowledge_base/knowledge_index.txt` are automatically updated, duplicates are detected by SHA-256 hash, and deleted files are pruned.

---

## Testing

### 1. Unit & Failure-Isolation Tests (Offline)
Verifies audio validation, session isolation, history limits, CORS/UI serving, and independent failure handling (preserving `user_text` when Gemini fails and `assistant_text` when TTS fails):
```powershell
python -m unittest discover -s tests -v
```

### 2. Live End-to-End Verification
Tests live Sarvam STT, Gemini Flash, Sarvam TTS, Malayalam/English/mixed responses, and follow-up conversation memory:
```powershell
python tests/live_e2e_verify.py
```

---

## Cloud Deployment (Google Cloud Run)

Because this app serves `index.html` directly from FastAPI, you can deploy the entire full-stack application as a single **Google Cloud Run** service using the included `Dockerfile`:

```bash
gcloud run deploy vayal-ai \
  --source . \
  --platform managed \
  --region asia-south1 \
  --allow-unauthenticated \
  --set-env-vars "GEMINI_MODEL=gemini-3.5-flash-lite,SARVAM_STT_MODEL=saaras:v3,SARVAM_TTS_MODEL=bulbul:v3,FRONTEND_ORIGIN=https://your-service-url.run.app" \
  --set-secrets "SARVAM_API_KEY=SARVAM_API_KEY:latest,GEMINI_API_KEY=GEMINI_API_KEY:latest"
```

> **Note on Session Storage in Cloud Run**:
> `ConversationManager` currently uses `InMemorySessionStore`, which is ideal for a single-instance prototype (`--max-instances 1`). For multi-instance horizontal scaling, implement `SessionStore` in `backend/app/conversation/manager.py` backed by Redis or Cloud Firestore.
