# 🇮🇳 Sahayak AI — Voice-First Government Scheme Navigator

> *A person speaks in their own language about their situation, and Sahayak AI listens, finds every government scheme they may qualify for, and explains it back to them in voice, in their own language, with clear next steps.*

---

## 🎯 Problem

India has hundreds of government welfare schemes, but the people who need them most — rural and semi-urban citizens with low English literacy — often can't access information about them. Existing portals are text-heavy, English-first, and assume confidence with web forms.

**Sahayak AI** bridges this gap with a voice-first, regional-language AI system that uses RAG (Retrieval-Augmented Generation) over real government scheme documents.

---

## 🏗️ Architecture

```
User Query (text / voice / WhatsApp)
    │
    ├── Voice? ──→  Groq Whisper STT  ──→  text
    │
    ▼
┌──────────────────────┐
│  NumPy Vector Store   │ ← 32 schemes · 128 chunks
│  (Cosine similarity)  │   paraphrase-multilingual-MiniLM
└────────┬─────────────┘
         │  Top-K chunks
         ▼
┌──────────────────────┐
│  Groq · Llama 3.3    │ ← Language-aware system prompt
│  Answer Generation    │   + retrieved scheme context
└────────┬─────────────┘
         │
         ▼
   Multilingual answer (13 languages)
   with scheme names, eligibility,
   documents, next steps, helplines
         │
         ├── Web ──→  Browser TTS
         ├── API ──→  JSON / MP3 audio
         └── WhatsApp ──→  TwiML reply
```

---

## 🚀 Quick Start

### 1. Clone and setup

```bash
cd sahayak-ai
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 2. Configure environment

```bash
copy .env.example .env
# Edit .env and add your GROQ_API_KEY (get one free at console.groq.com)
# For WhatsApp, optionally add your Twilio credentials (see below)
```

### 3. Ingest scheme data

```bash
python -m app.rag.ingest
```

### 4. Run the server

```bash
python -m app.main
# or: uvicorn app.main:app --reload
```

### 5. Test it

```bash
# Health check
curl http://localhost:8000/health

# Ask a question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "I am a farmer whose crop failed due to rain, what help can I get?"}'
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

---

## 📁 Project Structure

```
sahayak-ai/
├── app/
│   ├── main.py                  # FastAPI entry point
│   ├── config.py                # Environment & settings
│   ├── routers/
│   │   ├── chat.py              # /chat endpoint
│   │   ├── voice.py             # /voice speech in/out endpoints
│   │   └── whatsapp.py          # /webhook/whatsapp (Twilio)
│   ├── services/
│   │   ├── retrieval.py         # vector search
│   │   ├── transcription.py     # speech-to-text (Groq Whisper)
│   │   ├── speech_synthesis.py  # text-to-speech (gTTS)
│   │   └── answer_generation.py # Groq LLM integration
│   ├── rag/
│   │   ├── chunking.py          # Document splitting logic
│   │   └── ingest.py            # Embedding & storage script
│   ├── models/
│   │   └── schemas.py           # Pydantic models
│   └── data/
│       ├── schemes_raw/         # Original PDFs/text
│       └── schemes_processed/   # Cleaned JSON files
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

---

## 📊 Build Phases

| Phase | Status | Description |
|-------|--------|-------------|
| **Phase 0** | ✅ Done | Project scaffold, data collection |
| **Phase 1** | ✅ Done | Text-only RAG core (custom NumPy vector store) |
| **Phase 2** | ✅ Done | Voice input/output (Groq Whisper + gTTS) |
| **Phase 3** | ✅ Done | Regional language support (13 Indian languages) |
| **Phase 4** | ✅ Done | WhatsApp integration (Twilio webhook) |
| **Phase 5** | ✅ Done | Polish, expand to 32 schemes, deployment config |

### 📋 32 Government Schemes Covered

| Category | Schemes |
|----------|---------|
| 🌾 Agriculture | PM-KISAN, PM Fasal Bima, Kisan Credit Card, Soil Health Card |
| 💼 Employment | MGNREGA, PMKVY Skill India, PMRPY, DAY-NRLM |
| 🏠 Housing | PMAY-Gramin, PMAY-Urban, Swachh Bharat (toilet) |
| 💰 Entrepreneurship | Mudra Yojana, Stand-Up India, Startup India, PM SVANidhi, PM Vishwakarma |
| 🏥 Health | Ayushman Bharat, PMMVY (maternity) |
| 🛡️ Insurance | PMJJBY (life), PMSBY (accident) |
| 👴 Pension | Atal Pension, IGNOAPS (old age), IGNWPS (widow), IGNDPS (disability), NPS Traders |
| 🎓 Education | PM Scholarship, SC Post-Matric Scholarship, Sukanya Samriddhi |
| 🍚 Food Security | PMGKAY (free ration) |
| 🏦 Financial Inclusion | Jan Dhan, Ujjwala Yojana |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | Groq API (Llama 3.3 70B) |
| Speech-to-text | Groq Whisper |
| Text-to-speech | gTTS (Google Text-to-Speech) |
| Vector store | Local persistent store (sentence-transformers embeddings) |
| Embeddings | sentence-transformers (multilingual MiniLM) |
| Messaging | Twilio WhatsApp (free sandbox) |
| Backend | Python + FastAPI |
| Containerization | Docker |

---

## 💬 WhatsApp Setup (Phase 4)

Sahayak AI answers WhatsApp messages through Twilio's **free** WhatsApp Sandbox — no paid account needed.

1. **Expose your local server** so Twilio can reach it:

   ```bash
   ngrok http 8000
   ```

2. **Configure the sandbox** in the [Twilio Console](https://console.twilio.com/) → *Messaging → Try it out → WhatsApp Sandbox*. Set the **"When a message comes in"** webhook to:

   ```
   https://<your-ngrok-subdomain>.ngrok.io/webhook/whatsapp
   ```

   (HTTP POST)

3. **Join the sandbox** from your phone by sending the join code (e.g. `join <two-words>`) to the sandbox number shown in the console.

4. **Message it** — describe your situation in English, Hindi, or a regional language and Sahayak replies with matching schemes.

### Securing the webhook (production)

By default the webhook accepts any request so local testing stays simple. To reject forged requests, set in `.env`:

```bash
TWILIO_AUTH_TOKEN=your_twilio_auth_token
TWILIO_VALIDATE_SIGNATURE=true
PUBLIC_BASE_URL=https://<your-public-host>
```

When enabled, incoming requests are verified against the `X-Twilio-Signature` header and rejected with **403** if they don't match.

---

## 🚢 Deployment (Phase 5)

The app ships as a self-contained Docker image. The embedding model **and** the
prebuilt vector store are baked in at build time, so the container starts fast
with no runtime downloads and no ingestion step.

### Option A — Docker Compose (recommended)

```bash
copy .env.example .env      # then fill in GROQ_API_KEY (+ Twilio vars if used)
docker compose up --build
```

The app is served at **http://localhost:8000/** and Compose runs the built-in
health check against `/health`.

### Option B — Plain Docker

```bash
# Build (bakes in the model + vector store)
docker build -t sahayak-ai .

# Run (inject secrets at runtime — never baked into the image)
docker run -p 8000:8000 --env-file .env sahayak-ai
```

### Option C — Render (managed, free tier)

A [`render.yaml`](./render.yaml) Blueprint is included.

1. Push this repo to GitHub.
2. Render Dashboard → **New → Blueprint** → select the repo. Render reads
   `render.yaml`, builds the Dockerfile, and creates the web service.
3. In the service's **Environment** tab, set the secret values (`sync: false` in
   the blueprint): `GROQ_API_KEY`, and — if using WhatsApp — the `TWILIO_*`
   vars. Render injects `PORT`; the container already binds to it.
4. After the first deploy, copy the assigned `https://<name>.onrender.com` URL
   into `PUBLIC_BASE_URL` (needed only for WhatsApp signature validation), and
   point your Twilio webhook at `.../webhook/whatsapp`.

> ⚠️ **Free-tier RAM (512 MB).** The service boots and `/health` stays green in
> 512 MB, but the multilingual embedding model loads on the **first query** and
> peaks around **800 MB–1 GB** — which will OOM-crash the free instance on that
> first real request. To run this on Render, either:
> - **Upgrade** the instance to one with ≥ 1 GB RAM (paid), **or**
> - **Swap to a smaller embedding model** (e.g. `paraphrase-multilingual-MiniLM-L6`
>   or a distilled model) and re-run `python -m app.rag.ingest` to rebuild the
>   vector store — this fits the free tier at a small quality cost.
>
> If you want a *genuinely free* host that fits the current model unchanged,
> **Hugging Face Spaces** (Docker SDK, 16 GB free CPU tier) is the better fit —
> ask and I'll add that config too.
>
> Note: free Render web services also **spin down after ~15 min idle**, so the
> first request after idle pays a cold-start (model reload) penalty.

### Notes

- **Image build** installs the **CPU-only** PyTorch wheel to avoid the multi-GB
  CUDA build. First build downloads the model (~470 MB) and is slow; subsequent
  builds are cached.
- **Port**: the container binds to `$PORT` when the host provides one (Render),
  otherwise `8000` (local / Compose).
- **Secrets** are provided at runtime via `--env-file` / Compose `env_file` and
  are excluded from the image by `.dockerignore` — the baked-in `.env` is never
  copied.
- **Non-root**: the container runs as an unprivileged `sahayak` user.
- **Health check**: `HEALTHCHECK` polls `/health`; `docker ps` shows `healthy`
  once the app is up (after a ~40s start period).
- **Regenerate the vector store** (only if you change scheme data) before
  building: `python -m app.rag.ingest`.

---

## 📝 License

MIT — Built by **Koushal Kishor Ray** as an AI Engineer portfolio project.

---

## ⭐ Key Technical Highlights

- **Custom Vector Store**: Built from scratch using NumPy — no ChromaDB/FAISS dependency, ensuring Python 3.14 compatibility and portability
- **Zero-Cost Stack**: Groq API (free), gTTS (free), browser Web Speech API (free) — no paid services
- **Multilingual RAG**: Single embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) handles queries in 13+ Indian languages
- **Language-Aware Generation**: LLM dynamically responds in the user's detected language while preserving official scheme names
- **Three Delivery Channels**: Web demo, REST API, and WhatsApp — all from the same RAG pipeline
