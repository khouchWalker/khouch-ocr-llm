# Smart Receipt & Expense Assistant

A FastAPI-powered backend for scanning receipts, tracking expenses, and getting AI-driven financial insights — with OCR receipt parsing, Khmer voice-to-text input, automatic categorization, spending charts, PDF report generation, and an AI assistant for recommendations.

## ✨ Features

- **Receipt OCR** — Upload a photo of a receipt and extract line items, totals, and merchant info automatically.
- **Voice-to-Text (Khmer)** — Log expenses by voice using a fine-tuned `whisper-small-khmer-v2` (CTranslate2) model.
- **AI Assistant** — Ask natural-language questions about your spending, powered by an Ollama-backed LLM client.
- **Smart Categorization** — Automatic transaction categorization with a dedicated category service and API.
- **Spending Charts** — Generate category/expense breakdown charts (matplotlib) from transaction data.
- **PDF Reports** — Render Jinja2 HTML templates into downloadable PDF reports (Playwright).
- **Recommendations** — Personalized savings/budgeting recommendations based on transaction history.
- **PostgreSQL Storage** — Persistent storage via SQLAlchemy + asyncpg/psycopg2.

## 🧱 Tech Stack

| Layer          | Technology                                      |
|----------------|--------------------------------------------------|
| API Framework  | FastAPI, Starlette, Uvicorn                       |
| Database       | PostgreSQL (SQLAlchemy, asyncpg, psycopg2-binary) |
| Validation     | Pydantic v2, pydantic-settings                    |
| OCR            | Pillow / pillow-heif based image pipeline         |
| Speech-to-Text | faster-whisper (CTranslate2), Khmer fine-tuned model |
| AI Assistant   | OpenRouter API (Qwen 2.5 7B text, Qwen3-VL 32B vision) |
| PDF Generation | Playwright + Jinja2 HTML templates                |
| Charts         | Matplotlib                                        |
| Frontend Build | Tailwind CSS (CLI/Node), PostCSS pipeline          |
| Container      | Docker, docker-compose                            |
| Task Runner    | Justfile                                          |

## 📂 Project Structure

```
.
├── Dockerfile
├── Justfile
├── docker-compose.yml
├── requirements.txt
├── package.json / package-lock.json      # Tailwind CSS build
├── input.css                             # Tailwind entry point
├── fonts/
│   └── NotoSansKhmer.ttf                 # Khmer font for PDF reports
├── whisper-small-khmer-v2-ct2/           # CTranslate2 Whisper model (Khmer)
├── charts/                               # Generated chart images
├── generated_pdfs/                       # Generated PDF reports
├── uploads/                              # Uploaded receipt images
└── app/
    ├── main.py                           # FastAPI app entrypoint
    ├── db.py                             # Database session/engine
    ├── models.py                         # SQLAlchemy ORM models
    ├── crud.py                           # Database CRUD operations
    ├── core/
    │   ├── config.py                     # App settings
    │   ├── language.py                   # i18n / Khmer language helpers
    │   └── security.py                   # Auth/security utilities
    ├── api/
    │   ├── assistant_router.py           # AI assistant endpoints
    │   ├── category_router.py            # Category management endpoints
    │   ├── chart_service.py              # Chart generation endpoints
    │   ├── pdf.py                        # PDF report endpoints
    │   ├── receipt.py                    # Receipt upload/OCR endpoints
    │   ├── recommendation_router.py      # Spending recommendation endpoints
    │   └── voice_to_text.py              # Voice-to-text (Whisper) endpoints
    ├── services/
    │   ├── assistant_service.py
    │   ├── category_service.py
    │   ├── chart_service.py
    │   ├── ocr_service.py
    │   ├── ollama_client.py
    │   ├── pdf_service.py
    │   ├── recommendation_service.py
    │   ├── voice_service.py
    │   └── whisper_service.py
    ├── schemas/
    │   ├── assistant.py
    │   ├── common.py
    │   ├── financial.py
    │   ├── pdf_schema.py
    │   ├── product.py
    │   ├── receipt.py
    │   ├── recommendation.py
    │   └── transaction.py
    ├── static/css/
    │   └── output.css                    # Compiled Tailwind CSS
    ├── templates/
    │   └── report.html                   # PDF report template
    └── utils/
        └── image_helper.py
```

## ✅ Prerequisites

- Python 3.11+ (also compatible with 3.14 per included bytecode caches)
- Node.js + npm (for Tailwind CSS build)
- PostgreSQL database
- [`just`](https://github.com/casey/just) task runner (optional but recommended — see `Justfile`)
- Playwright browser binaries (for PDF generation)

## 🚀 Getting Started

### 1. Clone & install Python dependencies

```bash
git clone <your-repo-url>
cd <repo-folder>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install --with-deps chromium
```

### 2. Install frontend (Tailwind CSS) dependencies

```bash
npm install
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
DATABASE_URL=postgresql+asyncpg://<user>:<password>@localhost:5432/<db_name>
OPENROUTER_API_KEY=sk-or-v1-...
WHISPER_MODEL_PATH=./whisper-small-khmer-v2-ct2
SECRET_KEY=change-me
```

> Adjust variable names to match what's read in `app/core/config.py`.

### 4. Download the AI models

This project relies on two local/self-hosted models that are **not** committed to git (they're too large) — you need to fetch them before first run.

**a) Khmer Whisper speech-to-text model**

The app expects a CTranslate2-converted Whisper model at `./whisper-small-khmer-v2-ct2/` (containing `config.json`, `model.bin`, `vocabulary.json`). Download it from Hugging Face:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download <your-org>/whisper-small-khmer-v2-ct2 \
  --local-dir ./whisper-small-khmer-v2-ct2
```

> Replace `<your-org>/whisper-small-khmer-v2-ct2` with the actual Hugging Face repo ID this model was published to. If you converted it yourself from a PyTorch checkpoint, use `ct2-transformers-converter` to produce this folder instead.

**b) OpenRouter API access (AI assistant)**

The assistant service (`app/services/ollama_client.py` — despite the filename, it now talks to [OpenRouter](https://openrouter.ai), not local Ollama) uses two hosted models:

- `qwen/qwen3-vl-32b-instruct` — vision model (e.g., receipt image understanding)
- `qwen/qwen-2.5-7b-instruct` — text model (e.g., assistant chat, recommendations)

No local model download is needed for this part — just an API key:

1. Create an account at [openrouter.ai](https://openrouter.ai) and generate an API key.
2. Add it to your `.env`:

```env
OPENROUTER_API_KEY=sk-or-v1-...
```

The client raises a `RuntimeError` on startup if `OPENROUTER_API_KEY` is not set, so this is required, not optional.

### 5. Build Tailwind CSS

```bash
npx @tailwindcss/cli -i ./input.css -o ./app/static/css/output.css --watch
```

### 6. Run database migrations / initialize tables

Ensure your PostgreSQL instance is running and reachable via `DATABASE_URL`, then let SQLAlchemy create tables on startup (or run your migration tool of choice).

### 7. Run the app

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Or via `just` (if a matching recipe is defined in the `Justfile`):

```bash
just dev
```

The API will be available at **http://localhost:8000**, with interactive docs at **http://localhost:8000/docs**.

## 🐳 Running with Docker

```bash
docker-compose up --build
```

This builds the app from the `Dockerfile` and starts all services defined in `docker-compose.yml` (e.g., API + PostgreSQL).

## 📡 API Overview

| Router                     | Purpose                                      |
|-----------------------------|-----------------------------------------------|
| `api/receipt.py`            | Upload receipt images, run OCR extraction     |
| `api/voice_to_text.py`      | Transcribe Khmer voice notes into text        |
| `api/category_router.py`    | Manage & auto-assign transaction categories   |
| `api/recommendation_router.py` | Get personalized budgeting recommendations |
| `api/assistant_router.py`   | Chat with the AI financial assistant          |
| `api/pdf.py`                | Generate & download PDF expense reports       |
| `api/chart_service.py`      | Generate spending/category charts             |

Full request/response schemas are defined under `app/schemas/`. See `/docs` for the live interactive API reference once the server is running.

## 🖨️ PDF Reports

PDF reports are rendered from `app/templates/report.html` using Jinja2 and converted to PDF with Playwright. Output files are written to `generated_pdfs/`, and the `NotoSansKhmer.ttf` font is bundled under `fonts/` to correctly render Khmer text.

## 🎙️ Voice-to-Text

Voice notes are transcribed using a locally hosted, CTranslate2-optimized Whisper model fine-tuned for Khmer (`whisper-small-khmer-v2-ct2/`), served via `faster-whisper` for low-latency inference without external API calls.

## 🗂️ Uploads & Generated Assets

- `uploads/` — raw uploaded receipt images
- `charts/` — generated chart images (e.g., `category_expense.png`)
- `generated_pdfs/` — generated PDF reports

These directories are runtime artifacts and can be safely cleared; consider adding them to `.gitignore` if not already excluded.

## 🧪 Development Notes

- Compiled `__pycache__` directories are safe to delete; they're regenerated automatically.
- `app/_temp_report.html` is a scratch file used during PDF report generation/debugging.

## 📄 License

Add your license of choice here (e.g., MIT, Apache-2.0).