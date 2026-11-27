# Contributing to Multimodal RAG Evidence Engine

Thank you for contributing to the **Multimodal Temporal Knowledge Graph RAG** project! We welcome improvements, bug fixes, documentation enhancements, and feature proposals.

---

## 1. Development Prerequisites

Ensure you have the following installed locally:

- **Python**: `3.11+`
- **Node.js**: `20.x+` (with `npm`)
- **Docker & Docker Compose**: For local PostgreSQL (pgvector) and Neo4j
- **System Binaries**:
  - `ffmpeg` (for video frame extraction and audio demuxing)
  - `tesseract-ocr` (for visual OCR bounding box extraction)

On macOS (via Homebrew):
```bash
brew install ffmpeg tesseract
```

On Ubuntu / Debian:
```bash
sudo apt-get update && sudo apt-get install -y ffmpeg tesseract-ocr
```

---

## 2. Local Setup Guide

### 2.1 Start Local Data Stores
```bash
docker compose up -d postgres neo4j
```

Confirm services are operational:
- PostgreSQL pgvector: `127.0.0.1:5432`
- Neo4j Browser: `http://127.0.0.1:7474` (Bolt: `bolt://127.0.0.1:7687`)

### 2.2 Configure Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Run database migrations
alembic upgrade head

# Start FastAPI server on port 8001
uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```

### 2.3 Configure Frontend
```bash
cd frontend
npm install

# Run TypeScript type check
npx tsc --noEmit

# Start Vite development server
npm run dev
```

---

## 3. Running Tests

### Backend Tests
```bash
cd backend
# Unit tests
pytest tests/test_config.py \
       tests/extraction/test_ocr.py \
       tests/retrieval/test_fusion_rerank.py \
       tests/retrieval/test_vector_query_normalization.py \
       tests/retrieval/test_graph_expansion.py \
       tests/linking/test_candidate_scoring.py \
       tests/linking/test_relationship_inference.py \
       tests/linking/test_entity_resolution.py \
       tests/linking/test_segmentation.py \
       tests/retrieval/test_answer_synthesis.py -v

# Full test suite (including integration tests with running Docker DBs)
pytest
```

### Frontend Tests
```bash
cd frontend
# Unit tests
npx vitest run

# Type check
npx tsc --noEmit

# Production build
npm run build
```

---

## 4. Code Standards & Commit Convention

We strictly follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

- `feat:` New user-facing feature or enhancement
- `fix:` Bug fix or error prevention
- `refactor:` Code change that neither fixes a bug nor adds a feature
- `docs:` Documentation improvements
- `ci:` Changes to CI/CD workflows and scripts
- `test:` Adding or updating tests

Examples:
- `feat(api): add export endpoint for chat sessions in JSON and Markdown formats`
- `fix(extraction): add robust OCR fallback handling and bounding box validation`
- `refactor(storage): add connection rollback safety and graceful engine disposal`

---

## 5. Submitting Pull Requests

1. Fork the repository and create your feature branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. Verify all tests pass locally and format code with Ruff / Prettier.
3. Commit your changes with clear conventional commit messages.
4. Push to your fork and submit a Pull Request to `main`.
