# HackFusion 4 — Agentic AI Grievance Redressal Ecosystem

An autonomous, proactive, multi-agent grievance redressal system built for **HackFusion 4 (SGGSIE&T, Nanded)**. It transforms traditional submit-and-wait civic portals into an intelligent redressal pipeline with multilingual voice/text intake (Marathi, Hindi, English), Vector RAG case memory, strict Policy & Safety gates, duplicate incident clustering, proactive SLA breach alerts, and mandatory `AI_SYSTEM` audit logging.

## Architecture & 6 Agentic Capabilities
1. **Conversational Intake (Multimodal & Multilingual):** Accepts messy Marathi, Hindi, and English text/audio, extracts structured fields (`category_id`, `taluka`, `locality`, `urgency`, `missing_details`), and enforces a **Citizen Confirmation Gate** before submission.
2. **Safety & Policy Gatekeeper:** Reads `grievance_category_master.csv` as the ground-truth source of truth. Hard-codes safety rules: **Sensitive cases are NEVER auto-closed**, and Identity-Hiding cases automatically redact PII.
3. **Case Memory (RAG):** Embeds `mock_grievance_history.csv` into **ChromaDB** to retrieve top-$k$ similar historical precedents as explainable supporting context.
4. **Duplicate Detection & Grouping (Zero Silent Drops):** Groups related complaints by semantic similarity + taluka + time window under a shared `incident_cluster_id` while preserving every citizen's individual tracking reference and status updates.
5. **Predictive Intelligence:** Computes holistic priority scores (Severity + Urgency + Affected Population) and predicts SLA breaches by comparing historical resolution durations against configured department SLAs.
6. **Real-World Action (Tool Use):** Assigns responsible departments from `department_directory.csv`, fires mock webhooks, and dispatches simulated Email/WhatsApp updates.

## Quickstart Setup

### 1. Backend Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
cp ../.env.example ../.env
# Add your GEMINI_API_KEY and LANGFUSE keys to .env
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend Setup
Open `frontend/index.html` directly in your browser (or serve via `npx serve frontend`).

## Mandatory Compliance & Observability
- **Audit Actor Logging:** Every AI step is logged to `/api/grievances/{id}` under `actor: "AI_SYSTEM"` with `model`, `confidence`, `timestamp`, and `reasoning`.
- **Public Observability Trace:** Instrumented with `@observe` decorators for **Langfuse** (`https://cloud.langfuse.com`). Set your Langfuse project visibility to **Public** before submitting.
