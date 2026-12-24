# HackFusion 4 — Agentic AI Grievance Redressal Ecosystem

An autonomous, proactive, multi-agent grievance redressal system built for **HackFusion 4 (SGGSIE&T, Nanded)**. It transforms traditional submit-and-wait civic portals into an intelligent redressal pipeline with multilingual voice/text intake (Marathi, Hindi, English), Vector RAG case memory, strict Policy & Safety gates, duplicate incident clustering, proactive SLA breach alerts, and mandatory `AI_SYSTEM` audit logging.

## Architecture & 6 Agentic Capabilities
1. **Conversational Intake (Multimodal & Multilingual):** Accepts messy Marathi, Hindi, and English text/audio, extracts structured fields (`category_id`, `taluka`, `locality`, `urgency`, `missing_details`), and enforces a **Citizen Confirmation Gate** before submission.
2. **Safety & Policy Gatekeeper:** Reads `grievance_category_master.csv` as the ground-truth source of truth. Hard-codes safety rules: **Sensitive cases are NEVER auto-closed**, and Identity-Hiding cases automatically redact PII.
3. **Case Memory (RAG):** Indexes the resolved cases from `mock_grievance_history.csv` in a lightweight **in-memory TF-IDF cosine-similarity index** (<5 MB RAM) to retrieve top-$k$ similar historical precedents as explainable supporting context. Newly resolved officer tickets are added to the index automatically.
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

### 2. Smoke Tests (offline, no API keys needed)
```bash
cd backend
python test_pipeline.py          # 4 demo scenarios + RAG + masking + draft API contract
python check_trace_privacy.py    # proves no PII reaches Langfuse spans
```

### 3. Frontend Setup
Open `frontend/index.html` directly in your browser (or serve via `npx serve frontend`).

## Mandatory Compliance & Observability
- **Audit Actor Logging:** Every AI step is logged to `/api/grievances/{id}` under `actor: "AI_SYSTEM"` with `model`, `confidence`, `timestamp`, and `reasoning`.
- **Public Observability Trace:** All 5 agent stages (`01_Conversational_Intake_Agent` to `05_Autonomous_Action_Dispatcher`) are instrumented with Langfuse `@observe`. Run `python run_demo_traces.py` from `backend/` to generate one public trace per demo scenario; each trace shows every agent stage, retrieved case IDs, confidence values and policy-gate outcomes. PII is masked before anything is sent to Langfuse.
- **Public trace links:** _(paste the links printed by `run_demo_traces.py` here)_
## Observability & Public Langfuse Traces
All agent pipeline stages (`00_Draft_Pipeline` through `05_Autonomous_Action_Dispatcher`) are traced with Langfuse `@observe` and PII-scrubbed prior to export.

- **Scenario 1 — Routine Auto-Resolve:** https://cloud.langfuse.com/project/cmy0zwz4p05dwad0jer5x0uod/traces/cd6d5995d00b038829e53cc77abb7816
- **Scenario 2 — Sensitive Human Review (`PROTECTED_IDENTITY`):** https://cloud.langfuse.com/project/cmy0zwz4p05dwad0jer5x0uod/traces/042a014263db2babe6264455cb0e4e83
- **Scenario 3 — Duplicate Cluster & SLA Escalation:** https://cloud.langfuse.com/project/cmy0zwz4p05dwad0jer5x0uod/traces/ce5b135d6118cbc7349574444d8949b7
- **Scenario 4 — Citizen Dispute Loop:** https://cloud.langfuse.com/project/cmy0zwz4p05dwad0jer5x0uod/traces/9fd60d98a002c5a92fd3b72af1427ecc
