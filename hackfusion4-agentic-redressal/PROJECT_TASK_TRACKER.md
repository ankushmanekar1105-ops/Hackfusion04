# HackFusion 4: Master Execution & Submission Task Tracker
Instructions: Mark each checkbox [x] as you complete and verify each requirement. Every item maps directly to the official Problem Statement and Evaluation Rubric.

## Phase 1: Repository, Environment & Observability Setup
- [x] 1.1 Repository Initialization: Create a clean Git repository with `/backend`, `/frontend`, `/data`, and `/docs` folders, plus `.env.example` (never commit real API keys).
- [x] 1.2 Data Pack Ingestion: Load official CSV schemas (`grievance_category_master.csv`, `mock_grievance_history.csv`, `department_directory.csv`) into `/data` with automatic ingestion on startup.
- [x] 1.3 Free AI API Configuration: Configure Google AI Studio (`gemini-3.8-flash`) with graceful offline fallback in `backend/app/agents.py` and `.env.example`.
- [x] 1.4 Mandatory Observability Setup: Instrument all 5 agent pipeline stages with Langfuse `@observe` decorators in `backend/app/agents.py`.
- [ ] 1.5 Public Trace Link Verification: Paste your personal Langfuse API keys into `.env`, run a test ticket, set the Langfuse project to **Public**, and verify the URL in an Incognito browser window.

## Phase 2: Mock Backend, Database & Vector Store
- [x] 2.1 Relational Schema & CSV Loader: Built FastAPI + SQLAlchemy backend (`backend/app/database.py`) that dynamically ingests the 3 CSVs on startup (compatible with unseen judging datasets).
- [x] 2.2 Mandatory `AI_SYSTEM` Audit Logger: Implemented immutable audit logging capturing `{ actor: "AI_SYSTEM", model, confidence, timestamp, reasoning }` for every agent action.
- [x] 2.3 Vector Store Indexing (RAG): Implemented an in-memory TF-IDF cosine-similarity index (`backend/app/rag_store.py`) over the resolved cases in `mock_grievance_history.csv` (metadata: `category_id`, `taluka`, `resolution_days`, `resolution_text`); officer-resolved tickets are added back via `index_resolved_ticket()`.
- [x] 2.4 Core REST Endpoints (`backend/app/main.py`):
  - [x] `POST /api/intake/draft` (processes text/voice into structured draft)
  - [x] `POST /api/grievances/confirm` (executes full multi-agent pipeline on confirmed draft)
  - [x] `GET /api/grievances` & `GET /api/grievances/{id}` (fetches ticket, cluster info, audit logs)
  - [x] `POST /api/grievances/{id}/dispute` (citizen dispute trigger that automatically reopens ticket)
  - [x] `GET /api/webhooks/logs` (inspects fired mock webhooks)

## Phase 3: The 6 Agentic Capabilities & Safety Guardrails
- [x] 3.1 Capability 01 — Multilingual & Multimodal Intake: Supports Marathi, Hindi, and English text + audio uploads; extracts Category, Description, Location, Urgency, and Missing Details; enforces Citizen Confirmation Gate.
- [x] 3.2 Capability 02 — Safety & Policy Gatekeeper: Enforces `grievance_category_master.csv` flags (`Sensitive`, `Identity-Hiding`) and `0.85` confidence threshold; hard-codes rule preventing auto-closure of sensitive cases; masks PII (`mask_pii`).
- [x] 3.3 Capability 03 — Case Memory (RAG): Retrieves top-$k$ similar historical cases and generates an explainable precedent rationale (supporting context only).
- [x] 3.4 Capability 04 — Duplicate Detection & Clustering: Clusters grievances using category + taluka + time window into a parent `incident_cluster_id` while preserving every citizen's individual tracking ID and notifications.
- [x] 3.5 Capability 05 — Predictive Intelligence: Calculates holistic priority (severity + urgency + affected population) and forecasts SLA breach risk against historical resolution durations; raises pre-emptive escalation alerts.
- [x] 3.6 Capability 06 — Real-World Action (Tool Use): Executes DB assignments using `department_directory.csv`, fires mock webhooks, and triggers simulated Email/WhatsApp notifications.
- [x] 3.7 Responsible AI Verification: Verified zero automated rejections, "Advisory Only" UI labels on AI outputs, and full explainability on every decision.

## Phase 4: Frontend UI (Citizen & Officer Views)
- [x] 4.1 Citizen Chat Portal (`frontend/index.html`):
  - [x] Multilingual interface (Marathi, Hindi, English) + voice recording button.
  - [x] Interactive Confirmation Card allowing citizen to review/edit extracted fields before submission.
  - [x] Ticket status tracker with Dispute Resolution button to automatically reopen closed/auto-resolved tickets.
- [x] 4.2 Officer / Admin Dashboard (`frontend/index.html`):
  - [x] Queue displaying AI summary, sentiment, confidence score, and "Advisory Only" labels.
  - [x] Policy Gate reason explaining why a case was auto-resolved or held for human review.
  - [x] Duplicate Incident Cluster badges & Proactive SLA Breach Escalation alert banners.

## Phase 5: End-to-End Testing & Official Submission Deliverables
- [x] 5.1 Scenario 1 Verification (Routine Auto-Resolve): Built-in one-click Marathi routine water sample ready for demo verification.
- [x] 5.2 Scenario 2 Verification (Sensitive Case Human Gate): Built-in one-click sensitive bribe report sample with PII redaction and mandatory `HUMAN_REVIEW` routing.
- [x] 5.3 Scenario 3 Verification (Duplicate Grouping & SLA Escalation): Built-in outbreak escalation & duplicate clustering logic ready for demo verification.
- [x] 5.4 Scenario 4 Verification (Citizen Dispute Loop): Implemented `⚠️ Dispute Resolution (Reopen)` button in Citizen Portal.
- [ ] 5.5 Official Deliverable 1 — GitHub Repository: Push this generated codebase to your public GitHub repository.
- [ ] 5.6 Official Deliverable 2 — Public Observability Link: Copy your public Langfuse dashboard URL after running your live demo.
- [ ] 5.7 Official Deliverable 3 — Demo Video (2 to 5 Minutes): Record a 3–4 minute screen walkthrough demonstrating Scenarios 1, 2, and 3 alongside the live Langfuse trace log.
* [x] 5.6 Official Deliverable 2 — Public Observability Link: Project `hackfusion4-grievance` (`cmy0zwz4p05dwad0jer5x0uod`) set to Public; verified traces load in Incognito:
  - Scenario 1 (Routine Auto-Resolve): https://cloud.langfuse.com/project/cmy0zwz4p05dwad0jer5x0uod/traces/cd6d5995d00b038829e53cc77abb7816
  - Scenario 2 (Sensitive Human Review): https://cloud.langfuse.com/project/cmy0zwz4p05dwad0jer5x0uod/traces/042a014263db2babe6264455cb0e4e83
  - Scenario 3 (Duplicate Cluster & SLA): https://cloud.langfuse.com/project/cmy0zwz4p05dwad0jer5x0uod/traces/ce5b135d6118cbc7349574444d8949b7
  - Scenario 4 (Citizen Dispute Loop): https://cloud.langfuse.com/project/cmy0zwz4p05dwad0jer5x0uod/traces/9fd60d98a002c5a92fd3b72af1427ecc
