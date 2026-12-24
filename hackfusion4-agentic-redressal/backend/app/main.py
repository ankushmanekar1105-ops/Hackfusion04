import os
import uuid
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

# Langfuse observability (v5.x SDK)
try:
    from langfuse import Langfuse
    from langfuse import observe as langfuse_observe
    from langfuse import get_client as _get_langfuse_client
    LANGFUSE_AVAILABLE = True
except Exception:
    Langfuse = None
    langfuse_observe = None
    _get_langfuse_client = None
    LANGFUSE_AVAILABLE = False

langfuse_client: Optional[Langfuse] = None

from app.database import (
    init_db_and_load_csvs, get_db, CategoryMaster, DepartmentDirectory,
    GrievanceTicket, AuditLog, WebhookLog
)
from app.rag_store import index_historical_grievances, index_resolved_ticket
from app.agents import (
    run_intake_agent, run_rag_agent, run_duplicate_clustering_agent,
    run_policy_and_predictive_gate, run_action_dispatcher, mask_pii, log_ai_action,
    run_draft_pipeline
)

app = FastAPI(title="HackFusion 4 - Agentic Grievance Redressal API", version="1.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def langfuse_trace_middleware(request: Request, call_next):
    """Create a Langfuse trace per API request and link agent spans to it."""
    if request.method == "OPTIONS" or not LANGFUSE_AVAILABLE or not langfuse_client:
        return await call_next(request)

    user_id = None
    user_role = None
    auth_header = request.headers.get("authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        user = ACTIVE_SESSIONS.get(token)
        if user:
            user_id = user.get("identifier")
            user_role = user.get("role")

    method = request.method
    path = request.url.path
    base_metadata = {
        "method": method,
        "path": path,
        "role": user_role or "guest",
        "system": "HackFusion 4 Agentic Redressal",
    }

    try:
        with langfuse_client.start_as_current_observation(
            as_type="span",
            name=f"{method} {path}",
            metadata=base_metadata,
        ) as span:
            if hasattr(span, "update_trace"):
                span.update_trace(
                    name=f"{method} {path}",
                    user_id=user_id,
                    session_id=user_id or "anonymous",
                    metadata=base_metadata,
                    tags=["hackfusion4", "grievance-redressal", user_role or "guest"],
                )

            response = await call_next(request)

            try:
                if hasattr(span, "update"):
                    span.update(
                        metadata={
                            **base_metadata,
                            "status_code": response.status_code,
                        }
                    )
                langfuse_client.flush()
            except Exception:
                pass

            return response
    except Exception as trace_err:
        print(f"[LANGFUSE MIDDLEWARE WARNING]: {trace_err}")
        return await call_next(request)


ACTIVE_SESSIONS = {}

def _get_auth_csv_path() -> str:
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    auth_path = os.path.join(data_dir, "users_auth.csv")
    if not os.path.exists(auth_path):
        df = pd.DataFrame([
            {"role": "CITIZEN", "mobile_number": "9876543210", "email": "", "name": "Rahul Patil", "secret": "1234", "taluka": "Nanded"},
            {"role": "CITIZEN", "mobile_number": "9123456789", "email": "", "name": "Sneha Deshmukh", "secret": "4321", "taluka": "Ardhapur"},
            {"role": "OFFICER", "mobile_number": "", "email": "officer@nanded.gov.in", "name": "District Grievance Officer", "secret": "Officer@123", "taluka": "Nanded"},
            {"role": "OFFICER", "mobile_number": "", "email": "admin@hackfusion.in", "name": "System Vigilance Admin", "secret": "Admin@123", "taluka": "Nanded"},
        ])
        df.to_csv(auth_path, index=False)
    return auth_path

def _load_users_df() -> pd.DataFrame:
    path = _get_auth_csv_path()
    df = pd.read_csv(path, dtype=str).fillna("")
    # Ensure explicit `mobile_number` and `email` columns always exist even if migrating from an older CSV
    if "mobile_number" not in df.columns:
        df["mobile_number"] = df.apply(
            lambda r: r.get("identifier", "") if str(r.get("role", "")).upper() == "CITIZEN" else "",
            axis=1
        )
    if "email" not in df.columns:
        df["email"] = df.apply(
            lambda r: r.get("identifier", "") if str(r.get("role", "")).upper() == "OFFICER" else "",
            axis=1
        )
    # Strip any trailing `.0` if Excel saved mobile numbers as floats
    df["mobile_number"] = df["mobile_number"].str.replace(r"\.0$", "", regex=True).str.strip()
    df["email"] = df["email"].str.strip()
    df["secret"] = df["secret"].str.replace(r"\.0$", "", regex=True).str.strip()
    return df

@app.on_event("startup")
def startup_event():
    global langfuse_client
    _get_auth_csv_path()
    init_db_and_load_csvs()
    indexed = index_historical_grievances()
    print(f"Startup complete. Indexed {indexed} historical grievances in the in-memory TF-IDF RAG store.")

    # Initialize Langfuse client for observability
    if LANGFUSE_AVAILABLE:
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "")
        secret_key = os.getenv("LANGFUSE_SECRET_KEY", "")
        host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        if public_key and secret_key and not public_key.startswith("pk-lf-..."):
            try:
                langfuse_client = Langfuse(
                    public_key=public_key,
                    secret_key=secret_key,
                    host=host,
                )
                print("Langfuse client initialized successfully.")
            except Exception as e:
                print(f"Langfuse initialization failed: {e}")
                langfuse_client = None
        else:
            print("Langfuse keys not configured (placeholder values). Observability will be limited.")


@app.on_event("shutdown")
def shutdown_event():
    global langfuse_client
    if langfuse_client:
        try:
            langfuse_client.flush()
            langfuse_client.shutdown()
            print("Langfuse client shut down.")
        except Exception as e:
            print(f"Langfuse shutdown error: {e}")

class AuthRequest(BaseModel):
    action: str = "LOGIN"  # "LOGIN" or "REGISTER"
    role: str              # "CITIZEN" or "OFFICER"
    identifier: str        # Mobile number for Citizen, Email for Officer
    secret: str            # PIN for Citizen, Password for Officer
    name: Optional[str] = None
    taluka: Optional[str] = "Nanded"

class ConfirmTicketRequest(BaseModel):
    citizen_name: str = "Anonymous Citizen"
    citizen_contact: Optional[str] = None
    language: str = "English"
    raw_text: str
    category_id: str
    taluka: str = "Nanded"
    locality: str = "Main Ward"
    urgency: str = "Medium"
    sentiment: str = "Neutral"
    affected_population_estimate: str = "Neighborhood"
    ai_summary: str
    confidence: float = 0.90

class DisputeRequest(BaseModel):
    reason: str

class DraftRequest(BaseModel):
    raw_text: Optional[str] = None
    text: Optional[str] = None          # alias accepted for convenience
    language: Optional[str] = None      # contract field: "en" | "mr" | "hi"
    language_hint: Optional[str] = None # legacy name used by /api/intake/draft
    taluka: Optional[str] = None

def get_current_user(authorization: Optional[str] = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized: Please sign in first.")
    token = authorization.split(" ", 1)[1].strip()
    user = ACTIVE_SESSIONS.get(token)
    if not user:
        raise HTTPException(status_code=401, detail="Session expired or invalid. Please sign in again.")
    return user

def require_officer(user: dict = Depends(get_current_user)):
    if user.get("role") != "OFFICER":
        raise HTTPException(status_code=403, detail="Forbidden: Officer/Admin privileges required.")
    return user

@app.post("/api/auth/login")
def authenticate_user(req: AuthRequest):
    role = req.role.strip().upper()
    identifier = req.identifier.strip()
    secret = req.secret.strip()
    action = req.action.strip().upper()

    if not identifier or not secret:
        raise HTTPException(status_code=400, detail="Mobile Number / Email and PIN / Password are required.")

    df = _load_users_df()

    if role == "CITIZEN":
        matches = df[(df["role"].str.upper() == "CITIZEN") & (df["mobile_number"].str.strip() == identifier)]
    else:
        matches = df[(df["role"].str.upper() == "OFFICER") & (df["email"].str.lower() == identifier.lower())]

    if action == "LOGIN":
        if matches.empty:
            if role == "CITIZEN":
                raise HTTPException(
                    status_code=404,
                    detail=f"Mobile number '{identifier}' is not registered in users_auth.csv. Please click 'New Citizen Sign Up' to create your account."
                )
            else:
                raise HTTPException(status_code=401, detail="Officer email not found in authorized directory.")
        record = matches.iloc[0]
        if str(record["secret"]).strip() != secret:
            raise HTTPException(status_code=401, detail="Incorrect PIN or Password.")

        login_id = str(record["mobile_number"]) if role == "CITIZEN" else str(record["email"])
        token = f"{'off' if role == 'OFFICER' else 'cit'}_{secrets.token_hex(16)}"
        user_data = {
            "role": role,
            "identifier": login_id,
            "mobile_number": str(record["mobile_number"]),
            "name": str(record["name"]),
            "taluka": str(record.get("taluka", "Nanded"))
        }
        ACTIVE_SESSIONS[token] = user_data
        return {"access_token": token, "user": user_data}

    elif action == "REGISTER":
        if role != "CITIZEN":
            raise HTTPException(status_code=403, detail="Officer accounts cannot be self-registered.")
        if not identifier.isdigit() or len(identifier) != 10:
            raise HTTPException(status_code=400, detail="Please enter a valid 10-digit mobile number.")
        if not matches.empty:
            raise HTTPException(
                status_code=409,
                detail="This mobile number is already registered. Please switch to 'Citizen Sign In'."
            )
        if len(secret) < 4:
            raise HTTPException(status_code=400, detail="Please choose at least a 4-digit PIN.")

        full_name = (req.name or "").strip() or f"Citizen ({identifier})"
        new_row = pd.DataFrame([{
            "role": "CITIZEN",
            "mobile_number": identifier,
            "email": "",
            "name": full_name,
            "secret": secret,
            "taluka": (req.taluka or "Nanded").strip()
        }])
        auth_path = _get_auth_csv_path()
        cols = ["role", "mobile_number", "email", "name", "secret", "taluka"]
        updated_df = pd.concat([df[cols], new_row[cols]], ignore_index=True)
        try:
            updated_df.to_csv(auth_path, index=False)
        except PermissionError:
            raise HTTPException(
                status_code=423,
                detail="users_auth.csv is currently open in Excel. Please close Excel and click Sign Up again."
            )

        token = f"cit_{secrets.token_hex(16)}"
        user_data = {
            "role": "CITIZEN",
            "identifier": identifier,
            "mobile_number": identifier,
            "name": full_name,
            "taluka": (req.taluka or "Nanded").strip()
        }
        ACTIVE_SESSIONS[token] = user_data
        return {"access_token": token, "user": user_data}
    else:
        raise HTTPException(status_code=400, detail="Invalid authentication action.")

@app.post("/api/auth/logout")
def logout(authorization: Optional[str] = Header(None)):
    if authorization and authorization.startswith("Bearer "):
        token = authorization.split(" ", 1)[1].strip()
        ACTIVE_SESSIONS.pop(token, None)
    return {"message": "Logged out successfully."}

@app.get("/api/health")
def health_check():
    return {"status": "healthy", "system": "HackFusion 4 Agentic Redressal"}

@app.get("/api/categories")
def list_categories(db: Session = Depends(get_db), user: dict = Depends(get_current_user)):
    return db.query(CategoryMaster).all()

@app.post("/api/intake/draft")
async def create_intake_draft(
    raw_text: str = Form(""),
    language_hint: str = Form("English"),
    audio: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user)
):
    categories = db.query(CategoryMaster).all()
    audio_bytes = await audio.read() if audio else None
    audio_mime = audio.content_type if audio else "audio/webm"
    draft = run_intake_agent(raw_text, language_hint, categories, audio_bytes, audio_mime)
    return {"draft": draft, "requires_citizen_confirmation": True}

@app.post("/api/grievances/draft")
def draft_grievance(req: DraftRequest, db: Session = Depends(get_db), user: dict = Depends(get_current_user)):
    """Read-only AI preview (masked text, category, priority, SLA, duplicates, similar cases). Persists nothing."""
    text = (req.raw_text or req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Complaint text is required.")
    lang = req.language or req.language_hint or "English"
    lang = {"en": "English", "mr": "Marathi", "hi": "Hindi"}.get(str(lang).strip().lower(), lang)
    return run_draft_pipeline(db, text, lang, taluka_hint=req.taluka)

@app.post("/api/grievances/confirm")
def confirm_and_process_grievance(req: ConfirmTicketRequest, db: Session = Depends(get_db), user: dict = Depends(get_current_user)):
    category = db.query(CategoryMaster).filter(CategoryMaster.category_id == req.category_id).first()
    if not category:
        category = db.query(CategoryMaster).first()

    grievance_id = f"GRV-2026-{uuid.uuid4().hex[:6].upper()}"
    citizen_mobile = user.get("mobile_number") or user.get("identifier", req.citizen_contact or req.citizen_name)
    citizen_display_name = user.get("name", req.citizen_name)

    is_hidden = category.identity_hiding or category.sensitive
    stored_citizen_name = "PROTECTED_IDENTITY" if is_hidden else citizen_display_name
    stored_owner_ref = f"HIDDEN:{citizen_mobile}" if is_hidden else citizen_mobile
    masked_text = mask_pii(req.raw_text)  # always masked; raw_text is only kept verbatim for non-hidden tickets

    rag_result = run_rag_agent(f"{masked_text} {mask_pii(req.ai_summary)}")
    cluster_id = run_duplicate_clustering_agent(db, category.category_id, req.taluka, masked_text)
    existing_cluster_count = db.query(GrievanceTicket).filter(GrievanceTicket.incident_cluster_id == cluster_id).count()

    gate_result = run_policy_and_predictive_gate(
        category=category,
        confidence=req.confidence,
        urgency=req.urgency,
        affected_pop=req.affected_population_estimate,
        rag_avg_days=rag_result.get("avg_resolution_days", 1.5),
        cluster_size=existing_cluster_count + 1
    )

    sla_deadline = datetime.now(timezone.utc) + timedelta(days=category.sla_days)

    ticket = GrievanceTicket(
        grievance_id=grievance_id,
        citizen_name=stored_citizen_name,
        citizen_contact=stored_owner_ref,
        language=req.language,
        raw_text=masked_text if is_hidden else req.raw_text,
        masked_text=masked_text,
        ai_summary=req.ai_summary,
        category_id=category.category_id,
        department_id=category.department_id,
        assigned_officer=category.default_assignee,
        taluka=req.taluka,
        locality=req.locality,
        urgency=req.urgency,
        sentiment=req.sentiment,
        priority_score=gate_result["priority_score"],
        confidence=req.confidence,
        status=gate_result["status"],
        policy_gate_reason=gate_result["policy_gate_reason"],
        rag_evidence=rag_result["cases"],
        incident_cluster_id=cluster_id,
        sla_deadline=sla_deadline,
        sla_breach_risk=gate_result["sla_breach_risk"],
        sla_risk_reason=gate_result["sla_risk_reason"]
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    # Enrich Langfuse trace with grievance-level metadata
    if langfuse_client:
        try:
            langfuse_client.update_current_span(
                metadata={
                    "grievance_id": grievance_id,
                    "category_id": category.category_id,
                    "category_name": category.category_name,
                    "department_id": category.department_id,
                    "status": gate_result["status"],
                    "priority_score": gate_result["priority_score"],
                    "sla_breach_risk": gate_result["sla_breach_risk"],
                    "auto_resolved": gate_result["status"] == "AUTO_RESOLVED",
                    "citizen_role": user.get("role"),
                    "incident_cluster_id": cluster_id,
                }
            )
        except Exception:
            pass

    log_ai_action(db, grievance_id, "RAG_EVIDENCE_RETRIEVAL", req.confidence, rag_result["rationale"])
    log_ai_action(db, grievance_id, "DUPLICATE_CLUSTERING", req.confidence, f"Assigned to incident cluster {cluster_id} (total reports in cluster: {existing_cluster_count + 1}). Individual citizen reference preserved.")
    log_ai_action(db, grievance_id, "POLICY_AND_SLA_GATE", req.confidence, f"{gate_result['policy_gate_reason']} | SLA Assessment: {gate_result['sla_risk_reason']}")

    dept = db.query(DepartmentDirectory).filter(
        DepartmentDirectory.department_id == category.department_id,
        DepartmentDirectory.taluka == req.taluka
    ).first() or db.query(DepartmentDirectory).filter(DepartmentDirectory.department_id == category.department_id).first()

    run_action_dispatcher(db, ticket, dept)
    log_ai_action(db, grievance_id, "ACTION_DISPATCHED", req.confidence, f"Dispatched webhook & notification to {category.department_id} ({dept.department_name if dept else 'Default Dept'}).")

    db.refresh(ticket)  # log_ai_action commits and expires the ticket; reload so the response isn't empty
    return ticket

@app.get("/api/grievances")
def list_grievances(db: Session = Depends(get_db), user: dict = Depends(get_current_user)):
    query = db.query(GrievanceTicket).order_by(GrievanceTicket.priority_score.desc(), GrievanceTicket.created_at.desc())
    tickets = query.all()
    if user.get("role") == "OFFICER":
        return tickets

    citizen_mobile = str(user.get("mobile_number") or user.get("identifier", "")).strip()
    own_tickets = []
    for t in tickets:
        owner_ref = str(t.citizen_contact or "").strip()
        if owner_ref == citizen_mobile or owner_ref == f"HIDDEN:{citizen_mobile}":
            own_tickets.append(t)
    return own_tickets

@app.get("/api/grievances/{grievance_id}")
def get_grievance_detail(grievance_id: str, db: Session = Depends(get_db), user: dict = Depends(get_current_user)):
    ticket = db.query(GrievanceTicket).filter(GrievanceTicket.grievance_id == grievance_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Grievance not found")
    logs = db.query(AuditLog).filter(AuditLog.grievance_id == grievance_id).order_by(AuditLog.id.asc()).all()
    webhooks = db.query(WebhookLog).filter(WebhookLog.grievance_id == grievance_id).all() if user.get("role") == "OFFICER" else []
    cluster_mates = db.query(GrievanceTicket).filter(GrievanceTicket.incident_cluster_id == ticket.incident_cluster_id).all()
    return {
        "ticket": ticket,
        "audit_logs": logs,
        "webhooks": webhooks,
        "cluster_count": len(cluster_mates),
        "cluster_tickets": [t.grievance_id for t in cluster_mates]
    }

@app.post("/api/grievances/{grievance_id}/dispute")
def dispute_resolution(grievance_id: str, req: DisputeRequest, db: Session = Depends(get_db), user: dict = Depends(get_current_user)):
    ticket = db.query(GrievanceTicket).filter(GrievanceTicket.grievance_id == grievance_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Grievance not found")
    ticket.status = "HUMAN_REVIEW"
    ticket.policy_gate_reason = f"CITIZEN DISPUTE REOPENED: {req.reason} (Escalated to human officer)"
    ticket.updated_at = datetime.now(timezone.utc)
    db.commit()

    log_ai_action(
        db, grievance_id, "CITIZEN_DISPUTE_REOPEN", 1.0,
        f"Citizen disputed resolution: '{req.reason}'. Ticket automatically reopened and locked for HUMAN_REVIEW.",
        actor="CITIZEN_PORTAL"
    )
    db.refresh(ticket)
    return {"message": "Grievance reopened and routed to human officer.", "ticket": ticket}

@app.post("/api/grievances/{grievance_id}/resolve-human")
def human_resolve_ticket(
    grievance_id: str,
    resolution_note: str = Form("Verified and resolved by department officer."),
    db: Session = Depends(get_db),
    officer: dict = Depends(require_officer)
):
    ticket = db.query(GrievanceTicket).filter(GrievanceTicket.grievance_id == grievance_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Grievance not found")
    ticket.status = "CLOSED"
    ticket.updated_at = datetime.now(timezone.utc)
    db.commit()
    log_ai_action(db, grievance_id, "HUMAN_OFFICER_RESOLUTION", 1.0, f"[{officer['name']}] {resolution_note}", actor="HUMAN_OFFICER")

    # Feed the resolved case back into the RAG store so future similar complaints see it.
    index_resolved_ticket(ticket, resolution_note)

    db.refresh(ticket)
    return {"message": "Ticket closed by human officer.", "ticket": ticket}

@app.get("/api/webhooks/logs")
def get_webhook_logs(db: Session = Depends(get_db), officer: dict = Depends(require_officer)):
    return db.query(WebhookLog).order_by(WebhookLog.id.desc()).limit(50).all()

@app.post("/api/mock-webhook-receiver")
def mock_webhook_receiver(payload: dict):
    return {"received": True, "payload": payload}
