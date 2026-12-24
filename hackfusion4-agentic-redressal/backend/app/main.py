import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

# Langfuse observability (optional graceful fallback)
try:
    from langfuse import Langfuse
    LANGFUSE_AVAILABLE = True
except Exception:
    Langfuse = None
    LANGFUSE_AVAILABLE = False

langfuse_client: Optional["Langfuse"] = None

from app.agents import (
    log_ai_action,
    mask_pii,
    run_action_dispatcher,
    run_duplicate_clustering_agent,
    run_intake_agent,
    run_policy_and_predictive_gate,
    run_rag_agent,
)
from app.database import (
    AuditLog,
    CategoryMaster,
    DepartmentDirectory,
    GrievanceTicket,
    User,
    WebhookLog,
    get_db,
    init_db_and_load_csvs,
)
from app.rag_store import index_historical_grievances, persist_and_index_rag_case
from app.schemas import (
    AuthResponse,
    CitizenTicketItem,
    CitizenTicketListResponse,
    DisputeRequest,
    GrievanceDraftRequest,
    GrievanceDraftResponse,
    GrievanceSubmitRequest,
    GrievanceSubmitResponse,
    HealthResponse,
    LoginRequest,
    OfficerTicketItem,
    OfficerTicketListResponse,
    OfficerTicketUpdateRequest,
    OfficerTicketUpdateResponse,
    SignupRequest,
    SimilarCaseSchema,
)
from app.security import (
    create_access_token,
    decode_access_token,
    generate_salt,
    hash_secret,
    verify_secret,
)
from app.webhooks import dispatch_webhook


@asynccontextmanager
async def lifespan(app: FastAPI):
    global langfuse_client
    init_db_and_load_csvs()
    indexed = index_historical_grievances()
    print(f"Startup complete. Indexed {indexed} historical precedents in RAG store.")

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
            except Exception as exc:
                print(f"Langfuse initialization failed: {exc}")
                langfuse_client = None

    yield

    if langfuse_client:
        try:
            langfuse_client.flush()
            langfuse_client.shutdown()
        except Exception as exc:
            print(f"Langfuse shutdown error: {exc}")


app = FastAPI(
    title="HackFusion 4 Agentic Grievance Redressal API",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS configuration from env
_cors_raw = os.getenv("CORS_ORIGINS", "*").strip()
_cors_origins = ["*"] if _cors_raw == "*" else [o.strip() for o in _cors_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=(_cors_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def langfuse_trace_middleware(request: Request, call_next):
    """Create a Langfuse trace per API request, extracting identity from verified JWT."""
    if request.method == "OPTIONS" or not LANGFUSE_AVAILABLE or not langfuse_client:
        return await call_next(request)

    user_id = None
    user_role = None
    auth_header = request.headers.get("authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        try:
            claims = decode_access_token(token)
            user_id = claims.get("identifier")
            user_role = claims.get("role")
        except ValueError:
            pass

    base_metadata = {
        "method": request.method,
        "path": request.url.path,
        "role": user_role or "guest",
        "system": "HackFusion 4 Agentic Redressal",
    }

    try:
        with langfuse_client.start_as_current_observation(
            as_type="span",
            name=f"{request.method} {request.url.path}",
            metadata=base_metadata,
        ) as span:
            if hasattr(span, "update_trace"):
                span.update_trace(
                    name=f"{request.method} {request.url.path}",
                    user_id=user_id,
                    session_id=user_id or "anonymous",
                    metadata=base_metadata,
                    tags=["hackfusion4", "grievance-redressal", user_role or "guest"],
                )
            response = await call_next(request)
            try:
                if hasattr(span, "update"):
                    span.update(metadata={**base_metadata, "status_code": response.status_code})
                langfuse_client.flush()
            except Exception:
                pass
            return response
    except Exception:
        return await call_next(request)


# -------------------- Auth Helpers & Dependencies --------------------

def _format_iso_utc(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_priority(raw: Optional[str]) -> str:
    val = (raw or "MEDIUM").strip().upper()
    return val if val in ("LOW", "MEDIUM", "HIGH", "CRITICAL") else "MEDIUM"


def _build_suggested_sop(category: Optional[CategoryMaster], department_name: str, priority: str) -> str:
    if category and category.sensitive:
        return f"Route immediately for confidential manual inspection by {category.default_assignee or department_name}."
    if category and category.policy_note:
        return f"Dispatch {department_name} field team ({priority} priority). {category.policy_note}"
    return f"Dispatch {department_name} zonal inspection team and follow standard {priority} priority SOP."


def _lookup_department(db: Session, category: Optional[CategoryMaster], taluka: str, fallback_name: str = "") -> tuple[Optional[DepartmentDirectory], str]:
    dept = None
    if category:
        dept = (
            db.query(DepartmentDirectory)
            .filter(DepartmentDirectory.department_id == category.department_id, DepartmentDirectory.taluka == taluka)
            .first()
            or db.query(DepartmentDirectory)
            .filter(DepartmentDirectory.department_id == category.department_id)
            .first()
        )
    if not dept and fallback_name:
        dept = db.query(DepartmentDirectory).filter(DepartmentDirectory.department_name == fallback_name).first()
    dept_name = (
        (dept.department_name if dept and dept.department_name else None)
        or (category.department_name if category and category.department_name else None)
        or fallback_name
        or (category.department_id if category else "General Administration")
    )
    return dept, dept_name


def get_current_user(
    authorization: Optional[str] = Header(None),
    db: Session = Depends(get_db),
) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized: Missing Bearer token.")
    token = authorization.split(" ", 1)[1].strip()
    try:
        claims = decode_access_token(token)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc))

    try:
        user_id = int(claims["sub"])
    except (KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid token subject.")

    user = db.query(User).filter(User.id == user_id, User.is_active.is_(True)).first()
    if not user:
        raise HTTPException(status_code=401, detail="User account not found or inactive.")

    identifier = user.mobile_number if user.role == "CITIZEN" else user.email
    return {
        "id": user.id,
        "role": user.role,
        "identifier": identifier or claims.get("identifier", ""),
        "mobile_number": user.mobile_number or "",
        "email": user.email or "",
        "name": user.name,
        "taluka": user.taluka,
    }


def require_citizen(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "CITIZEN":
        raise HTTPException(status_code=403, detail="Forbidden: Citizen privileges required.")
    return user


def require_officer(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "OFFICER":
        raise HTTPException(status_code=403, detail="Forbidden: Officer privileges required.")
    return user


def _ticket_belongs_to_citizen(ticket: GrievanceTicket, user: dict) -> bool:
    if ticket.citizen_user_id is not None and ticket.citizen_user_id == user.get("id"):
        return True
    citizen_mobile = str(user.get("mobile_number") or user.get("identifier", "")).strip()
    owner_ref = str(ticket.citizen_contact or "").strip()
    return bool(citizen_mobile) and owner_ref in (citizen_mobile, f"HIDDEN:{citizen_mobile}")


def _to_citizen_item(t: GrievanceTicket) -> CitizenTicketItem:
    return CitizenTicketItem(
        grievance_id=t.grievance_id,
        summary=t.ai_summary or t.masked_text[:140],
        masked_text=t.masked_text,
        department=t.department or t.department_id or "",
        taluka=t.taluka or "",
        priority=_normalize_priority(t.priority or t.urgency),
        status=t.status,
        sla_deadline=_format_iso_utc(t.sla_deadline),
        resolution_notes=t.resolution_notes or "",
        created_at=_format_iso_utc(t.created_at) or "",
    )


def _to_officer_item(t: GrievanceTicket) -> OfficerTicketItem:
    contact = t.citizen_contact or ""
    if contact.startswith("HIDDEN:"):
        contact = "[REDACTED]"
    return OfficerTicketItem(
        grievance_id=t.grievance_id,
        citizen_name=t.citizen_name or "Anonymous Citizen",
        citizen_mobile=contact,
        summary=t.ai_summary or t.masked_text[:140],
        masked_text=t.masked_text,
        category_id=t.category_id or "",
        department=t.department or t.department_id or "",
        taluka=t.taluka or "",
        priority=_normalize_priority(t.priority or t.urgency),
        status=t.status,
        duplicate_cluster_id=t.incident_cluster_id,
        suggested_sop=t.suggested_sop or "",
        sla_deadline=_format_iso_utc(t.sla_deadline),
        resolution_notes=t.resolution_notes or "",
        created_at=_format_iso_utc(t.created_at) or "",
    )


# -------------------- Health Routes --------------------

@app.get("/", response_model=HealthResponse)
def root_health_check():
    return HealthResponse(
        status="online",
        service="HackFusion 4 Agentic Grievance Redressal API",
        docs="/docs",
    )


@app.get("/api/health")
def api_health_check(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Database health check failed: {type(exc).__name__}")
    return {
        "status": "healthy",
        "system": "HackFusion 4 Agentic Grievance Redressal API",
        "database": db_status,
    }


# -------------------- 1. Authentication Routes --------------------

@app.post("/api/auth/signup", response_model=AuthResponse, status_code=201)
def signup_citizen(req: SignupRequest, db: Session = Depends(get_db)):
    mobile = req.mobile_number.strip()
    secret = req.secret.strip()
    name = req.name.strip()
    taluka = (req.taluka or "Nanded").strip() or "Nanded"

    if not mobile.isdigit() or len(mobile) != 10:
        raise HTTPException(status_code=400, detail="Mobile number must be exactly 10 digits.")
    if not secret.isdigit() or len(secret) != 4:
        raise HTTPException(status_code=400, detail="PIN must be exactly 4 digits.")

    existing = db.query(User).filter(User.mobile_number == mobile).first()
    if existing:
        raise HTTPException(status_code=400, detail="Mobile number is already registered.")

    salt = generate_salt()
    password_hash = hash_secret(secret, salt)
    user = User(
        role="CITIZEN",
        mobile_number=mobile,
        email=None,
        name=name,
        taluka=taluka,
        salt=salt,
        password_hash=password_hash,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(
        user_id=user.id,
        role=user.role,
        identifier=mobile,
        name=user.name,
        taluka=user.taluka,
    )
    return AuthResponse(
        access_token=token,
        token_type="bearer",
        role=user.role,
        identifier=mobile,
        name=user.name,
        taluka=user.taluka,
    )


@app.post("/api/auth/login", response_model=AuthResponse)
def login_user(req: LoginRequest, db: Session = Depends(get_db)):
    role = req.role.strip().upper()
    identifier = req.identifier.strip()
    secret = req.secret.strip()

    if role not in ("CITIZEN", "OFFICER"):
        raise HTTPException(status_code=400, detail="Role must be either CITIZEN or OFFICER.")

    if role == "CITIZEN":
        user = db.query(User).filter(User.role == "CITIZEN", User.mobile_number == identifier).first()
        if not user:
            raise HTTPException(status_code=404, detail=f"Mobile number '{identifier}' is not registered.")
    else:
        user = db.query(User).filter(User.role == "OFFICER", User.email == identifier.lower()).first()
        if not user:
            raise HTTPException(status_code=401, detail="Invalid officer credentials.")

    if not user.is_active or not verify_secret(secret, user.salt, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid PIN or password.")

    login_id = user.mobile_number if role == "CITIZEN" else user.email
    token = create_access_token(
        user_id=user.id,
        role=user.role,
        identifier=login_id,
        name=user.name,
        taluka=user.taluka,
    )
    return AuthResponse(
        access_token=token,
        token_type="bearer",
        role=user.role,
        identifier=login_id,
        name=user.name,
        taluka=user.taluka,
    )


@app.post("/api/auth/logout")
def logout():
    # Stateless JWT logout: client discards the Bearer token.
    return {"message": "Logged out successfully. Please discard your access token."}


# -------------------- 2. Citizen Grievance Flow --------------------

@app.get("/api/categories")
def list_categories(db: Session = Depends(get_db), user: dict = Depends(get_current_user)):
    return db.query(CategoryMaster).all()


@app.post("/api/grievances/draft", response_model=GrievanceDraftResponse)
def draft_grievance(
    req: GrievanceDraftRequest,
    db: Session = Depends(get_db),
    user: dict = Depends(require_citizen),
):
    categories = db.query(CategoryMaster).all()
    if not categories:
        raise HTTPException(status_code=500, detail="Grievance category master table is empty.")

    masked_text = mask_pii(req.raw_text)
    intake = run_intake_agent(masked_text, req.language, categories)

    cat_id = intake.get("category_id") or categories[0].category_id
    category = db.query(CategoryMaster).filter(CategoryMaster.category_id == cat_id).first() or categories[0]
    taluka = (req.taluka or intake.get("taluka") or user.get("taluka") or "Nanded").strip()

    _, dept_name = _lookup_department(db, category, taluka)
    rag_result = run_rag_agent(masked_text)
    cluster_id = run_duplicate_clustering_agent(db, category.category_id, taluka, masked_text)
    duplicate_count = (
        db.query(GrievanceTicket)
        .filter(GrievanceTicket.incident_cluster_id == cluster_id)
        .count()
    )

    gate_result = run_policy_and_predictive_gate(
        category=category,
        confidence=float(intake.get("confidence", 0.90)),
        urgency=str(intake.get("urgency", "Medium")).capitalize(),
        affected_pop=str(intake.get("affected_population_estimate", "Neighborhood")),
        rag_avg_days=float(rag_result.get("avg_resolution_days", 1.5)),
        cluster_size=duplicate_count + 1,
    )

    priority = gate_result["priority"]
    estimated_sla_hours = gate_result["estimated_sla_hours"]
    suggested_sop = _build_suggested_sop(category, dept_name, priority)

    similar_cases = [
        SimilarCaseSchema(
            grievance_id=c["grievance_id"],
            similarity_score=float(c["similarity_score"]),
            resolution_text=c["resolution_text"],
            resolution_days=float(c["resolution_days"]),
        )
        for c in rag_result.get("cases", [])
    ]

    return GrievanceDraftResponse(
        masked_text=masked_text,
        category_id=category.category_id,
        department=dept_name,
        taluka=taluka,
        summary=intake.get("ai_summary") or masked_text[:140],
        priority=priority,
        estimated_sla_hours=estimated_sla_hours,
        duplicate_cluster_id=cluster_id,
        duplicate_count=duplicate_count,
        suggested_sop=suggested_sop,
        similar_cases=similar_cases,
    )


@app.post("/api/grievances/submit", response_model=GrievanceSubmitResponse, status_code=201)
def submit_grievance(
    req: GrievanceSubmitRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user: dict = Depends(require_citizen),
):
    category = (
        db.query(CategoryMaster).filter(CategoryMaster.category_id == req.category_id).first()
        or db.query(CategoryMaster).first()
    )
    if not category:
        raise HTTPException(status_code=500, detail="Grievance category master table is empty.")

    taluka = (req.taluka or user.get("taluka") or "Nanded").strip()
    dept, dept_name = _lookup_department(db, category, taluka, fallback_name=req.department)

    now = datetime.now(timezone.utc)
    grievance_id = f"GRV-{now.year}-{uuid.uuid4().hex[:6].upper()}"
    is_hidden = bool(category.identity_hiding or category.sensitive)

    safe_masked = mask_pii(req.masked_text or req.raw_text)
    stored_raw = safe_masked if is_hidden else req.raw_text
    citizen_mobile = user.get("mobile_number") or user.get("identifier", "")
    stored_citizen_name = "PROTECTED_IDENTITY" if is_hidden else user["name"]
    stored_owner_ref = f"HIDDEN:{citizen_mobile}" if is_hidden else citizen_mobile

    rag_result = run_rag_agent(safe_masked)
    cluster_id = req.duplicate_cluster_id or run_duplicate_clustering_agent(db, category.category_id, taluka, safe_masked)
    existing_cluster_count = (
        db.query(GrievanceTicket)
        .filter(GrievanceTicket.incident_cluster_id == cluster_id)
        .count()
    )

    priority = _normalize_priority(req.priority)
    gate_result = run_policy_and_predictive_gate(
        category=category,
        confidence=0.92,
        urgency=priority.capitalize(),
        affected_pop="Neighborhood",
        rag_avg_days=float(rag_result.get("avg_resolution_days", 1.5)),
        cluster_size=existing_cluster_count + 1,
    )

    # Contract returns OPEN for standard submitted grievances; sensitive/identity-hiding cases hold in HUMAN_REVIEW.
    initial_status = "HUMAN_REVIEW" if is_hidden else "OPEN"
    sla_deadline = now + timedelta(hours=req.estimated_sla_hours)
    suggested_sop = req.suggested_sop or _build_suggested_sop(category, dept_name, priority)
    priority_scores = {"CRITICAL": 95.0, "HIGH": 75.0, "MEDIUM": 50.0, "LOW": 30.0}

    ticket = GrievanceTicket(
        grievance_id=grievance_id,
        citizen_user_id=user["id"],
        citizen_name=stored_citizen_name,
        citizen_contact=stored_owner_ref,
        language=req.language or "English",
        raw_text=stored_raw,
        masked_text=safe_masked,
        ai_summary=req.summary,
        category_id=category.category_id,
        department_id=category.department_id,
        department=dept_name,
        assigned_officer=category.default_assignee,
        taluka=taluka,
        locality=req.locality or "Main Ward",
        urgency=priority.capitalize(),
        priority=priority,
        sentiment="Neutral",
        priority_score=priority_scores.get(priority, gate_result["priority_score"]),
        confidence=0.92,
        status=initial_status,
        policy_gate_reason=gate_result["policy_gate_reason"],
        suggested_sop=suggested_sop,
        rag_evidence=rag_result.get("cases", []),
        incident_cluster_id=cluster_id,
        duplicate_count=existing_cluster_count + 1,
        estimated_sla_hours=req.estimated_sla_hours,
        sla_deadline=sla_deadline,
        sla_breach_risk=gate_result["sla_breach_risk"],
        sla_risk_reason=gate_result["sla_risk_reason"],
        resolution_notes="",
        rag_indexed=False,
        created_at=now,
        updated_at=now,
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    log_ai_action(db, grievance_id, "RAG_EVIDENCE_RETRIEVAL", 0.92, rag_result.get("rationale", ""))
    log_ai_action(
        db,
        grievance_id,
        "DUPLICATE_CLUSTERING",
        0.92,
        f"Assigned to incident cluster {cluster_id} (cluster size: {existing_cluster_count + 1}).",
    )
    log_ai_action(
        db,
        grievance_id,
        "POLICY_AND_SLA_GATE",
        0.92,
        f"{gate_result['policy_gate_reason']} | SLA Assessment: {gate_result['sla_risk_reason']}",
    )

    event_type = "SLA_ESCALATION_ALERT" if ticket.sla_breach_risk else "TICKET_CREATED"
    webhook_url = (
        dept.mock_webhook_url
        if dept and dept.mock_webhook_url and dept.mock_webhook_url.startswith(("http://", "https://"))
        else os.getenv("DEFAULT_MOCK_WEBHOOK_URL", "http://127.0.0.1:8000/api/webhooks/mock-receiver")
    )
    background_tasks.add_task(
        dispatch_webhook,
        grievance_id=grievance_id,
        event_type=event_type,
        target_url=webhook_url,
        channel="WEBHOOK",
        payload={
            "event": event_type,
            "grievance_id": grievance_id,
            "department": dept_name,
            "department_id": category.department_id,
            "taluka": taluka,
            "priority": priority,
            "status": initial_status,
            "incident_cluster_id": cluster_id,
            "sla_deadline": _format_iso_utc(sla_deadline),
        },
        send_http=True,
    )
    log_ai_action(
        db,
        grievance_id,
        "ACTION_DISPATCHED",
        0.92,
        f"Queued signed webhook ({event_type}) to {dept_name} ({webhook_url}).",
    )

    return GrievanceSubmitResponse(
        grievance_id=grievance_id,
        status=initial_status,
        priority=priority,
        department=dept_name,
        taluka=taluka,
        sla_deadline=_format_iso_utc(sla_deadline) or "",
        created_at=_format_iso_utc(now) or "",
        message="Grievance submitted and routed successfully.",
    )


@app.get("/api/grievances/my", response_model=CitizenTicketListResponse)
def list_my_grievances(
    db: Session = Depends(get_db),
    user: dict = Depends(require_citizen),
):
    all_tickets = (
        db.query(GrievanceTicket)
        .order_by(GrievanceTicket.created_at.desc())
        .all()
    )
    own = [_to_citizen_item(t) for t in all_tickets if _ticket_belongs_to_citizen(t, user)]
    return CitizenTicketListResponse(total=len(own), tickets=own)


# -------------------- 3. Nodal Officer / Admin Flow --------------------

@app.get("/api/officer/tickets", response_model=OfficerTicketListResponse)
def list_officer_tickets(
    status: Optional[str] = Query(None),
    taluka: Optional[str] = Query(None),
    priority: Optional[str] = Query(None),
    department: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    officer: dict = Depends(require_officer),
):
    query = db.query(GrievanceTicket)
    if status:
        query = query.filter(GrievanceTicket.status == status.strip().upper())
    if taluka:
        query = query.filter(GrievanceTicket.taluka.ilike(taluka.strip()))
    if priority:
        query = query.filter(GrievanceTicket.priority == priority.strip().upper())
    if department:
        query = query.filter(GrievanceTicket.department.ilike(department.strip()))

    rows = query.order_by(GrievanceTicket.priority_score.desc(), GrievanceTicket.created_at.desc()).all()
    items = [_to_officer_item(t) for t in rows]
    return OfficerTicketListResponse(total=len(items), tickets=items)


@app.patch("/api/officer/tickets/{grievance_id}", response_model=OfficerTicketUpdateResponse)
def update_officer_ticket(
    grievance_id: str,
    req: OfficerTicketUpdateRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    officer: dict = Depends(require_officer),
):
    ticket = db.query(GrievanceTicket).filter(GrievanceTicket.grievance_id == grievance_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket ID not found.")

    now = datetime.now(timezone.utc)
    ticket.status = req.status
    ticket.resolution_notes = req.resolution_notes
    ticket.updated_at = now

    rag_indexed = False
    if req.status == "RESOLVED":
        created = ticket.created_at
        if created is not None and created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        res_days = round(max(0.0, (now - created).total_seconds() / 86400.0), 2) if created else 1.0
        rag_indexed = persist_and_index_rag_case(
            db,
            {
                "grievance_id": ticket.grievance_id,
                "category_id": ticket.category_id,
                "taluka": ticket.taluka,
                "complaint_text": ticket.masked_text or ticket.raw_text,
                "resolution_text": req.resolution_notes or "Resolved by nodal officer.",
                "resolution_days": res_days,
            },
        )
        ticket.rag_indexed = rag_indexed

    db.commit()
    db.refresh(ticket)

    db.refresh(ticket)  # log_ai_action commits and expires the ticket; reload so the response isn't empty
    return ticket
    log_ai_action(
        db,
        grievance_id,
        f"HUMAN_OFFICER_{req.status}",
        1.0,
        f"[{officer['name']}] Status updated to {req.status}. {req.resolution_notes}".strip(),
        actor="HUMAN_OFFICER",
    )

    dept = (
        db.query(DepartmentDirectory)
        .filter(DepartmentDirectory.department_id == ticket.department_id)
        .first()
    )
    webhook_url = (
        dept.mock_webhook_url
        if dept and dept.mock_webhook_url and dept.mock_webhook_url.startswith(("http://", "https://"))
        else os.getenv("DEFAULT_MOCK_WEBHOOK_URL", "http://127.0.0.1:8000/api/webhooks/mock-receiver")
    )
    event_type = "TICKET_RESOLVED" if req.status == "RESOLVED" else "TICKET_UPDATED"
    background_tasks.add_task(
        dispatch_webhook,
        grievance_id=grievance_id,
        event_type=event_type,
        target_url=webhook_url,
        channel="WEBHOOK",
        payload={
            "event": event_type,
            "grievance_id": grievance_id,
            "status": req.status,
            "resolution_notes": req.resolution_notes,
            "updated_by": officer["name"],
            "updated_at": _format_iso_utc(now),
            "rag_indexed": rag_indexed,
        },
        send_http=True,
    )

    return OfficerTicketUpdateResponse(
        grievance_id=ticket.grievance_id,
        status=ticket.status,
        resolution_notes=ticket.resolution_notes or "",
        updated_at=_format_iso_utc(now) or "",
        rag_indexed=rag_indexed,
    )


# -------------------- Supporting Detail, Dispute & Webhook Routes --------------------

@app.get("/api/grievances/{grievance_id}")
def get_grievance_detail(
    grievance_id: str,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    ticket = db.query(GrievanceTicket).filter(GrievanceTicket.grievance_id == grievance_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Grievance not found.")
    if user.get("role") != "OFFICER" and not _ticket_belongs_to_citizen(ticket, user):
        raise HTTPException(status_code=403, detail="Forbidden: You can only view your own grievances.")

    logs = db.query(AuditLog).filter(AuditLog.grievance_id == grievance_id).order_by(AuditLog.id.asc()).all()
    webhooks = (
        db.query(WebhookLog).filter(WebhookLog.grievance_id == grievance_id).all()
        if user.get("role") == "OFFICER"
        else []
    )
    cluster_mates = (
        db.query(GrievanceTicket)
        .filter(GrievanceTicket.incident_cluster_id == ticket.incident_cluster_id)
        .all()
    )
    return {
        "ticket": ticket,
        "audit_logs": logs,
        "webhooks": webhooks,
        "cluster_count": len(cluster_mates),
        "cluster_tickets": [t.grievance_id for t in cluster_mates],
    }


@app.post("/api/grievances/{grievance_id}/dispute")
def dispute_resolution(
    grievance_id: str,
    req: DisputeRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    ticket = db.query(GrievanceTicket).filter(GrievanceTicket.grievance_id == grievance_id).first()
    if not ticket:
        raise HTTPException(status_code=404, detail="Grievance not found.")
    if user.get("role") != "OFFICER" and not _ticket_belongs_to_citizen(ticket, user):
        raise HTTPException(status_code=403, detail="Forbidden: You can only dispute your own grievances.")

    ticket.status = "HUMAN_REVIEW"
    ticket.policy_gate_reason = f"CITIZEN DISPUTE REOPENED: {req.reason} (Escalated to human officer)"
    ticket.updated_at = datetime.now(timezone.utc)
    db.commit()

    log_ai_action(
        db,
        grievance_id,
        "CITIZEN_DISPUTE_REOPEN",
        1.0,
        f"Citizen disputed resolution: '{req.reason}'. Ticket automatically reopened for HUMAN_REVIEW.",
        actor="CITIZEN_PORTAL",
    )

    background_tasks.add_task(
        dispatch_webhook,
        grievance_id=grievance_id,
        event_type="TICKET_DISPUTED",
        target_url=os.getenv("DEFAULT_MOCK_WEBHOOK_URL", "http://127.0.0.1:8000/api/webhooks/mock-receiver"),
        channel="WEBHOOK",
        payload={
            "event": "TICKET_DISPUTED",
            "grievance_id": grievance_id,
            "reason": req.reason,
            "status": "HUMAN_REVIEW",
        },
        send_http=True,
    )
    return {"message": "Grievance reopened and routed to human officer.", "ticket": _to_citizen_item(ticket)}


@app.get("/api/webhooks/logs")
def get_webhook_logs(db: Session = Depends(get_db), officer: dict = Depends(require_officer)):
    return db.query(WebhookLog).order_by(WebhookLog.id.desc()).limit(50).all()


@app.post("/api/webhooks/mock-receiver")
@app.post("/api/mock-webhook-receiver")
async def mock_webhook_receiver(request: Request):
    payload = await request.json()
    return {
        "received": True,
        "event": request.headers.get("X-Webhook-Event"),
        "signature_present": bool(request.headers.get("X-Webhook-Signature")),
        "payload": payload,
    }
