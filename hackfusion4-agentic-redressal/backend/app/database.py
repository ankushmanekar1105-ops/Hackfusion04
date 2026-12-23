import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    JSON,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from app.security import generate_salt, hash_secret

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
load_dotenv()

RAW_DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./grievance_redressal.db").strip()
DATA_DIR = os.getenv("DATA_DIR", str(BASE_DIR / "data"))

_INIT_ADVISORY_LOCK_ID = 42004200


def normalize_database_url(url: str) -> str:
    """
    Normalize PostgreSQL URLs for SQLAlchemy 2.0 + psycopg v3 and enforce SSL
    for remote managed providers (Neon / Supabase) when sslmode is not specified.
    """
    if not url:
        return "sqlite:///./grievance_redressal.db"

    normalized = url.strip()
    if normalized.startswith("postgres://"):
        normalized = "postgresql+psycopg://" + normalized[len("postgres://"):]
    elif normalized.startswith("postgresql://"):
        normalized = "postgresql+psycopg://" + normalized[len("postgresql://"):]

    if normalized.startswith("postgresql"):
        parsed = urlparse(normalized)
        hostname = (parsed.hostname or "").lower()
        is_local = hostname in ("localhost", "127.0.0.1", "::1", "")
        query_params = dict(parse_qsl(parsed.query, keep_blank_values=True))
        if not is_local and "sslmode" not in query_params:
            query_params["sslmode"] = "require"
            parsed = parsed._replace(query=urlencode(query_params))
            normalized = urlunparse(parsed)

    return normalized


DATABASE_URL = normalize_database_url(RAW_DATABASE_URL)
IS_SQLITE = DATABASE_URL.startswith("sqlite")

engine_kwargs = {"pool_pre_ping": True}
if IS_SQLITE:
    engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    engine_kwargs.update({
        "pool_size": int(os.getenv("DB_POOL_SIZE", "5")),
        "max_overflow": int(os.getenv("DB_MAX_OVERFLOW", "10")),
        "pool_recycle": 300,
    })

engine = create_engine(DATABASE_URL, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, autoincrement=True)
    role = Column(String(20), nullable=False, index=True)  # CITIZEN or OFFICER
    mobile_number = Column(String(20), unique=True, nullable=True, index=True)
    email = Column(String(255), unique=True, nullable=True, index=True)
    name = Column(String(255), nullable=False)
    taluka = Column(String(100), nullable=False, default="Nanded")
    salt = Column(String(64), nullable=False)
    password_hash = Column(String(255), nullable=False)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class CategoryMaster(Base):
    __tablename__ = "grievance_category_master"
    category_id = Column(String, primary_key=True, index=True)
    category_name = Column(String, nullable=False)
    subcategory_name = Column(String, nullable=True)
    department_id = Column(String, nullable=False)
    department_name = Column(String, nullable=True)
    default_assignee = Column(String, nullable=True)
    sla_days = Column(Integer, default=3)
    sensitive = Column(Boolean, default=False)
    identity_hiding = Column(Boolean, default=False)
    default_priority = Column(String(20), default="MEDIUM")
    auto_resolve_eligible = Column(Boolean, default=True)
    policy_note = Column(Text, nullable=True)


class DepartmentDirectory(Base):
    __tablename__ = "department_directory"
    id = Column(Integer, primary_key=True, autoincrement=True)
    department_id = Column(String, index=True)
    department_name = Column(String)
    service_scope = Column(String, nullable=True)
    taluka = Column(String, index=True)
    contact_email = Column(String, nullable=True)
    whatsapp_channel = Column(String, nullable=True)
    mock_webhook_url = Column(String, nullable=True)


class GrievanceTicket(Base):
    __tablename__ = "grievances"
    grievance_id = Column(String, primary_key=True, index=True)
    citizen_user_id = Column(Integer, nullable=True, index=True)
    citizen_name = Column(String, default="Anonymous Citizen")
    citizen_contact = Column(String, nullable=True)
    language = Column(String, default="English")
    raw_text = Column(Text, nullable=False)
    masked_text = Column(Text, nullable=False)
    ai_summary = Column(Text, nullable=True)
    category_id = Column(String, index=True)
    department_id = Column(String, index=True)
    department = Column(String, nullable=True)
    assigned_officer = Column(String, nullable=True)
    taluka = Column(String, index=True)
    locality = Column(String, nullable=True)
    urgency = Column(String, default="Medium")
    priority = Column(String(20), default="MEDIUM", index=True)  # LOW, MEDIUM, HIGH, CRITICAL
    sentiment = Column(String, default="Neutral")
    priority_score = Column(Float, default=50.0)
    confidence = Column(Float, default=0.0)
    status = Column(String, default="OPEN", index=True)  # OPEN, IN_PROGRESS, RESOLVED, AUTO_RESOLVED, HUMAN_REVIEW, ESCALATED, DISPUTED, CLOSED
    policy_gate_reason = Column(Text, nullable=True)
    suggested_sop = Column(Text, nullable=True)
    rag_evidence = Column(JSON, default=list)
    incident_cluster_id = Column(String, index=True, nullable=True)
    duplicate_count = Column(Integer, default=1)
    estimated_sla_hours = Column(Integer, nullable=True)
    sla_deadline = Column(DateTime(timezone=True), nullable=True)
    sla_breach_risk = Column(Boolean, default=False)
    sla_risk_reason = Column(Text, nullable=True)
    resolution_notes = Column(Text, default="")
    rag_indexed = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class RagCase(Base):
    __tablename__ = "rag_cases"
    grievance_id = Column(String, primary_key=True, index=True)
    category_id = Column(String, index=True)
    taluka = Column(String, index=True)
    complaint_text = Column(Text, nullable=False)
    resolution_text = Column(Text, nullable=False)
    resolution_days = Column(Float, default=3.0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    grievance_id = Column(String, index=True)
    action_type = Column(String)
    actor = Column(String, default="AI_SYSTEM")
    model = Column(String, default="gemini-3.8-flash")
    confidence = Column(Float, default=0.0)
    timestamp = Column(String, default=lambda: datetime.now(timezone.utc).isoformat())
    reasoning = Column(Text, nullable=False)


class WebhookLog(Base):
    __tablename__ = "webhook_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    grievance_id = Column(String, index=True)
    event_type = Column(String)
    target_url = Column(String)
    channel = Column(String)  # WEBHOOK, EMAIL, WHATSAPP
    payload = Column(JSON)
    status_code = Column(Integer, default=0)
    delivery_status = Column(String(20), default="PENDING")  # SUCCESS, FAILED, SIMULATED
    response_body = Column(Text, nullable=True)
    attempt_count = Column(Integer, default=1)
    signature = Column(String(128), nullable=True)
    timestamp = Column(String, default=lambda: datetime.now(timezone.utc).isoformat())


def _parse_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes", "y")


def _compute_resolution_days(sub_date: str, res_date: str, default: float = 3.0) -> float:
    try:
        d1 = pd.to_datetime(sub_date)
        d2 = pd.to_datetime(res_date)
        if pd.isna(d1) or pd.isna(d2):
            return default
        diff = (d2 - d1).days
        return float(max(0, diff))
    except Exception:
        return default


def _resolve_data_folder() -> str:
    configured = Path(DATA_DIR)
    if not configured.is_absolute():
        configured = (BASE_DIR / "backend" / configured).resolve()
    if configured.exists():
        return str(configured)
    fallback = BASE_DIR / "data"
    return str(fallback)


def _seed_users(db, data_folder: str) -> None:
    """Seed users idempotently with explicit per-user random salt + bcrypt hashes."""
    auth_path = os.path.join(data_folder, "users_auth.csv")
    seed_rows = []
    if os.path.exists(auth_path):
        df = pd.read_csv(auth_path, dtype=str).fillna("")
        for _, row in df.iterrows():
            role = str(row.get("role", "CITIZEN")).strip().upper()
            mobile = str(row.get("mobile_number", "")).replace(".0", "").strip() or None
            email = str(row.get("email", "")).strip().lower() or None
            secret = str(row.get("secret", "")).replace(".0", "").strip()
            name = str(row.get("name", "")).strip() or "Portal User"
            taluka = str(row.get("taluka", "Nanded")).strip() or "Nanded"
            if secret and ((role == "CITIZEN" and mobile) or (role == "OFFICER" and email)):
                seed_rows.append((role, mobile, email, name, secret, taluka))
    else:
        seed_rows = [
            ("CITIZEN", "9876543210", None, "Rahul Patil", "1234", "Nanded"),
            ("CITIZEN", "9123456789", None, "Sneha Deshmukh", "4321", "Ardhapur"),
            ("OFFICER", None, "officer@nanded.gov.in", "District Grievance Officer", "Officer@123", "Nanded"),
            ("OFFICER", None, "admin@hackfusion.in", "System Vigilance Admin", "Admin@123", "Nanded"),
        ]

    created = 0
    for role, mobile, email, name, secret, taluka in seed_rows:
        exists = None
        if role == "CITIZEN" and mobile:
            exists = db.query(User).filter(User.mobile_number == mobile).first()
        elif role == "OFFICER" and email:
            exists = db.query(User).filter(User.email == email).first()
        if exists:
            continue

        salt = generate_salt()
        db.add(User(
            role=role,
            mobile_number=mobile if role == "CITIZEN" else None,
            email=email if role == "OFFICER" else None,
            name=name,
            taluka=taluka,
            salt=salt,
            password_hash=hash_secret(secret, salt),
            is_active=True,
        ))
        created += 1

    if created:
        db.commit()


def _seed_all(db) -> None:
    data_folder = _resolve_data_folder()

    # 1. Category Master
    cat_path = os.path.join(data_folder, "grievance_category_master.csv")
    dept_name_by_cat = {}
    if os.path.exists(cat_path) and db.query(CategoryMaster).count() == 0:
        df_cat = pd.read_csv(cat_path).fillna("")
        for _, row in df_cat.iterrows():
            cat_id = str(row.get("category_id")).strip()
            dept_name = str(row.get("responsible_department", row.get("department_name", ""))).strip()
            dept_name_by_cat[cat_id] = dept_name
            db.add(CategoryMaster(
                category_id=cat_id,
                category_name=str(row.get("category_name") or row.get("category", "")).strip(),
                subcategory_name=str(row.get("subcategory_name") or row.get("subcategory", "")).strip(),
                department_id=str(row.get("responsible_department_id", row.get("department_id", ""))).strip(),
                department_name=dept_name,
                default_assignee=str(row.get("default_assignee", "Department Officer")).strip(),
                sla_days=int(float(row.get("sla_days", 3) or 3)),
                sensitive=_parse_bool(row.get("sensitive", False)),
                identity_hiding=_parse_bool(row.get("identity_hiding", False)),
                default_priority=str(row.get("default_priority", "MEDIUM")).strip().upper() or "MEDIUM",
                auto_resolve_eligible=_parse_bool(row.get("auto_resolution_allowed", row.get("auto_resolve_eligible", True))),
                policy_note=str(row.get("policy_note", "")).strip(),
            ))
        db.commit()
    else:
        for c in db.query(CategoryMaster).all():
            dept_name_by_cat[c.category_id] = c.department_name or c.category_name

    # 2. Department Directory
    dept_path = os.path.join(data_folder, "department_directory.csv")
    dept_name_by_id = {}
    default_webhook = os.getenv("DEFAULT_MOCK_WEBHOOK_URL", "http://127.0.0.1:8000/api/webhooks/mock-receiver")
    if os.path.exists(dept_path) and db.query(DepartmentDirectory).count() == 0:
        df_dept = pd.read_csv(dept_path).fillna("")
        for _, row in df_dept.iterrows():
            d_id = str(row.get("department_id", "")).strip()
            d_name = str(row.get("department_name", "")).strip()
            dept_name_by_id[d_id] = d_name
            webhook_url = str(row.get("mock_webhook_url", "")).strip()
            if not webhook_url.startswith(("http://", "https://")):
                webhook_url = default_webhook
            db.add(DepartmentDirectory(
                department_id=d_id,
                department_name=d_name,
                service_scope=str(row.get("service_scope", "")).strip(),
                taluka=str(row.get("taluka") or row.get("broad_location_taluka", "Nanded")).strip() or "Nanded",
                contact_email=str(row.get("contact_email") or row.get("contact_email_demo", "")).strip(),
                whatsapp_channel=str(row.get("whatsapp_channel") or row.get("contact_channel", "")).strip(),
                mock_webhook_url=webhook_url,
            ))
        db.commit()
    else:
        for d in db.query(DepartmentDirectory).all():
            dept_name_by_id[d.department_id] = d.department_name

    # 3. Users (salted bcrypt hashing from users_auth.csv)
    _seed_users(db, data_folder)

    # 4. Seed unresolved tickets into active queue & resolved cases into rag_cases
    hist_path = os.path.join(data_folder, "mock_grievance_history.csv")
    if os.path.exists(hist_path):
        seed_tickets = db.query(GrievanceTicket).count() == 0
        seed_rag = db.query(RagCase).count() == 0
        if seed_tickets or seed_rag:
            df_hist = pd.read_csv(hist_path).fillna("")
            prio_scores = {"CRITICAL": 95.0, "HIGH": 75.0, "MEDIUM": 50.0, "LOW": 30.0}

            for _, row in df_hist.iterrows():
                g_id = str(row.get("grievance_id", "")).strip()
                if not g_id:
                    continue
                raw_status = str(row.get("status", "")).strip()
                res_actor = str(row.get("resolution_actor", "")).strip()
                cat_id = str(row.get("category_id", "C001")).strip()
                dept_id = str(row.get("department_id", "D001")).strip()
                taluka = str(row.get("broad_location_taluka") or row.get("taluka", "Nanded")).strip() or "Nanded"
                locality = str(row.get("broad_location_locality") or row.get("locality", "")).strip()
                complaint = str(row.get("complaint_text", "")).strip()
                resolution_text = str(row.get("resolution_text", "")).strip()
                is_unresolved = raw_status in ("In Progress", "Submitted") or res_actor == "NOT_RESOLVED"

                if seed_tickets and is_unresolved:
                    is_sensitive = _parse_bool(row.get("sensitive", False))
                    is_hidden = _parse_bool(row.get("identity_hiding", False))
                    prio = str(row.get("priority", "MEDIUM")).strip().upper() or "MEDIUM"
                    sla_days = int(float(row.get("sla_days", 3) or 3))
                    dept_name = dept_name_by_id.get(dept_id) or dept_name_by_cat.get(cat_id) or dept_id

                    db.add(GrievanceTicket(
                        grievance_id=g_id,
                        citizen_name="PROTECTED_IDENTITY" if is_hidden else "Historical Citizen",
                        citizen_contact="[REDACTED]" if is_hidden else "Portal Record",
                        language="English",
                        raw_text=complaint,
                        masked_text=complaint,
                        ai_summary=f"[{row.get('category', 'Civic')}] {complaint}",
                        category_id=cat_id,
                        department_id=dept_id,
                        department=dept_name,
                        assigned_officer="Department Officer",
                        taluka=taluka,
                        locality=locality,
                        urgency=prio.capitalize(),
                        priority=prio,
                        sentiment="Distressed" if prio == "CRITICAL" else "Frustrated",
                        priority_score=prio_scores.get(prio, 50.0),
                        confidence=0.95,
                        status="HUMAN_REVIEW" if is_sensitive else "OPEN",
                        policy_gate_reason=(
                            "SENSITIVE / IDENTITY-HIDING FLAG: Mandatory human officer review required."
                            if is_sensitive else f"Imported pending queue ticket ({raw_status})."
                        ),
                        suggested_sop=f"Follow standard {dept_name} resolution SOP.",
                        rag_evidence=[],
                        incident_cluster_id=f"INC-{taluka[:3].upper()}-{cat_id}",
                        duplicate_count=1,
                        estimated_sla_hours=sla_days * 24,
                        sla_breach_risk=(prio == "CRITICAL"),
                        sla_risk_reason="Critical priority ticket awaiting SLA action." if prio == "CRITICAL" else "Within SLA window.",
                        resolution_notes="",
                    ))

                if seed_rag and not is_unresolved and resolution_text:
                    res_days = _compute_resolution_days(
                        str(row.get("submission_date", "")),
                        str(row.get("resolution_date", "")),
                        default=float(row.get("sla_days", 3.0) or 3.0),
                    )
                    db.add(RagCase(
                        grievance_id=g_id,
                        category_id=cat_id,
                        taluka=taluka,
                        complaint_text=complaint,
                        resolution_text=resolution_text,
                        resolution_days=res_days,
                    ))

            db.commit()


def init_db_and_load_csvs() -> None:
    """Create tables and seed reference data safely across concurrent workers."""
    if not IS_SQLITE:
        # Acquire PostgreSQL advisory lock so multiple Render workers do not race
        with engine.connect() as lock_conn:
            lock_conn.execute(text("SELECT pg_advisory_lock(:lock_id)"), {"lock_id": _INIT_ADVISORY_LOCK_ID})
            try:
                Base.metadata.create_all(bind=engine)
                db = SessionLocal()
                try:
                    _seed_all(db)
                finally:
                    db.close()
            finally:
                lock_conn.execute(text("SELECT pg_advisory_unlock(:lock_id)"), {"lock_id": _INIT_ADVISORY_LOCK_ID})
                lock_conn.commit()
    else:
        Base.metadata.create_all(bind=engine)
        db = SessionLocal()
        try:
            _seed_all(db)
        finally:
            db.close()


def get_db():
    """FastAPI dependency that provides a per-request SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
