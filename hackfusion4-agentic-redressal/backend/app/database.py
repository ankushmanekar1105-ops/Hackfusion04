import os
import pandas as pd
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, String, Integer, Float, Boolean, DateTime, Text, JSON
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./grievance_redressal.db")
DATA_DIR = os.getenv("DATA_DIR", "../data")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class CategoryMaster(Base):
    __tablename__ = "grievance_category_master"
    category_id = Column(String, primary_key=True, index=True)
    category_name = Column(String, nullable=False)
    subcategory_name = Column(String, nullable=True)
    department_id = Column(String, nullable=False)
    default_assignee = Column(String, nullable=True)
    sla_days = Column(Integer, default=3)
    sensitive = Column(Boolean, default=False)
    identity_hiding = Column(Boolean, default=False)
    auto_resolve_eligible = Column(Boolean, default=True)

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
    citizen_name = Column(String, default="Anonymous Citizen")
    citizen_contact = Column(String, nullable=True)
    language = Column(String, default="English")
    raw_text = Column(Text, nullable=False)
    masked_text = Column(Text, nullable=False)
    ai_summary = Column(Text, nullable=True)
    category_id = Column(String, index=True)
    department_id = Column(String, index=True)
    assigned_officer = Column(String, nullable=True)
    taluka = Column(String, index=True)
    locality = Column(String, nullable=True)
    urgency = Column(String, default="Medium")
    sentiment = Column(String, default="Neutral")
    priority_score = Column(Float, default=50.0)
    confidence = Column(Float, default=0.0)
    status = Column(String, default="OPEN")  # OPEN, AUTO_RESOLVED, HUMAN_REVIEW, ESCALATED, DISPUTED, CLOSED
    policy_gate_reason = Column(Text, nullable=True)
    rag_evidence = Column(JSON, default=list)
    incident_cluster_id = Column(String, index=True, nullable=True)
    sla_deadline = Column(DateTime, nullable=True)
    sla_breach_risk = Column(Boolean, default=False)
    sla_risk_reason = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

class AuditLog(Base):
    __tablename__ = "audit_logs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    grievance_id = Column(String, index=True)
    action_type = Column(String)
    actor = Column(String, default="AI_SYSTEM")  # Reserved AI_SYSTEM or HUMAN_OFFICER / CITIZEN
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
    status_code = Column(Integer, default=200)
    timestamp = Column(String, default=lambda: datetime.now(timezone.utc).isoformat())

def _parse_bool(val):
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes", "y")

def init_db_and_load_csvs():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        data_folder = os.path.join(base_dir, "data")

        # 1. Load Category Master
        cat_path = os.path.join(data_folder, "grievance_category_master.csv")
        if os.path.exists(cat_path) and db.query(CategoryMaster).count() == 0:
            df_cat = pd.read_csv(cat_path).fillna("")
            for _, row in df_cat.iterrows():
                db.add(CategoryMaster(
                    category_id=str(row.get("category_id")),
                    category_name=str(row.get("category_name") or row.get("category", "")),
                    subcategory_name=str(row.get("subcategory_name") or row.get("subcategory", "")),
                    department_id=str(row.get("responsible_department_id", row.get("department_id", ""))),
                    default_assignee=str(row.get("default_assignee", "Department Officer")),
                    sla_days=int(row.get("sla_days", 3) or 3),
                    sensitive=_parse_bool(row.get("sensitive", False)),
                    identity_hiding=_parse_bool(row.get("identity_hiding", False)),
                    auto_resolve_eligible=_parse_bool(row.get("auto_resolution_allowed", row.get("auto_resolve_eligible", True))),
                ))
            db.commit()

        # 2. Load Department Directory
        dept_path = os.path.join(data_folder, "department_directory.csv")
        if os.path.exists(dept_path) and db.query(DepartmentDirectory).count() == 0:
            df_dept = pd.read_csv(dept_path).fillna("")
            for _, row in df_dept.iterrows():
                db.add(DepartmentDirectory(
                    department_id=str(row.get("department_id", "")),
                    department_name=str(row.get("department_name", "")),
                    service_scope=str(row.get("service_scope", "")),
                    taluka=str(row.get("taluka") or row.get("broad_location_taluka", "Nanded")),
                    contact_email=str(row.get("contact_email", "")),
                    whatsapp_channel=str(row.get("whatsapp_channel", "")),
                    mock_webhook_url=str(row.get("mock_webhook_url") or os.getenv("DEFAULT_MOCK_WEBHOOK_URL")),
                ))
            db.commit()

        # 3. Seed Unresolved Historical Grievances into Active Officer Queue
        hist_path = os.path.join(data_folder, "mock_grievance_history.csv")
        if os.path.exists(hist_path) and db.query(GrievanceTicket).count() == 0:
            df_hist = pd.read_csv(hist_path).fillna("")
            prio_scores = {"CRITICAL": 95.0, "HIGH": 75.0, "MEDIUM": 50.0, "LOW": 30.0}

            for _, row in df_hist.iterrows():
                raw_status = str(row.get("status", "")).strip()
                res_actor = str(row.get("resolution_actor", "")).strip()

                # Only load unresolved ("In Progress" / "Submitted") cases into Officer Queue
                if raw_status in ("In Progress", "Submitted") or res_actor == "NOT_RESOLVED":
                    is_sensitive = _parse_bool(row.get("sensitive", False))
                    is_hidden = _parse_bool(row.get("identity_hiding", False))
                    prio = str(row.get("priority", "MEDIUM")).upper()
                    taluka = str(row.get("broad_location_taluka") or row.get("taluka", "Nanded"))
                    locality = str(row.get("broad_location_locality") or row.get("locality", ""))
                    complaint = str(row.get("complaint_text", ""))

                    db.add(GrievanceTicket(
                        grievance_id=str(row.get("grievance_id")),
                        citizen_name="PROTECTED_IDENTITY" if is_hidden else "Historical Citizen",
                        citizen_contact="[REDACTED]" if is_hidden else "Portal Record",
                        language="English",
                        raw_text=complaint,
                        masked_text=complaint,
                        ai_summary=f"[{row.get('category', 'Civic')}] {complaint}",
                        category_id=str(row.get("category_id", "C001")),
                        department_id=str(row.get("department_id", "D001")),
                        assigned_officer="Department Officer",
                        taluka=taluka,
                        locality=locality,
                        urgency=prio.capitalize(),
                        sentiment="Distressed" if prio == "CRITICAL" else "Frustrated",
                        priority_score=prio_scores.get(prio, 50.0),
                        confidence=0.95,
                        status="HUMAN_REVIEW" if is_sensitive else "OPEN",
                        policy_gate_reason=(
                            "SENSITIVE / IDENTITY-HIDING FLAG: Mandatory human officer review required."
                            if is_sensitive else f"Imported pending queue ticket ({raw_status})."
                        ),
                        rag_evidence=[],
                        incident_cluster_id=f"INC-{taluka[:3].upper()}-{row.get('category_id', 'GEN')}",
                        sla_breach_risk=(prio == "CRITICAL"),
                        sla_risk_reason="Critical priority ticket awaiting SLA action." if prio == "CRITICAL" else "Within SLA window."
                    ))
            db.commit()
    finally:
        db.close()


def get_db():
    """FastAPI dependency that provides a per-request SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()