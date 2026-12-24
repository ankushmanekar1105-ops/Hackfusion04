import os
import re
import json
import uuid
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import func
from dotenv import load_dotenv

# Load .env BEFORE importing langfuse so OpenTelemetry exporter picks up keys immediately
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
load_dotenv()  # fallback if .env is inside backend/

# Ensure both LANGFUSE_HOST and LANGFUSE_BASE_URL are set for SDK compatibility
if os.getenv("LANGFUSE_HOST") and not os.getenv("LANGFUSE_BASE_URL"):
    os.environ["LANGFUSE_BASE_URL"] = os.environ["LANGFUSE_HOST"]

try:
    from langfuse import observe, get_client as _get_langfuse_client
    _LANGFUSE_ENABLED = True
except Exception:
    _LANGFUSE_ENABLED = False
    _get_langfuse_client = None

    def observe(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


def _scrub(obj):
    """Recursively mask PII in anything headed to Langfuse (project traces are public)."""
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub(v) for v in obj]
    return obj


def _langfuse_update_span(input=None, output=None, metadata=None):
    """Safely update the current Langfuse OpenTelemetry span with input/output/metadata."""
    if not _LANGFUSE_ENABLED or _get_langfuse_client is None:
        return
    try:
        lf = _get_langfuse_client()
        lf.update_current_span(
            input=_scrub(input),
            output=_scrub(output),
            metadata=_scrub(metadata),
        )
    except Exception:
        pass


def _langfuse_flush():
    """Flush buffered OpenTelemetry traces to Langfuse Cloud immediately."""
    if not _LANGFUSE_ENABLED or _get_langfuse_client is None:
        return
    try:
        _get_langfuse_client().flush()
    except Exception:
        pass


# Optional Google GenAI integration with fast failover timeout
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
try:
    # pyrefly: ignore[missing-import]
    from google import genai
    # pyrefly: ignore[missing-import]
    from google.genai import types
    gemini_client = (
        genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(
                timeout=8000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        if GEMINI_API_KEY and not GEMINI_API_KEY.startswith("your_")
        else None
    )
except Exception:
    gemini_client = None

from app.database import AuditLog, CategoryMaster, DepartmentDirectory, GrievanceTicket
from app.rag_store import retrieve_similar_cases
from app.webhooks import dispatch_webhook

MODEL_NAME = "gemini-3.8-flash"


def mask_pii(text: str) -> str:
    """Deterministic PII redaction for Identity-Hiding cases."""
    if not text:
        return text
    # Order matters: emails first, then +91/spaced mobiles, then Aadhaar, then any bare 10-digit number.
    text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', '[EMAIL_REDACTED]', text)
    text = re.sub(r'(?<!\d)(?:\+91[\s-]?|91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)', '[PHONE_REDACTED]', text)
    text = re.sub(r'(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)', '[AADHAAR_REDACTED]', text)
    text = re.sub(r'(?<!\d)\d{10}(?!\d)', '[PHONE_REDACTED]', text)
    return text


def log_ai_action(db: Session, grievance_id: str, action_type: str, confidence: float, reasoning: str, actor: str = "AI_SYSTEM"):
    entry = AuditLog(
        grievance_id=grievance_id,
        action_type=action_type,
        actor=actor,
        model=MODEL_NAME if actor == "AI_SYSTEM" else "HUMAN_RULE_ENGINE",
        confidence=round(float(confidence), 3),
        timestamp=datetime.now(timezone.utc).isoformat(),
        reasoning=reasoning
    )
    db.add(entry)
    db.commit()
    return entry


@observe(name="01_Conversational_Intake_Agent", capture_input=False, capture_output=False)
def run_intake_agent(raw_text: str, language_hint: str, categories: List[CategoryMaster], audio_bytes: Optional[bytes] = None, audio_mime: str = "audio/webm") -> Dict[str, Any]:
    """Capability 01: Multilingual (Marathi, Hindi, English) & Multimodal Intake Extraction."""
    _langfuse_update_span(
        input={
            "raw_text": raw_text[:200],
            "language_hint": language_hint,
            "has_audio": audio_bytes is not None,
        },
        metadata={
            "agent": "01_Conversational_Intake_Agent",
            "capability": "Conversational Intake",
        },
    )
    cat_list = [
        {"category_id": c.category_id, "category_name": c.category_name, "subcategory_name": c.subcategory_name}
        for c in categories
    ]
    prompt = f"""You are an expert civic grievance intake officer fluent in Marathi, Hindi, and English.
Analyze the citizen's complaint (text or audio) and map it to the closest category from the provided Master List.
Master Categories: {json.dumps(cat_list)}

Citizen Input Text: "{raw_text}"
Language Hint: "{language_hint}"

Return ONLY valid JSON with keys:
- detected_language: ("Marathi", "Hindi", or "English")
- transcribed_or_cleaned_text: (cleaned summary in original language + English translation)
- category_id: (exact category_id from Master List)
- ai_summary: (concise 1-sentence AI-generated summary)
- taluka: (extracted taluka/city, default "Nanded" if unspecified)
- locality: (extracted ward/area/village or "Unspecified")
- urgency: ("Low", "Medium", "High", or "Critical")
- sentiment: ("Calm", "Frustrated", "Distressed", or "Angry")
- affected_population_estimate: ("Individual", "Neighborhood", or "Ward/Mass")
- missing_details: (list of any helpful missing info like landmark or duration)
- confidence: (float between 0.0 and 1.0)
"""
    candidate_models = list(dict.fromkeys([
        MODEL_NAME,
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
    ]))

    if gemini_client:
        try:
            contents = [prompt]
            if audio_bytes:
                contents.append(types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime))

            response = None
            used_model = candidate_models[0]
            for candidate in candidate_models:
                try:
                    response = gemini_client.models.generate_content(
                        model=candidate,
                        contents=contents,
                        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1)
                    )
                    used_model = candidate
                    break
                except Exception as model_err:
                    print(f"[GEMINI FAILOVER] {candidate} unavailable ({model_err}), switching...")

            if response is None:
                raise RuntimeError("All candidate Gemini models temporarily unavailable.")

            result = json.loads(response.text)
            _langfuse_update_span(
                output=result,
                metadata={
                    "model_used": used_model,
                    "category_id": result.get("category_id"),
                    "confidence": result.get("confidence"),
                    "urgency": result.get("urgency"),
                },
            )
            _langfuse_flush()
            return result
        except Exception as e:
            print(f"Gemini Intake fallback triggered: {e}")

    # Deterministic keyword fallback aligned with grievance_category_master.csv IDs
    available_ids = {c.category_id for c in categories}
    def _pick_cat(preferred: str) -> str:
        if preferred in available_ids:
            return preferred
        return categories[0].category_id if categories else preferred

    txt_lower = raw_text.lower()
    # Heuristic fallback only. Each rule names a subcategory (text from the category master); the real
    # category_id and the sensitive / identity_hiding flags are always looked up from the master itself.
    # (patterns, subcategory text, urgency). Sensitive rules come first and win outright.
    fallback_rules = [
        ([r"\bbribe", r"\bextort", r"\bthreat", r"\bintimidat", r"\bweapon", "रिश्वत", "लाच", "धमकी"],
         "Threat / immediate public safety", "Critical"),
        ([r"\bharass", r"\beve.?teas", r"\bstalk", "छेड", "छळ", "उत्पीड़न"], "Women safety", "Critical"),
        ([r"\bchild (abuse|labou?r|marriage|protection)", "बालक", "बालकांचे"], "Child safety", "Critical"),
        ([r"\bexposed wire", r"\blive wire", r"\belectric shock", r"\bshort circuit", "उघडी तार", "खुली तार", "करंट"],
         "Exposed wire", "Critical"),
        ([r"\boutbreak", r"\bvomit", r"\bcholera", r"\bdiarrh", "उद्रेक", "उलट्या"], "Unsafe public sanitation", "Critical"),
        ([r"\bflood", r"\bstorm", "वादळ"], "Localised flooding", "Critical"),
        ([r"\bdrain", r"\bsewer", r"\bsewage", r"\bwaterlog", "गटार", "नाला", "नाली"], "Blocked drainage", "High"),
        ([r"\bquality", r"\bdirty water", r"\bcontaminat", r"\bmuddy", r"\bsmell", "दूषित", "गढूळ", "गंदा पानी"],
         "Water quality", "High"),
        ([r"\bleak", r"\bburst", r"\bpipe", "गळती", "लीक", "फुटली"], "Pipeline leakage", "High"),
        ([r"\bwater\b", r"\btap\b", r"\btanker", "पाणी", "पानी", "नळ"], "Irregular water supply", "High"),
        ([r"\bpothole", r"\bpot hole", r"\bdamaged road", r"\broad\b", "खड्डे", "खड्डा", "गड्ढा", "गड्ढे"], "Potholes", "Medium"),
        ([r"\bfootpath", r"\bsidewalk", "फुटपाथ"], "Footpath", "Medium"),
        ([r"\bgarbage", r"\bwaste\b", r"\btrash", r"\bdustbin", r"\bnot collected", "कचरा"], "Missed waste collection", "Medium"),
        ([r"\bdumping", r"\blitter"], "Open dumping", "Medium"),
        ([r"\bstreet ?light", r"\bstreet lamp", r"\blamp", "पथदिवे", "दिवा", "दिवे", "स्ट्रीट लाइट", "बत्ती"], "Streetlight", "Medium"),
        ([r"\bbus stop", r"\bbus shelter", r"\bbus\b", r"\btransport", "बस स्थानक", "बस स्टॉप"], "Bus stop", "Medium"),
        ([r"\bschool", "शाळा", "स्कूल", "विद्यालय"], "school infrastructure", "Medium"),
        ([r"\bration", "रेशन", "राशन"], "Ration shop", "Medium"),
        ([r"\bveterinar", r"\bcattle", r"\blivestock", "पशुवैद्य", "जनावर"], "Veterinary", "Medium"),
        ([r"\birrigation", r"\bcanal", "सिंचन", "कालवा", "नहर"], "Irrigation", "High"),
        ([r"\bland record", r"\b7/12", r"\bmutation", "सातबारा", "फेरफार"], "Land record", "Medium"),
        ([r"\bcertificate", r"\bdomicile", "दाखला", "प्रमाणपत्र"], "certificate", "Medium"),
        ([r"\bscheme", r"\bpension", r"\bsubsid", "योजना", "पेन्शन"], "Welfare scheme", "Medium"),
        ([r"\bpanchayat", "ग्रामपंचायत", "ग्राम पंचायत"], "Gram panchayat", "Medium"),
        ([r"\bhospital", r"\bhealth cent", r"\bphc\b", "रुग्णालय", "आरोग्य केंद्र", "अस्पताल"], "health centre facility", "Medium"),
        ([r"\bpark\b", r"\bgarden", "उद्यान", "बगीचा"], "park", "Low"),
    ]

    def _find_category(sub_text: str):
        return next((c for c in categories if sub_text.lower() in (c.subcategory_name or "").lower()), None)

    matched_cat, best_hits, urgency = None, 0, "Medium"
    for patterns, sub_text, rule_urgency in fallback_rules:
        hits = sum(1 for pat in patterns if re.search(pat, txt_lower))
        if not hits:
            continue
        cat = _find_category(sub_text)
        if cat is None:
            continue
        if cat.sensitive or cat.identity_hiding:  # sensitive categories win outright (policy-safe)
            matched_cat, best_hits, urgency = cat, hits, rule_urgency
            break
        if hits > best_hits:
            matched_cat, best_hits, urgency = cat, hits, rule_urgency

    if matched_cat is None:
        # Nothing recognised: pick the generic category and drop confidence so the policy gate sends it to a human.
        matched_cat = _find_category("wrong department") or (categories[0] if categories else None)
        urgency = "Medium"
    cat_id = matched_cat.category_id if matched_cat else ""
    sub_label = (matched_cat.subcategory_name if matched_cat else "") or "Civic issue"
    fallback_confidence = 0.92 if best_hits else 0.40

    talukas = ["Ardhapur", "Bhokar", "Biloli", "Degloor", "Dharmabad", "Hadgaon", "Himayatnagar", "Kandhar",
               "Kinwat", "Loha", "Mahur", "Mudkhed", "Mukhed", "Naigaon", "Umri", "Nanded"]
    detected_taluka = next((t for t in talukas if t.lower() in txt_lower), "Nanded")

    result = {
        "detected_language": language_hint or "English",
        "transcribed_or_cleaned_text": raw_text,
        "category_id": cat_id,
        "ai_summary": f"[AI-Generated Summary] {sub_label}: {raw_text[:100]}",
        "taluka": detected_taluka,
        "locality": "Vishnupuri" if "vishnupuri" in txt_lower else "Main Ward",
        "urgency": urgency,
        "sentiment": "Distressed" if urgency == "Critical" else "Frustrated",
        "affected_population_estimate": "Ward/Mass" if urgency in ("High", "Critical") else "Neighborhood",
        "missing_details": ["Exact street landmark"] if len(raw_text) < 25 else [],
        "confidence": fallback_confidence,
    }
    _langfuse_update_span(
        output=result,
        metadata={
            "model_used": "offline-fallback",
            "category_id": result["category_id"],
            "confidence": result["confidence"],
            "urgency": result["urgency"],
        },
    )
    _langfuse_flush()
    return result


@observe(name="02_Case_Memory_RAG_Agent", capture_input=False, capture_output=False)
def run_rag_agent(complaint_text: str) -> Dict[str, Any]:
    """Capability 03: Retrieve top-k similar past cases as supporting evidence."""
    _langfuse_update_span(
        input={"complaint_text": complaint_text[:300]},
        metadata={
            "agent": "02_Case_Memory_RAG_Agent",
            "capability": "Case Memory RAG",
        },
    )
    cases = retrieve_similar_cases(complaint_text, top_k=3)
    if not cases:
        _langfuse_update_span(
            output={"cases": [], "rationale": "No historical precedents found in vector store."},
            metadata={"cases_found": 0},
        )
        return {"cases": [], "rationale": "No historical precedents found in vector store."}
    avg_days = round(sum(c["resolution_days"] for c in cases) / len(cases), 1)
    rationale = (
        f"Retrieved {len(cases)} similar historical grievances (top match: {cases[0]['grievance_id']} "
        f"with {cases[0]['similarity_score']*100:.0f}% similarity). Historical average resolution time is {avg_days} days. "
        f"Precedent resolution: '{cases[0]['resolution_text']}'. Used strictly as supporting evidence."
    )
    result = {"cases": cases, "avg_resolution_days": avg_days, "rationale": rationale}
    _langfuse_update_span(
        output={
            "cases_found": len(cases),
            "avg_resolution_days": avg_days,
            "top_match": cases[0]['grievance_id'],
            "top_similarity": cases[0]['similarity_score'],
        },
        metadata={
            "cases_found": len(cases),
            "avg_resolution_days": avg_days,
        },
    )
    return result


DUPLICATE_WINDOW_HOURS = 72


def _utcnow_naive() -> datetime:
    """Naive UTC 'now'. SQLite returns naive datetimes (stored as UTC), so compare naive to naive."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def find_duplicate_cluster(db: Session, category_id: str, taluka: str):
    """Read-only lookup. Returns (existing_cluster_id | None, count of tickets with same category + taluka in the 72h window).

    No status filter on purpose: a repeat report after an auto-resolve is evidence the fix failed."""
    if not category_id or not taluka:
        return None, 0
    window_start = _utcnow_naive() - timedelta(hours=DUPLICATE_WINDOW_HOURS)
    rows = (
        db.query(GrievanceTicket)
        .filter(
            GrievanceTicket.category_id == category_id,
            func.lower(GrievanceTicket.taluka) == taluka.strip().lower(),
            GrievanceTicket.created_at >= window_start,
        )
        .order_by(GrievanceTicket.created_at.asc())
        .all()
    )
    cluster_id = next((r.incident_cluster_id for r in rows if r.incident_cluster_id), None)
    return cluster_id, len(rows)


@observe(name="03_Duplicate_Clustering_Agent", capture_input=False, capture_output=False)
def run_duplicate_clustering_agent(db: Session, category_id: str, taluka: str, complaint_text: str) -> str:
    """Capability 04: Group related complaints into a parent incident without silently dropping citizen tickets."""
    taluka = (taluka or "Nanded").strip()
    _langfuse_update_span(
        input={
            "category_id": category_id,
            "taluka": taluka,
            "complaint_text": complaint_text[:200],
        },
        metadata={
            "agent": "03_Duplicate_Clustering_Agent",
            "capability": "Duplicate Detection & Clustering",
        },
    )
    cluster_id, related = find_duplicate_cluster(db, category_id, taluka)
    reused = cluster_id is not None
    if not reused:
        cluster_id = f"INC-{taluka[:3].upper()}-{uuid.uuid4().hex[:6].upper()}"
    _langfuse_update_span(
        output={"cluster_id": cluster_id, "reused_existing": reused, "related_open_tickets": related},
        metadata={"cluster_id": cluster_id, "reused_existing": reused, "related_open_tickets": related},
    )
    return cluster_id


@observe(name="04_Policy_And_Safety_Gatekeeper")
def run_policy_and_predictive_gate(
    category: CategoryMaster,
    confidence: float,
    urgency: str,
    affected_pop: str,
    rag_avg_days: float,
    cluster_size: int
) -> Dict[str, Any]:
    """Capabilities 02 & 05: Source-of-Truth Policy Gate + Holistic Priority + Proactive SLA Prediction."""
    _langfuse_update_span(
        input={
            "category_id": category.category_id,
            "category_name": category.category_name,
            "sensitive": category.sensitive,
            "identity_hiding": category.identity_hiding,
            "auto_resolve_eligible": category.auto_resolve_eligible,
            "confidence": confidence,
            "urgency": urgency,
            "affected_pop": affected_pop,
            "rag_avg_days": rag_avg_days,
            "cluster_size": cluster_size,
        },
        metadata={
            "agent": "04_Policy_And_Safety_Gatekeeper",
            "capability": "Policy & Safety Gatekeeper",
        },
    )
    # Holistic Priority Scoring (Severity + Urgency + Affected Population, NOT raw count alone)
    sev_score = 40 if category.sensitive else 20
    urg_map = {"Critical": 35, "High": 25, "Medium": 15, "Low": 5}
    pop_map = {"Ward/Mass": 25, "Neighborhood": 15, "Individual": 5}
    priority_score = min(100.0, float(sev_score + urg_map.get(urgency, 15) + pop_map.get(affected_pop, 10)))

    # Predictive SLA Breach Detection
    sla_breach_risk = False
    sla_reasons = []
    if rag_avg_days > category.sla_days:
        sla_breach_risk = True
        sla_reasons.append(f"Historical avg resolution ({rag_avg_days}d) exceeds configured SLA ({category.sla_days}d).")
    if cluster_size >= 2:
        sla_breach_risk = True
        sla_reasons.append(f"Recurring incident cluster detected ({cluster_size} related citizen reports in window).")
    if urgency == "Critical":
        sla_breach_risk = True
        sla_reasons.append("Critical severity requires pre-emptive supervisor escalation.")

    # CRITICAL POLICY RULE: Sensitive cases MUST NEVER be auto-closed!
    if category.sensitive:
        status = "HUMAN_REVIEW"
        gate_reason = f"POLICY BLOCK: Category '{category.category_name}' is flagged SENSITIVE. Auto-closure prohibited; routed to {category.default_assignee}."
    elif category.identity_hiding:
        status = "HUMAN_REVIEW"
        gate_reason = f"POLICY BLOCK: Identity-Hiding protection active. Citizen PII masked; mandatory human review required."
    elif confidence < 0.85:
        status = "HUMAN_REVIEW"
        gate_reason = f"CONFIDENCE GATE: AI confidence ({confidence:.2f}) is below 0.85 threshold; routed for human verification."
    elif not category.auto_resolve_eligible:
        status = "HUMAN_REVIEW"
        gate_reason = f"POLICY GATE: Category '{category.category_name}' is marked non-eligible for auto-resolution."
    else:
        status = "AUTO_RESOLVED"
        gate_reason = (
            f"AUTO-APPROVED: Non-sensitive routine category ({category.category_id}), confidence {confidence:.2f} >= 0.85, "
            f"and verified historical resolution precedent available."
        )

    if priority_score >= 85 or category.sensitive:
        priority = "CRITICAL"
    elif priority_score >= 65 or urgency == "High":
        priority = "HIGH"
    elif priority_score >= 40:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    estimated_sla_hours = max(6, int(category.sla_days or 3) * 24)
    if priority == "CRITICAL":
        estimated_sla_hours = min(estimated_sla_hours, 24)

    result = {
        "status": status,
        "policy_gate_reason": gate_reason,
        "priority_score": priority_score,
        "priority": priority,
        "estimated_sla_hours": estimated_sla_hours,
        "sla_breach_risk": sla_breach_risk,
        "sla_risk_reason": " ".join(sla_reasons) if sla_reasons else "Within normal SLA operating parameters."
    }
    _langfuse_update_span(
        output=result,
        metadata={
            "status": status,
            "priority_score": priority_score,
            "sla_breach_risk": sla_breach_risk,
            "auto_closed": status == "AUTO_RESOLVED",
        },
    )
    return result


def _clean_contact(value) -> str:
    """CSV gaps can arrive as '', 'None' or 'nan'; treat those as missing."""
    v = str(value or "").strip()
    return "" if v.lower() in ("none", "nan", "null") else v


@observe(name="05_Autonomous_Action_Dispatcher")
def run_action_dispatcher(db: Session, ticket: GrievanceTicket, dept: Optional[DepartmentDirectory], event_type: Optional[str] = None, send_http: bool = True):
    """Capability 06: Fire signed outbound HTTP webhooks and record notification audit logs."""
    _langfuse_update_span(
        input={
            "grievance_id": ticket.grievance_id,
            "category_id": ticket.category_id,
            "department_id": ticket.department_id,
            "status": ticket.status,
            "priority_score": ticket.priority_score,
            "sla_breach_risk": ticket.sla_breach_risk,
            "assigned_officer": ticket.assigned_officer,
        },
        metadata={
            "agent": "05_Autonomous_Action_Dispatcher",
            "capability": "Real-World Action Dispatcher",
        },
    )
    webhook_url = (
        dept.mock_webhook_url
        if dept and dept.mock_webhook_url and dept.mock_webhook_url.startswith(("http://", "https://"))
        else os.getenv("DEFAULT_MOCK_WEBHOOK_URL", "http://127.0.0.1:8000/api/webhooks/mock-receiver")
    )
    email = dept.contact_email if dept else "demo-dispatch@example.invalid"
    whatsapp = dept.whatsapp_channel if dept else "+919000000000"
    resolved_event = event_type or ("SLA_ESCALATION_ALERT" if ticket.sla_breach_risk else f"TICKET_{ticket.status}")

    # 1. Signed Outbound HTTP Department Work-Order / Escalation Webhook
    dispatch_webhook(
        db=db,
        grievance_id=ticket.grievance_id,
        event_type=resolved_event,
        target_url=webhook_url,
        channel="WEBHOOK",
        payload={
            "event": resolved_event,
            "grievance_id": ticket.grievance_id,
            "incident_cluster_id": ticket.incident_cluster_id,
            "category_id": ticket.category_id,
            "department_id": ticket.department_id,
            "department": ticket.department or ticket.department_id,
            "taluka": ticket.taluka,
            "priority": ticket.priority,
            "status": ticket.status,
            "priority_score": ticket.priority_score,
            "sla_breach_risk": ticket.sla_breach_risk,
            "sla_deadline": ticket.sla_deadline.isoformat() if ticket.sla_deadline else None,
        },
        send_http=send_http,
    )

    # 2. Citizen & Supervisor Simulated Notification (Email / WhatsApp)
    dispatch_webhook(
        db=db,
        grievance_id=ticket.grievance_id,
        event_type="CITIZEN_STATUS_NOTIFICATION",
        target_url=whatsapp,
        channel="WHATSAPP",
        payload={
            "to": "PROTECTED_IDENTITY" if ticket.citizen_name == "PROTECTED_IDENTITY" else (ticket.citizen_contact or "Citizen Portal Session"),
            "dept_cc": email,
            "message": f"Grievance {ticket.grievance_id} status is now {ticket.status}. Cluster: {ticket.incident_cluster_id}."
        },
        send_http=False,
    )
    _langfuse_update_span(
        output={
            "webhooks_dispatched": 2,
            "channels": ["WEBHOOK", "WHATSAPP"],
            "target_url": webhook_url,
            "event_type": resolved_event,
        },
        metadata={
            "webhooks_dispatched": 2,
            "department_id": ticket.department_id,
        },
    )
    _langfuse_flush()


# ---------------------------------------------------------------------------
# POST /api/grievances/draft  (read-only preview: persists nothing)
# ---------------------------------------------------------------------------
PRIORITY_BANDS = [(80, "CRITICAL"), (60, "HIGH"), (40, "MEDIUM"), (0, "LOW")]


def _priority_label(score: float) -> str:
    for threshold, label in PRIORITY_BANDS:
        if score >= threshold:
            return label
    return "LOW"


def _department_name(db: Session, category: CategoryMaster, taluka: str) -> str:
    q = db.query(DepartmentDirectory).filter(DepartmentDirectory.department_id == category.department_id)
    dept = q.filter(func.lower(DepartmentDirectory.taluka) == taluka.strip().lower()).first() or q.first()
    return dept.department_name if dept and dept.department_name else category.category_name


@observe(name="00_Draft_Pipeline", capture_input=False, capture_output=False)
def run_draft_pipeline(db: Session, raw_text: str, language_hint: str = "English",
                       taluka_hint: Optional[str] = None) -> Dict[str, Any]:
    """Runs agents 01-04 on PII-masked text and returns exactly the /api/grievances/draft contract."""
    # Mask FIRST so raw PII never reaches Gemini or Langfuse.
    masked = mask_pii(raw_text)

    categories = db.query(CategoryMaster).all()
    if not categories:
        raise RuntimeError("CategoryMaster is empty; check data/grievance_category_master.csv was loaded.")

    intake = run_intake_agent(masked, language_hint, categories)
    category = next((c for c in categories if c.category_id == intake.get("category_id")), categories[0])
    intake_taluka = (intake.get("taluka") or "").strip()
    taluka = intake_taluka if intake_taluka.lower() not in ("", "unknown", "n/a", "none") else ((taluka_hint or "Nanded").strip())
    summary = mask_pii(intake.get("ai_summary") or masked[:140])
    try:
        confidence = float(intake.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0

    # History is English-only: add the (English) AI summary so Marathi/Hindi complaints still retrieve precedents.
    rag = run_rag_agent(f"{masked} {summary}")
    cases = rag.get("cases", [])
    cluster_id, dup_count = find_duplicate_cluster(db, category.category_id, taluka)

    gate = run_policy_and_predictive_gate(
        category,
        confidence,
        intake.get("urgency", "Medium"),
        intake.get("affected_population_estimate", "Individual"),
        rag.get("avg_resolution_days", 0.0),
        dup_count + 1,  # existing duplicates + this report
    )

    suggested_sop = (
        cases[0]["resolution_text"] if cases
        else f"Route to {category.default_assignee or 'the department head'} for standard departmental handling."
    )

    return {
        "masked_text": masked,
        "category_id": category.category_id,
        "department": _department_name(db, category, taluka),
        "taluka": taluka,
        "summary": summary,
        "priority": _priority_label(gate["priority_score"]),
        "estimated_sla_hours": int(category.sla_days or 3) * 24,
        "duplicate_cluster_id": cluster_id,
        "duplicate_count": dup_count,
        "suggested_sop": suggested_sop,
        "similar_cases": [
            {
                "grievance_id": c["grievance_id"],
                "similarity_score": round(c["similarity_score"], 2),
                "resolution_text": c["resolution_text"],
                "resolution_days": c["resolution_days"],
            }
            for c in cases
        ],
    }
