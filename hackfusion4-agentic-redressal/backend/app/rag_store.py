import csv
import math
import os
import re
from datetime import datetime, timezone
from collections import Counter
from typing import List, Dict, Any

_DOCUMENTS: List[Dict[str, Any]] = []
_IDF: Dict[str, float] = {}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def _rebuild_index() -> None:
    global _IDF
    total_docs = len(_DOCUMENTS)
    if total_docs == 0:
        _IDF = {}
        return
    df: Counter = Counter()
    for doc in _DOCUMENTS:
        df.update(set(doc["_tokens"]))
    _IDF = {
        term: math.log((total_docs + 1) / (freq + 1)) + 1.0
        for term, freq in df.items()
    }
    for doc in _DOCUMENTS:
        tf = Counter(doc["_tokens"])
        vec = {term: (count / len(doc["_tokens"])) * _IDF[term] for term, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        doc["_vec"] = vec
        doc["_norm"] = norm


def init_rag_store(seed_cases: List[Dict[str, Any]] = None) -> int:
    """Initialize in-memory lightweight vector index (uses <5 MB RAM)."""
    global _DOCUMENTS
    _DOCUMENTS = []
    if seed_cases:
        for idx, item in enumerate(seed_cases):
            text = (
                f"{item.get('category_id', '')} {item.get('taluka', '')} "
                f"{item.get('complaint_text', '')} {item.get('resolution_text', '')}"
            )
            tokens = _tokenize(text) or ["general"]
            _DOCUMENTS.append({
                "grievance_id": item.get("grievance_id", f"HIST-{idx+1:04d}"),
                "category_id": item.get("category_id", "CAT-01"),
                "taluka": item.get("taluka", "Nanded"),
                "complaint_text": item.get("complaint_text", ""),
                "resolution_text": item.get("resolution_text", "Resolved via standard departmental SOP."),
                "resolution_days": float(item.get("resolution_days", 3.0)),
                "_tokens": tokens,
            })
    _rebuild_index()
    return len(_DOCUMENTS)


def add_case_to_store(case: Dict[str, Any]) -> None:
    """Add a newly resolved grievance to the lightweight index (replaces any entry with the same id)."""
    gid = case.get("grievance_id")
    if gid:
        _DOCUMENTS[:] = [d for d in _DOCUMENTS if d["grievance_id"] != gid]
    text = (
        f"{case.get('category_id', '')} {case.get('taluka', '')} "
        f"{case.get('complaint_text', '')} {case.get('resolution_text', '')}"
    )
    tokens = _tokenize(text) or ["general"]
    _DOCUMENTS.append({
        "grievance_id": case.get("grievance_id", f"HIST-{len(_DOCUMENTS)+1:04d}"),
        "category_id": case.get("category_id", "CAT-01"),
        "taluka": case.get("taluka", "Nanded"),
        "complaint_text": case.get("complaint_text", ""),
        "resolution_text": case.get("resolution_text", "Resolved via standard departmental SOP."),
        "resolution_days": float(case.get("resolution_days", 3.0)),
        "_tokens": tokens,
    })
    _rebuild_index()


def retrieve_similar_cases(query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Return top-k most similar historical cases using cosine similarity."""
    if not _DOCUMENTS:
        return []
    q_tokens = _tokenize(query_text)
    if not q_tokens:
        return []
    q_tf = Counter(q_tokens)
    q_vec = {
        term: (count / len(q_tokens)) * _IDF.get(term, 1.0)
        for term, count in q_tf.items()
    }
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored = []
    for doc in _DOCUMENTS:
        dot = sum(q_val * doc["_vec"].get(term, 0.0) for term, q_val in q_vec.items())
        sim = dot / (q_norm * doc["_norm"])
        if sim > 0.05:
            scored.append((sim, doc))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for sim, doc in scored[:top_k]:
        results.append({
            "grievance_id": doc["grievance_id"],
            "category_id": doc["category_id"],
            "taluka": doc["taluka"],
            "complaint_text": doc["complaint_text"],
            "resolution_text": doc["resolution_text"],
            "resolution_days": doc["resolution_days"],
            "similarity_score": round(min(0.99, sim), 3),
        })
    return results

_TEXT_KEYS = ("resolution_text", "resolution_notes", "resolution_summary", "resolution", "action_taken")
_DAYS_KEYS = ("resolution_days", "resolution_time_days", "days_to_resolve", "resolution_duration_days", "resolution_time")


def _first(row: Dict[str, Any], keys, default=""):
    for k in keys:
        v = row.get(k)
        if v not in (None, ""):
            return v
    return default


def _parse_date(value):
    value = str(value or "").strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def _history_csv_path() -> str:
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    return os.path.join(base_dir, "data", "mock_grievance_history.csv")


def load_history_csv(path: str = None) -> List[Dict[str, Any]]:
    """Load RESOLVED historical cases (with their resolution text and days) from mock_grievance_history.csv."""
    path = path or _history_csv_path()
    if not os.path.exists(path):
        return []
    cases: List[Dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            status = str(row.get("status", "")).strip()
            actor = str(row.get("resolution_actor", "")).strip()
            if status in ("In Progress", "Submitted") or actor == "NOT_RESOLVED":
                continue  # unresolved cases carry no precedent
            m = re.search(r"\d+(?:\.\d+)?", str(_first(row, _DAYS_KEYS, "")))
            if m:
                days = float(m.group())
            else:
                # The dataset has no days column: derive it from submission_date -> resolution_date.
                d0, d1 = _parse_date(row.get("submission_date")), _parse_date(row.get("resolution_date"))
                days = float(max((d1 - d0).days, 0.5)) if d0 and d1 else 3.0
            cases.append({
                "grievance_id": row.get("grievance_id") or f"HIST-{len(cases)+1:04d}",
                "category_id": row.get("category_id") or "CAT-01",
                "taluka": row.get("broad_location_taluka") or row.get("taluka") or "Nanded",
                "complaint_text": row.get("complaint_text", ""),
                "resolution_text": _first(row, _TEXT_KEYS, "Resolved via standard departmental SOP."),
                "resolution_days": days,
            })
    return cases


def index_historical_grievances(source=None) -> int:
    """Startup indexer. source=None loads the 800-case history CSV (falls back to resolved DB tickets)."""
    if source is None:
        cases = load_history_csv()
        if cases:
            return init_rag_store(cases)
        try:
            from app.database import SessionLocal, GrievanceTicket
            db = SessionLocal()
            try:
                rows = db.query(GrievanceTicket).filter(
                    GrievanceTicket.status.in_(["CLOSED", "AUTO_RESOLVED"])
                ).all()
                return index_historical_grievances(rows)
            finally:
                db.close()
        except Exception:
            return init_rag_store([])

    if isinstance(source, list):
        normalized = []
        for item in source:
            if isinstance(item, dict):
                normalized.append(item)
            else:
                normalized.append({
                    "grievance_id": getattr(item, "grievance_id", ""),
                    "category_id": getattr(item, "category_id", "CAT-01"),
                    "taluka": getattr(item, "taluka", "Nanded"),
                    "complaint_text": getattr(item, "complaint_text", getattr(item, "raw_text", "")),
                    "resolution_text": getattr(item, "resolution_text", getattr(item, "resolution_notes", "Resolved via standard departmental SOP.")),
                    "resolution_days": getattr(item, "resolution_days", 3.0),
                })
        return init_rag_store(normalized)

    try:
        from app.database import GrievanceTicket
        rows = source.query(GrievanceTicket).all()
        return index_historical_grievances(rows)
    except Exception:
        return init_rag_store([])


def index_resolved_ticket(ticket, resolution_text: str) -> bool:
    """Add an officer-resolved SQLAlchemy ticket to the RAG store. Returns True if indexed (API field `rag_indexed`).

    Call this from any endpoint that marks a ticket RESOLVED/CLOSED, e.g. `rag_indexed = index_resolved_ticket(ticket, notes)`.
    """
    try:
        created = getattr(ticket, "created_at", None)
        created = created.replace(tzinfo=None) if created else None  # DB stores UTC
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        days = round(max((now - created).total_seconds() / 86400, 0.1), 1) if created else 3.0
        add_case_to_store({
            "grievance_id": ticket.grievance_id,
            "category_id": ticket.category_id,
            "taluka": ticket.taluka,
            "complaint_text": ticket.masked_text,  # masked text only, never raw
            "resolution_text": resolution_text,
            "resolution_days": days,
        })
        return True
    except Exception as e:
        print(f"[RAG] could not index resolved ticket: {e}")
        return False
