import csv
import math
import os
import re
from datetime import datetime, timezone
from collections import Counter
from typing import Any, Dict, List

_DOCUMENTS: List[Dict[str, Any]] = []
_IDF: Dict[str, float] = {}


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", (text or "").lower())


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
        token_len = len(doc["_tokens"]) or 1
        vec = {term: (count / token_len) * _IDF[term] for term, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        doc["_vec"] = vec
        doc["_norm"] = norm


def _make_doc(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    text = (
        f"{item.get('category_id', '')} {item.get('taluka', '')} "
        f"{item.get('complaint_text', '')} {item.get('resolution_text', '')}"
    )
    tokens = _tokenize(text) or ["general"]
    return {
        "grievance_id": item.get("grievance_id", f"HIST-{idx+1:04d}"),
        "category_id": item.get("category_id", "C001"),
        "taluka": item.get("taluka", "Nanded"),
        "complaint_text": item.get("complaint_text", ""),
        "resolution_text": item.get("resolution_text", "Resolved via standard departmental SOP."),
        "resolution_days": float(item.get("resolution_days", 3.0)),
        "_tokens": tokens,
    }


def init_rag_store(seed_cases: List[Dict[str, Any]] | None = None) -> int:
    """Initialize in-memory lightweight TF-IDF vector index (low RAM for Render)."""
    global _DOCUMENTS
    _DOCUMENTS = []
    if seed_cases:
        for idx, item in enumerate(seed_cases):
            _DOCUMENTS.append(_make_doc(item, idx))
    _rebuild_index()
    return len(_DOCUMENTS)


def add_case_to_store(case: Dict[str, Any]) -> None:
    """Add or replace a resolved grievance in the in-memory TF-IDF index."""
    g_id = case.get("grievance_id")
    if g_id:
        _DOCUMENTS[:] = [d for d in _DOCUMENTS if d["grievance_id"] != g_id]
    _DOCUMENTS.append(_make_doc(case, len(_DOCUMENTS)))
    _rebuild_index()


def persist_and_index_rag_case(db, case: Dict[str, Any]) -> bool:
    """Persist a resolved grievance to PostgreSQL `rag_cases` and index it in memory."""
    from app.database import RagCase

    g_id = case.get("grievance_id")
    if not g_id:
        return False

    existing = db.query(RagCase).filter(RagCase.grievance_id == g_id).first()
    if existing:
        existing.category_id = case.get("category_id", existing.category_id)
        existing.taluka = case.get("taluka", existing.taluka)
        existing.complaint_text = case.get("complaint_text", existing.complaint_text)
        existing.resolution_text = case.get("resolution_text", existing.resolution_text)
        existing.resolution_days = float(case.get("resolution_days", existing.resolution_days))
    else:
        db.add(RagCase(
            grievance_id=g_id,
            category_id=case.get("category_id", "C001"),
            taluka=case.get("taluka", "Nanded"),
            complaint_text=case.get("complaint_text", ""),
            resolution_text=case.get("resolution_text", "Resolved via standard departmental SOP."),
            resolution_days=float(case.get("resolution_days", 3.0)),
        ))
    db.commit()
    add_case_to_store(case)
    return True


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


def index_historical_grievances(source=None) -> int:
    """
    Load historical resolved precedents from PostgreSQL `rag_cases` (preferred)
    or from an explicit list/session for tests and compatibility.
    """
    if source is None:
        try:
            from app.database import GrievanceTicket, RagCase, SessionLocal
            db = SessionLocal()
            try:
                rag_rows = db.query(RagCase).all()
                if rag_rows:
                    return index_historical_grievances(rag_rows)
                ticket_rows = db.query(GrievanceTicket).all()
                return index_historical_grievances(ticket_rows)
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
                    "category_id": getattr(item, "category_id", "C001"),
                    "taluka": getattr(item, "taluka", "Nanded"),
                    "complaint_text": getattr(item, "complaint_text", getattr(item, "raw_text", "")),
                    "resolution_text": getattr(item, "resolution_text", getattr(item, "resolution_notes", "Resolved via standard departmental SOP.")),
                    "resolution_days": getattr(item, "resolution_days", 3.0),
                })
        return init_rag_store(normalized)

    try:
        from app.database import RagCase
        rows = source.query(RagCase).all()
        return index_historical_grievances(rows)
    except Exception:
        return init_rag_store([])
