import os
import pandas as pd
from datetime import datetime, timezone
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
DATA_DIR = os.getenv("DATA_DIR", "../data")

chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
default_ef = embedding_functions.DefaultEmbeddingFunction()

collection = chroma_client.get_or_create_collection(
    name="grievance_history",
    embedding_function=default_ef
)

def _compute_resolution_days(submission_date: str, resolution_date: str) -> float:
    """Compute resolution days from submission and resolution date strings."""
    if not submission_date or not resolution_date:
        return 2.0
    try:
        d1 = datetime.fromisoformat(str(submission_date).strip())
        d2 = datetime.fromisoformat(str(resolution_date).strip())
        return round(abs((d2 - d1).total_seconds() / 86400.0), 1)
    except Exception:
        return 2.0

def index_historical_grievances():
    hist_path = os.path.join(DATA_DIR, "mock_grievance_history.csv")
    if not os.path.exists(hist_path):
        return 0
    if collection.count() > 0:
        return collection.count()

    df = pd.read_csv(hist_path).fillna("")
    ids, docs, metadatas = [], [], []
    for idx, row in df.iterrows():
        gid = str(row.get("grievance_id", f"HIST-{idx}"))
        text = str(row.get("complaint_text", ""))
        res_text = str(row.get("resolution_text", ""))
        doc = f"Complaint: {text} | Resolution: {res_text}"
        submission_date = str(row.get("submission_date", "")).strip()
        resolution_date = str(row.get("resolution_date", "")).strip()
        resolution_days = _compute_resolution_days(submission_date, resolution_date) if resolution_date else 2.0
        ids.append(gid)
        docs.append(doc)
        metadatas.append({
            "grievance_id": gid,
            "category_id": str(row.get("category_id", "")),
            "taluka": str(row.get("broad_location_taluka", row.get("taluka", ""))),
            "locality": str(row.get("broad_location_locality", row.get("locality", ""))),
            "resolution_days": resolution_days,
            "resolution_text": res_text,
            "resolved_by": str(row.get("resolution_actor", row.get("resolved_by", "HUMAN_OFFICER"))),
        })

    if ids:
        collection.add(ids=ids, documents=docs, metadatas=metadatas)
    return len(ids)

def retrieve_similar_cases(query_text: str, top_k: int = 3):
    if collection.count() == 0:
        index_historical_grievances()
    if collection.count() == 0:
        return []

    results = collection.query(query_texts=[query_text], n_results=min(top_k, collection.count()))
    cases = []
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        dist = results["distances"][0][i] if "distances" in results and results["distances"] else 0.5
        similarity = round(max(0.0, 1.0 - (dist / 2.0)), 3)
        cases.append({
            "grievance_id": meta.get("grievance_id"),
            "category_id": meta.get("category_id"),
            "taluka": meta.get("taluka"),
            "resolution_days": meta.get("resolution_days"),
            "resolution_text": meta.get("resolution_text"),
            "resolved_by": meta.get("resolved_by"),
            "similarity_score": similarity
        })
    return cases
