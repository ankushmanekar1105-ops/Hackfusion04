"""
HackFusion 4 - end-to-end smoke test (Backend Dev 2: agents + RAG).

Run from the backend/ folder with the venv active:
    python test_pipeline.py

Safe to run anywhere: it uses a throwaway SQLite DB, forces the offline keyword fallback
(no Gemini calls) and disables Langfuse, so it never touches your real data or public traces.
"""
import csv
import os
import sys
import tempfile

_TMP_DB = os.path.join(tempfile.mkdtemp(), "smoke_test.db")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient  # noqa: E402
from app import agents, rag_store  # noqa: E402
from app.main import app  # noqa: E402

agents.gemini_client = None  # force the deterministic offline pipeline

GREEN, RED, END = "\033[92m", "\033[91m", "\033[0m"
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"  [{GREEN + 'PASS' + END if cond else RED + 'FAIL' + END}] {name} {detail}")


def section(title):
    print(f"\n== {title} ==")


def _credentials():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "users_auth.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    cit = next(r for r in rows if r["role"].upper() == "CITIZEN")
    off = next(r for r in rows if r["role"].upper() == "OFFICER")
    return (
        {"role": "CITIZEN", "identifier": cit.get("mobile_number") or cit.get("identifier"), "secret": cit["secret"]},
        {"role": "OFFICER", "identifier": off.get("email") or off.get("identifier"), "secret": off["secret"]},
    )


DRAFT_KEYS = ["masked_text", "category_id", "department", "taluka", "summary", "priority",
              "estimated_sla_hours", "duplicate_cluster_id", "duplicate_count", "suggested_sop", "similar_cases"]

with TestClient(app) as c:
    cit_cred, off_cred = _credentials()
    H = {"Authorization": "Bearer " + c.post("/api/auth/login", json=cit_cred).json()["access_token"]}
    OH = {"Authorization": "Bearer " + c.post("/api/auth/login", json=off_cred).json()["access_token"]}

    def draft(text, **kw):
        r = c.post("/api/grievances/draft", headers=H, json={"raw_text": text, **kw})
        assert r.status_code == 200, r.text
        return r.json()

    def confirm(**over):
        body = {"raw_text": "Pipe leak near market Nanded water wasted", "category_id": "C003", "taluka": "Nanded",
                "ai_summary": "Pipeline leakage", "confidence": 0.92, "urgency": "High",
                "affected_population_estimate": "Neighborhood"}
        body.update(over)
        r = c.post("/api/grievances/confirm", headers=H, json=body)
        assert r.status_code == 200, r.text
        return r.json()

    # ------------------------------------------------------------------ RAG
    section("RAG store (in-memory TF-IDF)")
    docs = rag_store._DOCUMENTS
    check("indexed resolved history cases only", 0 < len(docs) <= 800 and all(d["resolution_text"] for d in docs), f"({len(docs)} cases)")
    check("resolution_days derived from dates", len({d["resolution_days"] for d in docs}) > 3)
    hits = rag_store.retrieve_similar_cases("water pipeline leakage near market", top_k=3)
    check("top-3 retrieval, sorted by similarity", 0 < len(hits) <= 3 and
          all(hits[i]["similarity_score"] >= hits[i + 1]["similarity_score"] for i in range(len(hits) - 1)))
    rag_store.add_case_to_store({"grievance_id": "TEST-ZEBRA", "category_id": "C001", "taluka": "Nanded",
                                 "complaint_text": "Zebra crossing paint faded near Vazirabad chowk",
                                 "resolution_text": "Repainted zebra crossing", "resolution_days": 1.5})
    top = rag_store.retrieve_similar_cases("zebra crossing paint faded Vazirabad", top_k=1)
    check("add_case_to_store makes a case retrievable", top and top[0]["grievance_id"] == "TEST-ZEBRA")

    # ------------------------------------------------------------------ Draft contract
    section("POST /api/grievances/draft contract")
    n_before = len(c.get("/api/grievances", headers=OH).json())
    d = draft("Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at 9876543210.", language="en", taluka="Nanded")
    check("exact contract keys, in order", list(d) == DRAFT_KEYS)
    check("phone masked", "9876543210" not in d["masked_text"] and "[PHONE_REDACTED]" in d["masked_text"])
    check("priority is a valid label", d["priority"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL"), d["priority"])
    check("similar_cases have contract keys", d["similar_cases"] and
          set(d["similar_cases"][0]) == {"grievance_id", "similarity_score", "resolution_text", "resolution_days"})
    check("draft persists nothing", len(c.get("/api/grievances", headers=OH).json()) == n_before)
    check("401 without login", c.post("/api/grievances/draft", json={"raw_text": "x"}).status_code == 401)
    check("400 on empty text", c.post("/api/grievances/draft", headers=H, json={"raw_text": "  "}).status_code == 400)

    # ------------------------------------------------------------------ Scenario 1
    section("Scenario 1: Routine Auto-Resolve (English + Marathi)")
    for text, want in [("Water supply has stopped for 4 days in Shivaji Nagar, Nanded", "C004"),
                       ("Pipe leak near the market in Bhokar, water is being wasted", "C003"),
                       ("There is a big pothole on the road near Kinwat bus stand", "C001"),
                       ("आमच्या भागात ४ दिवसांपासून पाणीपुरवठा बंद आहे", "C004"),
                       ("अनेक दिवसांपासून रस्त्यावर खड्डे आहेत", "C001")]:
        got = draft(text)["category_id"]
        check(f"categorised {want}: {text[:44]}", got == want, f"(got {got})")
    check("Marathi complaint still finds English precedents",
          len(draft("आमच्या भागात ४ दिवसांपासून पाणीपुरवठा बंद आहे")["similar_cases"]) > 0)
    t = confirm(category_id="C001", taluka="Loha", raw_text="Pothole on road in Loha. Call 9876543210")
    check("routine + confidence >= 0.85 -> AUTO_RESOLVED", t["status"] == "AUTO_RESOLVED", t["status"])
    check("masked_text is masked even for non-sensitive tickets", "9876543210" not in t["masked_text"] and "[PHONE_REDACTED]" in t["masked_text"])
    routine_id = t["grievance_id"]

    # ------------------------------------------------------------------ Scenario 2
    section("Scenario 2: Sensitive Bribe Report (PII masking + HUMAN_REVIEW)")
    text = "The clerk demanded a bribe of 5000. Phone +91 98765 43210, mail a@b.com, Aadhaar 1234 5678 9012"
    dd = draft(text)
    check("bribe maps to a sensitive category (C026)", dd["category_id"] == "C026", dd["category_id"])
    check("priority CRITICAL", dd["priority"] == "CRITICAL", dd["priority"])
    check("no raw PII in masked_text", not any(x in dd["masked_text"] for x in ("98765", "a@b.com", "1234 5678")))
    s = confirm(category_id="C026", raw_text=text, ai_summary="Threat", confidence=0.99, urgency="Critical",
                affected_population_estimate="Individual")
    check("sensitive NEVER auto-closed -> HUMAN_REVIEW", s["status"] == "HUMAN_REVIEW", s["status"])
    check("stored text masked", "98765" not in s["raw_text"] and "a@b.com" not in s["masked_text"])
    check("identity hidden", s["citizen_name"] == "PROTECTED_IDENTITY")
    low = confirm(category_id="C001", taluka="Biloli", confidence=0.60, raw_text="Pothole in Biloli")
    check("confidence < 0.85 -> HUMAN_REVIEW", low["status"] == "HUMAN_REVIEW", low["status"])
    q = agents.run_intake_agent("asdf qwerty", "English", __import__("app.database", fromlist=["x"]).SessionLocal().query(
        __import__("app.database", fromlist=["x"]).CategoryMaster).all())
    check("unrecognised text gets low confidence (0.40)", q["confidence"] < 0.85, str(q["confidence"]))

    # ------------------------------------------------------------------ Scenario 3
    section("Scenario 3: Duplicate Clustering & SLA Escalation")
    a, b, e = confirm(), confirm(), confirm()
    check("3 reports share one incident_cluster_id", a["incident_cluster_id"] == b["incident_cluster_id"] == e["incident_cluster_id"],
          a["incident_cluster_id"])
    check("each citizen keeps an individual tracking ID", len({a["grievance_id"], b["grievance_id"], e["grievance_id"]}) == 3)
    check("SLA breach risk escalated on the cluster", e["sla_breach_risk"] is True, "(" + (e["sla_risk_reason"] or "")[:70] + ")")
    dd = draft("Pipe leak near market in Nanded")
    check("draft reports duplicate_count >= 3", dd["duplicate_count"] >= 3, f'({dd["duplicate_cluster_id"]}, {dd["duplicate_count"]})')
    check("other taluka is not clustered in", draft("Pipe leak near market in Kinwat")["duplicate_cluster_id"] != a["incident_cluster_id"])

    # ------------------------------------------------------------------ Scenario 4
    section("Scenario 4: Citizen Dispute Loop")
    dp = c.post(f"/api/grievances/{routine_id}/dispute", headers=H, json={"reason": "Still not fixed"}).json()
    check("dispute reopens ticket -> HUMAN_REVIEW", dp["ticket"]["status"] == "HUMAN_REVIEW")
    n = len(rag_store._DOCUMENTS)
    r = c.post(f"/api/grievances/{routine_id}/resolve-human", headers=OH, data={"resolution_note": "Resurfaced the Loha stretch"})
    check("officer resolves ticket", r.status_code == 200 and r.json()["ticket"]["status"] == "CLOSED")
    check("resolved case added to RAG store", len(rag_store._DOCUMENTS) == n + 1)
    c.post(f"/api/grievances/{routine_id}/resolve-human", headers=OH, data={"resolution_note": "Resurfaced the Loha stretch"})
    check("re-resolving does not duplicate the RAG entry", len(rag_store._DOCUMENTS) == n + 1)
    again = draft("Pothole on road in Loha needs resurfacing")
    check("new resolution retrievable by future drafts", any(x["grievance_id"] == routine_id for x in again["similar_cases"]))

    # ------------------------------------------------------------------ Dispatcher
    section("Agent 05: action dispatcher")
    logs = c.get("/api/webhooks/logs", headers=OH).json()
    check("webhook logs written", len(logs) > 0, f"({len(logs)})")
    check("no webhook target is empty or the string 'None'",
          all(str(x["target_url"]).strip().lower() not in ("", "none", "nan") for x in logs))
    sens_logs = [x for x in logs if x["grievance_id"] == s["grievance_id"] and x["channel"] == "WHATSAPP"]
    check("identity-hiding ticket never exposes the citizen number in notifications",
          sens_logs and all("98765" not in str(x["payload"]) for x in sens_logs))

    # ------------------------------------------------------------------ Audit
    section("AI_SYSTEM audit log")
    audit = c.get(f"/api/grievances/{s['grievance_id']}", headers=OH).json()["audit_logs"]
    ai = [x for x in audit if x["actor"] == "AI_SYSTEM"]
    check("AI_SYSTEM entries exist", len(ai) > 0, f"({len(ai)})")
    check("each has model, confidence, timestamp, reasoning",
          all(x["model"] and x["confidence"] is not None and x["timestamp"] and x["reasoning"] for x in ai))

passed = sum(results)
print(f"\n{passed}/{len(results)} checks passed")
try:
    os.remove(_TMP_DB)
except OSError:
    pass
sys.exit(0 if passed == len(results) else 1)
