"""
Creates one PUBLIC Langfuse trace per demo scenario (each contains all agent stages) and prints the links.

    python run_demo_traces.py              # uses a throwaway DB, your real Langfuse keys + Gemini key from ../.env
    python run_demo_traces.py --real-db    # writes the demo tickets into your real database instead

Run `python check_trace_privacy.py` first. Anyone with a printed link can open the trace without logging in.
"""
import csv
import os
import sys
import tempfile

if "--real-db" not in sys.argv:
    os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(tempfile.mkdtemp(), 'demo_traces.db')}"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.testclient import TestClient  # noqa: E402
from app import agents  # noqa: E402  (loads ../.env)

pk = os.getenv("LANGFUSE_PUBLIC_KEY", "")
sk = os.getenv("LANGFUSE_SECRET_KEY", "")
if not pk.startswith("pk-lf-") or "..." in pk or not sk.startswith("sk-lf-") or "..." in sk:
    sys.exit("Langfuse keys are missing in .env (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST).")
if not agents.gemini_client:
    print("NOTE: no GEMINI_API_KEY found, so traces will show the offline keyword fallback, not Gemini.\n")

from langfuse import get_client  # noqa: E402
from app.main import app  # noqa: E402

SCENARIOS_URLS = []


def _credentials():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "users_auth.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    cit = next(r for r in rows if r["role"].upper() == "CITIZEN")
    off = next(r for r in rows if r["role"].upper() == "OFFICER")
    return (
        {"role": "CITIZEN", "identifier": cit.get("mobile_number") or cit.get("identifier"), "secret": cit["secret"]},
        {"role": "OFFICER", "identifier": off.get("email") or off.get("identifier"), "secret": off["secret"]},
    )


with TestClient(app) as c:
    lf = get_client()
    cit_cred, off_cred = _credentials()
    H = {"Authorization": "Bearer " + c.post("/api/auth/login", json=cit_cred).json()["access_token"]}
    OH = {"Authorization": "Bearer " + c.post("/api/auth/login", json=off_cred).json()["access_token"]}

    def submit(text, language="English"):
        """Mimics the UI: structured draft (agent 01), then citizen confirmation (agents 02-05)."""
        d = c.post("/api/intake/draft", headers=H, data={"raw_text": text, "language_hint": language}).json()["draft"]
        body = {
            "raw_text": text, "language": d.get("detected_language", language), "category_id": d["category_id"],
            "taluka": d.get("taluka", "Nanded"), "locality": d.get("locality", "Main Ward"),
            "urgency": d.get("urgency", "Medium"), "sentiment": d.get("sentiment", "Neutral"),
            "affected_population_estimate": d.get("affected_population_estimate", "Neighborhood"),
            "ai_summary": d.get("ai_summary", ""), "confidence": float(d.get("confidence", 0.9)),
        }
        return c.post("/api/grievances/confirm", headers=H, json=body).json()

    def scenario(name, description, fn):
        with lf.start_as_current_observation(as_type="span", name=name, metadata={"scenario": description}) as root:
            root.set_trace_as_public()
            outcome = fn()
            trace_id = lf.get_current_trace_id()
        lf.flush()
        try:
            url = lf.get_trace_url(trace_id=trace_id)
        except Exception:
            url = f"(open Langfuse -> Tracing -> Traces and search for '{name}')"
        SCENARIOS_URLS.append((name, outcome, url))
        print(f"{name}\n  result: {outcome}\n  public trace: {url}\n")

    tickets = {}

    def s1():
        t = submit("आमच्या भागात ४ दिवसांपासून पाणीपुरवठा बंद आहे", "Marathi")
        tickets["routine"] = t["grievance_id"]
        return f"status={t['status']} category={t['category_id']} priority_score={t['priority_score']}"

    def s2():
        t = submit("The clerk at the tehsil office demanded a bribe of 5000 rupees. "
                   "My phone is 9876543210, email ramesh.k@example.com. Please keep my identity hidden.")
        return f"status={t['status']} (must be HUMAN_REVIEW) identity={t['citizen_name']}"

    def s3():
        last = None
        for _ in range(3):
            last = submit("Pipe leak near the market in Nanded, water is being wasted for two days")
        return (f"cluster={last['incident_cluster_id']} sla_breach_risk={last['sla_breach_risk']} "
                f"status={last['status']}")

    def s4():
        gid = tickets["routine"]
        d = c.post(f"/api/grievances/{gid}/dispute", headers=H, json={"reason": "Water is still not restored"}).json()
        r = c.post(f"/api/grievances/{gid}/resolve-human", headers=OH,
                   data={"resolution_note": "Valve replaced and pressure restored."}).json()
        return f"after dispute={d['ticket']['status']}, after officer resolution={r['ticket']['status']}"

    scenario("Demo_Scenario_1_Routine_AutoResolve", "Routine Marathi water complaint", s1)
    scenario("Demo_Scenario_2_Sensitive_HumanReview", "Sensitive bribe report with PII", s2)
    scenario("Demo_Scenario_3_Duplicate_Cluster_SLA", "Three duplicate reports -> cluster + SLA escalation", s3)
    scenario("Demo_Scenario_4_Citizen_Dispute_Loop", "Citizen disputes, officer resolves, RAG learns", s4)

print("=" * 70)
print("Open every link in an Incognito window to confirm it loads without logging in.")
print("Submit the link(s) in PROJECT_TASK_TRACKER.md (item 5.6) and the README.")
