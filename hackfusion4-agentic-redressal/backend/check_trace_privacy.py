"""
Run BEFORE making any Langfuse trace public:
    python check_trace_privacy.py

Pushes complaints full of fake PII (phone, email, Aadhaar) through the real API and inspects every
span the Langfuse SDK would export. It captures spans in memory, so it needs no keys and sends
nothing over the network. Exit code 0 = clean, 1 = a leak was found.
"""
import csv
import json
import os
import sys
import tempfile

os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(tempfile.mkdtemp(), 'privacy_check.db')}"
os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-privacy-check"
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-privacy-check"
os.environ["LANGFUSE_HOST"] = "http://127.0.0.1:9"  # unreachable on purpose: nothing is sent
os.environ.pop("GEMINI_API_KEY", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

exporter = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))

from langfuse import Langfuse  # noqa: E402

Langfuse(public_key="pk-lf-privacy-check", secret_key="sk-lf-privacy-check",
         host="http://127.0.0.1:9", tracer_provider=provider)

from fastapi.testclient import TestClient  # noqa: E402
from app import agents  # noqa: E402
from app.main import app  # noqa: E402

agents.gemini_client = None  # deterministic offline pipeline

PHONE, EMAIL, AADHAAR = "9876543210", "ramesh.k@example.com", "1234 5678 9012"
FORBIDDEN = [PHONE, "98765 43210", EMAIL, AADHAAR, "123456789012", "HIDDEN:"]
TEXTS = {
    "C003": f"Pipe leak near market Nanded. Call {PHONE} or mail {EMAIL}",
    "C026": f"Clerk demanded a bribe. Call +91 98765 43210, mail {EMAIL}, Aadhaar {AADHAAR}",
}

with TestClient(app) as c:
    rows = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "users_auth.csv"), encoding="utf-8-sig")))
    cit = next(r for r in rows if r["role"].upper() == "CITIZEN")
    login = {"role": "CITIZEN", "identifier": cit.get("mobile_number") or cit.get("identifier"), "secret": cit["secret"]}
    H = {"Authorization": "Bearer " + c.post("/api/auth/login", json=login).json()["access_token"]}
    for cat, text in TEXTS.items():
        c.post("/api/intake/draft", headers=H, data={"raw_text": text, "language_hint": "English"})
        c.post("/api/grievances/draft", headers=H, json={"raw_text": text})
        c.post("/api/grievances/confirm", headers=H, json={
            "raw_text": text, "category_id": cat, "taluka": "Nanded", "ai_summary": "summary " + text[:40],
            "confidence": 0.95, "urgency": "High", "affected_population_estimate": "Neighborhood"})

provider.force_flush()
spans = exporter.get_finished_spans()
stages = sorted({s.name for s in spans if s.name[:2] in ("00", "01", "02", "03", "04", "05")})
print(f"Inspected {len(spans)} spans. Agent stages seen: {', '.join(stages)}")

leaks = {}
for s in spans:
    blob = json.dumps({k: str(v) for k, v in dict(s.attributes).items()}, ensure_ascii=False)
    for secret in FORBIDDEN:
        if secret in blob:
            leaks.setdefault(secret, set()).add(s.name)

if leaks:
    print("\nLEAK FOUND - do NOT make traces public yet:")
    for secret, where in leaks.items():
        print(f"  {secret!r} appears in: {', '.join(sorted(where))}")
    sys.exit(1)
print("\nCLEAN: no phone, email, Aadhaar or hidden-owner reference in any span.")
sys.exit(0)
