import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# Point tests to an isolated temporary SQLite database before importing app modules
_TMP_DB_FILE = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_TMP_DB_PATH = _TMP_DB_FILE.name
_TMP_DB_FILE.close()

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB_PATH}"
os.environ["JWT_SECRET_KEY"] = "unit-test-jwt-secret-key-at-least-32-chars-long"
os.environ["AUTH_PEPPER"] = "unit-test-pepper"
os.environ["BCRYPT_ROUNDS"] = "4"  # fast for unit tests only
os.environ["WEBHOOK_SECRET"] = "unit-test-webhook-secret"
os.environ["GEMINI_API_KEY"] = ""  # force deterministic offline fallback

from app.database import RagCase, SessionLocal, User, WebhookLog, normalize_database_url
from app.main import app
from app.security import create_access_token, generate_salt, hash_secret, verify_secret
from app.webhooks import dispatch_webhook, sign_payload, verify_webhook_signature


@pytest.fixture(scope="module")
def client():
    with patch("app.webhooks.httpx.Client") as mock_http_client:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = '{"received": true}'
        mock_http_client.return_value.__enter__.return_value.post.return_value = mock_resp
        with TestClient(app) as tc:
            yield tc
    try:
        os.remove(_TMP_DB_PATH)
    except OSError:
        pass


# -------------------- Database URL Normalization --------------------

def test_normalize_database_url():
    assert normalize_database_url("postgres://u:p@ep-1.neon.tech/db") == (
        "postgresql+psycopg://u:p@ep-1.neon.tech/db?sslmode=require"
    )
    assert normalize_database_url("postgresql://u:p@aws-0.pooler.supabase.com:6543/postgres") == (
        "postgresql+psycopg://u:p@aws-0.pooler.supabase.com:6543/postgres?sslmode=require"
    )
    assert normalize_database_url("postgresql://u:p@localhost:5432/mydb") == (
        "postgresql+psycopg://u:p@localhost:5432/mydb"
    )
    assert normalize_database_url("sqlite:///./test.db") == "sqlite:///./test.db"


# -------------------- Salted Bcrypt Hashing --------------------

def test_salted_bcrypt_hashing():
    salt1 = generate_salt()
    salt2 = generate_salt()
    assert salt1 != salt2
    assert len(salt1) == 32

    h1 = hash_secret("1234", salt1)
    h2 = hash_secret("1234", salt2)
    assert h1 != h2
    assert h1.startswith("$2b$")
    assert verify_secret("1234", salt1, h1) is True
    assert verify_secret("1234", salt2, h1) is False  # wrong salt must fail
    assert verify_secret("9999", salt1, h1) is False  # wrong PIN must fail


# -------------------- Webhook Signing --------------------

def test_webhook_hmac_signing_and_dispatch(client):
    payload = {"event": "TICKET_CREATED", "grievance_id": "GRV-TEST-001"}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sig = sign_payload(raw)
    assert verify_webhook_signature(raw, f"sha256={sig}") is True
    assert verify_webhook_signature(raw, "sha256=invalid") is False

    with patch("app.webhooks.httpx.Client") as mock_client:
        resp = MagicMock(status_code=202, text="accepted")
        mock_post = mock_client.return_value.__enter__.return_value.post
        mock_post.return_value = resp

        entry = dispatch_webhook(
            grievance_id="GRV-TEST-001",
            event_type="TICKET_CREATED",
            target_url="https://example.org/hook",
            payload=payload,
        )
        assert entry.status_code == 202
        assert entry.delivery_status == "SUCCESS"
        assert entry.signature == sig
        sent_headers = mock_post.call_args.kwargs["headers"]
        assert sent_headers["X-Webhook-Signature"] == f"sha256={sig}"
        assert sent_headers["X-Webhook-Event"] == "TICKET_CREATED"


# -------------------- Health Check --------------------

def test_health_endpoints(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {
        "status": "online",
        "service": "HackFusion 4 Agentic Grievance Redressal API",
        "docs": "/docs",
    }
    r2 = client.get("/api/health")
    assert r2.status_code == 200
    assert r2.json()["database"] == "connected"


# -------------------- Auth, JWT & Contract Flow --------------------

def test_full_contract_flow(client):
    # 1. Signup validation errors
    bad_pin = client.post("/api/auth/signup", json={
        "name": "Test",
        "mobile_number": "9988776655",
        "taluka": "Nanded",
        "secret": "12",
    })
    assert bad_pin.status_code == 400

    # 2. Valid Citizen Signup (201)
    signup_resp = client.post("/api/auth/signup", json={
        "name": "Amit Kulkarni",
        "mobile_number": "9988776655",
        "taluka": "Nanded",
        "secret": "5678",
    })
    assert signup_resp.status_code == 201
    signup_data = signup_resp.json()
    assert signup_data["token_type"] == "bearer"
    assert signup_data["role"] == "CITIZEN"
    assert signup_data["identifier"] == "9988776655"
    citizen_token = signup_data["access_token"]

    # Confirm DB stores explicit salt + bcrypt hash (never plaintext PIN)
    db = SessionLocal()
    try:
        u = db.query(User).filter(User.mobile_number == "9988776655").first()
        assert u is not None
        assert len(u.salt) == 32
        assert u.password_hash != "5678"
        assert u.password_hash.startswith("$2b$")
    finally:
        db.close()

    # Duplicate signup returns 400
    dup = client.post("/api/auth/signup", json={
        "name": "Amit Duplicate",
        "mobile_number": "9988776655",
        "taluka": "Nanded",
        "secret": "5678",
    })
    assert dup.status_code == 400

    # 3. Login tests
    unregistered = client.post("/api/auth/login", json={
        "identifier": "9000000000",
        "role": "CITIZEN",
        "secret": "1234",
    })
    assert unregistered.status_code == 404

    wrong_pin = client.post("/api/auth/login", json={
        "identifier": "9988776655",
        "role": "CITIZEN",
        "secret": "0000",
    })
    assert wrong_pin.status_code == 401

    officer_login = client.post("/api/auth/login", json={
        "identifier": "officer@nanded.gov.in",
        "role": "OFFICER",
        "secret": "Officer@123",
    })
    assert officer_login.status_code == 200
    officer_token = officer_login.json()["access_token"]

    # 4. JWT / RBAC enforcement
    assert client.get("/api/grievances/my").status_code == 401
    assert client.get("/api/grievances/my", headers={"Authorization": "Bearer invalid.jwt.token"}).status_code == 401
    expired_token = create_access_token(1, "CITIZEN", "9988776655", "Amit", "Nanded", expires_minutes=-5)
    assert client.get("/api/grievances/my", headers={"Authorization": f"Bearer {expired_token}"}).status_code == 401
    assert client.get("/api/officer/tickets", headers={"Authorization": f"Bearer {citizen_token}"}).status_code == 403

    cit_headers = {"Authorization": f"Bearer {citizen_token}"}
    off_headers = {"Authorization": f"Bearer {officer_token}"}

    # 5. Citizen Draft (PII masking + RAG + clustering)
    draft_resp = client.post(
        "/api/grievances/draft",
        json={
            "raw_text": "Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at 9876543210.",
            "language": "en",
            "taluka": "Nanded",
        },
        headers=cit_headers,
    )
    assert draft_resp.status_code == 200
    draft = draft_resp.json()
    assert "[PHONE_REDACTED]" in draft["masked_text"]
    assert "9876543210" not in draft["masked_text"]
    assert draft["duplicate_cluster_id"]
    assert draft["suggested_sop"]
    assert isinstance(draft["similar_cases"], list)

    # 6. Citizen Submit (201)
    submit_resp = client.post(
        "/api/grievances/submit",
        json={
            "raw_text": "Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at 9876543210.",
            "masked_text": draft["masked_text"],
            "category_id": draft["category_id"],
            "department": draft["department"],
            "taluka": "Nanded",
            "summary": draft["summary"],
            "priority": draft["priority"],
            "estimated_sla_hours": draft["estimated_sla_hours"],
            "duplicate_cluster_id": draft["duplicate_cluster_id"],
            "suggested_sop": draft["suggested_sop"],
        },
        headers=cit_headers,
    )
    assert submit_resp.status_code == 201
    submitted = submit_resp.json()
    g_id = submitted["grievance_id"]
    assert g_id.startswith("GRV-")
    assert submitted["status"] == "OPEN"
    assert submitted["message"] == "Grievance submitted and routed successfully."

    # 7. Sensitive category enforces HUMAN_REVIEW and hides identity
    sens_resp = client.post(
        "/api/grievances/submit",
        json={
            "raw_text": "Public safety threat near bus stand. Contact 9988776655.",
            "category_id": "C026",
            "department": "Police / Public Safety Liaison",
            "taluka": "Nanded",
            "summary": "Immediate safety threat",
            "priority": "CRITICAL",
            "estimated_sla_hours": 24,
        },
        headers=cit_headers,
    )
    assert sens_resp.status_code == 201
    assert sens_resp.json()["status"] == "HUMAN_REVIEW"

    # 8. Citizen My Tickets
    my_resp = client.get("/api/grievances/my", headers=cit_headers)
    assert my_resp.status_code == 200
    my_data = my_resp.json()
    assert my_data["total"] == 2
    assert any(t["grievance_id"] == g_id for t in my_data["tickets"])

    # 9. Officer List & Filter
    off_resp = client.get("/api/officer/tickets?status=OPEN&taluka=Nanded", headers=off_headers)
    assert off_resp.status_code == 200
    off_data = off_resp.json()
    assert off_data["total"] >= 1
    assert any(t["grievance_id"] == g_id for t in off_data["tickets"])

    # 10. Officer Resolve Ticket -> indexes into rag_cases
    patch_resp = client.patch(
        f"/api/officer/tickets/{g_id}",
        json={
            "status": "RESOLVED",
            "resolution_notes": "Pipeline valve replaced and normal water pressure restored in Shivaji Nagar.",
        },
        headers=off_headers,
    )
    assert patch_resp.status_code == 200
    patched = patch_resp.json()
    assert patched["status"] == "RESOLVED"
    assert patched["rag_indexed"] is True

    db = SessionLocal()
    try:
        rag_row = db.query(RagCase).filter(RagCase.grievance_id == g_id).first()
        assert rag_row is not None
        assert "Pipeline valve replaced" in rag_row.resolution_text
        wh_rows = db.query(WebhookLog).filter(WebhookLog.grievance_id == g_id).all()
        assert len(wh_rows) >= 1
    finally:
        db.close()

    # 11. Citizen dispute reopens ticket for HUMAN_REVIEW
    dispute_resp = client.post(
        f"/api/grievances/{g_id}/dispute",
        json={"reason": "Low water pressure returned today."},
        headers=cit_headers,
    )
    assert dispute_resp.status_code == 200
    assert dispute_resp.json()["ticket"]["status"] == "HUMAN_REVIEW"

    # 12. Officer can inspect webhook logs
    wh_logs = client.get("/api/webhooks/logs", headers=off_headers)
    assert wh_logs.status_code == 200
    assert len(wh_logs.json()) >= 1
