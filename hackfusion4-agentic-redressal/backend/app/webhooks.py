import hashlib
import hmac
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import httpx
from sqlalchemy.orm import Session

from app.database import SessionLocal, WebhookLog

logger = logging.getLogger(__name__)

WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "")
DEFAULT_MOCK_WEBHOOK_URL = os.getenv(
    "DEFAULT_MOCK_WEBHOOK_URL",
    "http://127.0.0.1:8000/api/webhooks/mock-receiver",
)
WEBHOOK_TIMEOUT_SECONDS = float(os.getenv("WEBHOOK_TIMEOUT_SECONDS", "5.0"))


def sign_payload(payload_bytes: bytes, secret: str | None = None) -> str:
    """Compute hex-encoded HMAC-SHA256 signature for an outbound webhook payload."""
    signing_key = (WEBHOOK_SECRET if secret is None else secret).encode("utf-8")
    return hmac.new(signing_key, payload_bytes, hashlib.sha256).hexdigest()


def verify_webhook_signature(payload_bytes: bytes, signature: str, secret: str | None = None) -> bool:
    """Verify an HMAC-SHA256 webhook signature in constant time."""
    if not signature:
        return False
    expected = sign_payload(payload_bytes, secret)
    return hmac.compare_digest(expected, signature.removeprefix("sha256="))


def dispatch_webhook(
    grievance_id: str,
    event_type: str,
    target_url: Optional[str],
    payload: Dict[str, Any],
    channel: str = "WEBHOOK",
    db: Optional[Session] = None,
    send_http: bool = True,
) -> WebhookLog:
    """
    Deliver a signed outbound HTTP POST webhook and persist the delivery outcome
    in `webhook_logs`. Safe to call inside a request or as a FastAPI BackgroundTask.
    """
    owns_session = db is None
    session = db if db is not None else SessionLocal()

    resolved_url = (target_url or "").strip() or DEFAULT_MOCK_WEBHOOK_URL
    body_bytes = json.dumps(payload, default=str, separators=(",", ":")).encode("utf-8")
    signature = sign_payload(body_bytes)

    status_code = 0
    delivery_status = "PENDING"
    response_body = ""
    attempts = 1

    if send_http and resolved_url.startswith(("http://", "https://")):
        headers = {
            "Content-Type": "application/json",
            "X-Webhook-Event": event_type,
            "X-Grievance-Id": grievance_id,
            "X-Webhook-Signature": f"sha256={signature}",
        }
        try:
            with httpx.Client(timeout=WEBHOOK_TIMEOUT_SECONDS) as client:
                resp = client.post(resolved_url, content=body_bytes, headers=headers)
            status_code = resp.status_code
            response_body = (resp.text or "")[:1000]
            delivery_status = "SUCCESS" if 200 <= status_code < 300 else "FAILED"
        except Exception as exc:
            status_code = 0
            response_body = f"Delivery error: {type(exc).__name__}: {exc}"[:1000]
            delivery_status = "FAILED"
            logger.warning("Webhook delivery failed for %s (%s): %s", grievance_id, event_type, exc)
    else:
        status_code = 200
        delivery_status = "SIMULATED"
        response_body = "Simulated non-HTTP channel notification recorded."

    log_entry = WebhookLog(
        grievance_id=grievance_id,
        event_type=event_type,
        target_url=resolved_url,
        channel=channel,
        payload=payload,
        status_code=status_code,
        delivery_status=delivery_status,
        response_body=response_body,
        attempt_count=attempts,
        signature=signature,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    try:
        session.add(log_entry)
        session.commit()
        session.refresh(log_entry)
        return log_entry
    finally:
        if owns_session:
            session.close()
