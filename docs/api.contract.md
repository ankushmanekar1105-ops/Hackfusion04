API Contract — Nanded District Grievance Portal
Base URL (Local): http://127.0.0.1:8000/api
Base URL (Production): https://hackfusion04.onrender.com/api
Interactive Docs (Swagger): /docs
Global Conventions
Headers
Public routes: Content-Type: application/json
Protected routes: Content-Type: application/json and Authorization: Bearer <access_token>
Standard Error Format
All error responses return a JSON object with a detail message:

{
  "detail": "Clear human-readable error message"
}
HTTP Status Codes
Status Code
Meaning
200 / 201
Success
400
Bad request / validation business rule failed
401
Missing, invalid, or expired Bearer token
403
Logged in, but wrong role (e.g., Citizen calling an Officer endpoint)
404
Resource not found
422
Request JSON is missing a required field or wrong type
500
Unexpected server error

1. Authentication
POST /api/auth/signup
Register a new Citizen account. (Officers cannot self-register.)

Auth: None
Request Body:

{
  "name": "Amit Kulkarni",
  "mobile_number": "9988776655",
  "taluka": "Nanded",
  "secret": "5678"
}

Success Response (201 Created):

{
  "access_token": "eyJhbGciOi...",
  "token_type": "bearer",
  "role": "CITIZEN",
  "identifier": "9988776655",
  "name": "Amit Kulkarni",
  "taluka": "Nanded"
}

Common Errors: 400 (Mobile number already registered or PIN is not 4 digits)
POST /api/auth/login
Log in as a Citizen (mobile number + 4-digit PIN) or Nodal Officer (email + password).

Auth: None
Request Body (Citizen):

{
  "identifier": "9876543210",
  "role": "CITIZEN",
  "secret": "1234"
}

Request Body (Officer):

{
  "identifier": "officer@nanded.gov.in",
  "role": "OFFICER",
  "secret": "Officer@123"
}

Success Response (200 OK):

{
  "access_token": "eyJhbGciOi...",
  "token_type": "bearer",
  "role": "CITIZEN",
  "identifier": "9876543210",
  "name": "Rahul Patil",
  "taluka": "Nanded"
}

Common Errors: 401 (Invalid PIN/password), 404 (Mobile number not registered)
2. Citizen Grievance Flow
POST /api/grievances/draft
Run the Intake & PII Masking, RAG Precedent, Duplicate Clustering, and SLA Risk agents to generate a structured preview before final submission.

Auth: Required (CITIZEN)
Request Body:

{
  "raw_text": "Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at 9876543210.",
  "language": "en",
  "taluka": "Nanded"
}

Success Response (200 OK):

{
  "masked_text": "Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at [PHONE_REDACTED].",
  "category_id": "CAT-WATER",
  "department": "Water Supply & Sanitation",
  "taluka": "Nanded",
  "summary": "Four-day disruption in municipal water supply in Shivaji Nagar.",
  "priority": "HIGH",
  "estimated_sla_hours": 24,
  "duplicate_cluster_id": "CLUST-2026-014",
  "duplicate_count": 3,
  "suggested_sop": "Dispatch zonal valve inspection team and arrange interim tanker supply.",
  "similar_cases": [
    {
      "grievance_id": "HIST-0012",
      "similarity_score": 0.84,
      "resolution_text": "Main feeder valve repaired within 48 hours.",
      "resolution_days": 2.0
    }
  ]
}

Common Errors: 401 (Not logged in), 422 (raw_text missing)
POST /api/grievances/submit
Persist the reviewed grievance ticket in the database, trigger officer notifications/webhooks, and log the audit trail.

Auth: Required (CITIZEN)
Request Body:

{
  "raw_text": "Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at 9876543210.",
  "masked_text": "Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at [PHONE_REDACTED].",
  "category_id": "CAT-WATER",
  "department": "Water Supply & Sanitation",
  "taluka": "Nanded",
  "summary": "Four-day disruption in municipal water supply in Shivaji Nagar.",
  "priority": "HIGH",
  "estimated_sla_hours": 24,
  "duplicate_cluster_id": "CLUST-2026-014",
  "suggested_sop": "Dispatch zonal valve inspection team and arrange interim tanker supply."
}

Success Response (201 Created):

{
  "grievance_id": "GRV-2026-0042",
  "status": "OPEN",
  "priority": "HIGH",
  "department": "Water Supply & Sanitation",
  "taluka": "Nanded",
  "sla_deadline": "2026-12-19T22:30:00Z",
  "created_at": "2026-12-18T22:30:00Z",
  "message": "Grievance submitted and routed successfully."
}

Common Errors: 401 (Not logged in), 422 (Missing required fields)
GET /api/grievances/my
Fetch all tickets submitted by the currently logged-in Citizen.

Auth: Required (CITIZEN)
Request Body: None
Success Response (200 OK):

{
  "total": 1,
  "tickets": [
    {
      "grievance_id": "GRV-2026-0042",
      "summary": "Four-day disruption in municipal water supply in Shivaji Nagar.",
      "masked_text": "Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at [PHONE_REDACTED].",
      "department": "Water Supply & Sanitation",
      "taluka": "Nanded",
      "priority": "HIGH",
      "status": "OPEN",
      "sla_deadline": "2026-12-19T22:30:00Z",
      "resolution_notes": "",
      "created_at": "2026-12-18T22:30:00Z"
    }
  ]
}
3. Nodal Officer / Admin Flow
GET /api/officer/tickets
List all grievances across the district with optional filters.

Auth: Required (OFFICER)
Query Parameters (all optional): status (OPEN, IN_PROGRESS, RESOLVED), taluka (e.g., Nanded, Ardhapur), priority (LOW, MEDIUM, HIGH, CRITICAL), department (e.g., Water Supply & Sanitation)
Example Request: GET /api/officer/tickets?status=OPEN&taluka=Nanded
Success Response (200 OK):

{
  "total": 1,
  "tickets": [
    {
      "grievance_id": "GRV-2026-0042",
      "citizen_name": "Rahul Patil",
      "citizen_mobile": "9876543210",
      "summary": "Four-day disruption in municipal water supply in Shivaji Nagar.",
      "masked_text": "Water supply has stopped for 4 days in Shivaji Nagar, Nanded. Call me at [PHONE_REDACTED].",
      "category_id": "CAT-WATER",
      "department": "Water Supply & Sanitation",
      "taluka": "Nanded",
      "priority": "HIGH",
      "status": "OPEN",
      "duplicate_cluster_id": "CLUST-2026-014",
      "suggested_sop": "Dispatch zonal valve inspection team and arrange interim tanker supply.",
      "sla_deadline": "2026-12-19T22:30:00Z",
      "resolution_notes": "",
      "created_at": "2026-12-18T22:30:00Z"
    }
  ]
}

Common Errors: 401 (Not logged in), 403 (Citizen attempting officer access)
PATCH /api/officer/tickets/{grievance_id}
Update a ticket's status and add officer resolution notes. When marked RESOLVED, the backend indexes the resolution into the RAG store.

Auth: Required (OFFICER)
Path Parameter: grievance_id (e.g., GRV-2026-0042)
Request Body:

{
  "status": "RESOLVED",
  "resolution_notes": "Pipeline valve replaced and normal water pressure restored in Shivaji Nagar."
}

Success Response (200 OK):

{
  "grievance_id": "GRV-2026-0042",
  "status": "RESOLVED",
  "resolution_notes": "Pipeline valve replaced and normal water pressure restored in Shivaji Nagar.",
  "updated_at": "2026-12-19T10:15:00Z",
  "rag_indexed": true
}

Common Errors: 401 (Not logged in), 403 (Not an Officer), 404 (Ticket ID not found)
4. Health Check
GET /
Simple status check for Render uptime monitoring.

Auth: None
Success Response (200 OK):

{
  "status": "online",
  "service": "HackFusion 4 Agentic Grievance Redressal API",
  "docs": "/docs"
}
Team Workflow Notes
Backend Dev 1 (Core API & Data): Create matching Pydantic request/response models and routes (auth, grievances, officer) backed by PostgreSQL.
Backend Dev 2 (AI Agents & RAG): Ensure the agent pipeline returns the exact fields shown in POST /api/grievances/draft.
Frontend Dev (UI & Integration): Use these JSON examples as temporary mock data in api.js to build the UI in parallel; switch USE_MOCK = false once the backend routes are live.

