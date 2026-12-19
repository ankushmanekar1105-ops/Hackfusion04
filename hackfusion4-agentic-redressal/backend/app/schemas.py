from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# -------------------- Auth Schemas --------------------

class SignupRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    mobile_number: str = Field(..., min_length=1, max_length=20)
    taluka: str = Field(default="Nanded", max_length=100)
    secret: str = Field(..., min_length=1, max_length=128)


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=1, max_length=255)
    role: str = Field(..., description="CITIZEN or OFFICER")
    secret: str = Field(..., min_length=1, max_length=128)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    identifier: str
    name: str
    taluka: str


# -------------------- Citizen Grievance Schemas --------------------

class SimilarCaseSchema(BaseModel):
    grievance_id: str
    similarity_score: float
    resolution_text: str
    resolution_days: float


class GrievanceDraftRequest(BaseModel):
    raw_text: str = Field(..., min_length=1)
    language: str = Field(default="en")
    taluka: str = Field(default="Nanded")


class GrievanceDraftResponse(BaseModel):
    masked_text: str
    category_id: str
    department: str
    taluka: str
    summary: str
    priority: str
    estimated_sla_hours: int
    duplicate_cluster_id: str
    duplicate_count: int
    suggested_sop: str
    similar_cases: List[SimilarCaseSchema] = Field(default_factory=list)


class GrievanceSubmitRequest(BaseModel):
    raw_text: str = Field(..., min_length=1)
    masked_text: Optional[str] = None
    category_id: str = Field(..., min_length=1)
    department: str = Field(..., min_length=1)
    taluka: str = Field(default="Nanded")
    summary: str = Field(..., min_length=1)
    priority: str = Field(default="MEDIUM")
    estimated_sla_hours: int = Field(default=72, ge=1)
    duplicate_cluster_id: Optional[str] = None
    suggested_sop: Optional[str] = None
    language: Optional[str] = "English"
    locality: Optional[str] = "Main Ward"


class GrievanceSubmitResponse(BaseModel):
    grievance_id: str
    status: str
    priority: str
    department: str
    taluka: str
    sla_deadline: str
    created_at: str
    message: str = "Grievance submitted and routed successfully."


class CitizenTicketItem(BaseModel):
    grievance_id: str
    summary: str
    masked_text: str
    department: str
    taluka: str
    priority: str
    status: str
    sla_deadline: Optional[str] = None
    resolution_notes: str = ""
    created_at: str


class CitizenTicketListResponse(BaseModel):
    total: int
    tickets: List[CitizenTicketItem]


# -------------------- Officer Schemas --------------------

class OfficerTicketItem(BaseModel):
    grievance_id: str
    citizen_name: str
    citizen_mobile: str
    summary: str
    masked_text: str
    category_id: str
    department: str
    taluka: str
    priority: str
    status: str
    duplicate_cluster_id: Optional[str] = None
    suggested_sop: str = ""
    sla_deadline: Optional[str] = None
    resolution_notes: str = ""
    created_at: str


class OfficerTicketListResponse(BaseModel):
    total: int
    tickets: List[OfficerTicketItem]


TicketUpdateStatus = Literal["OPEN", "IN_PROGRESS", "RESOLVED", "HUMAN_REVIEW", "CLOSED"]


class OfficerTicketUpdateRequest(BaseModel):
    status: TicketUpdateStatus
    resolution_notes: str = Field(default="")


class OfficerTicketUpdateResponse(BaseModel):
    grievance_id: str
    status: str
    resolution_notes: str
    updated_at: str
    rag_indexed: bool


# -------------------- Auxiliary Schemas --------------------

class DisputeRequest(BaseModel):
    reason: str = Field(..., min_length=1)


class HealthResponse(BaseModel):
    status: str
    service: str
    docs: str
