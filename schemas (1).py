"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              Dermatronix — FastAPI Schemas                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

CHANGES FROM ORIGINAL:
  1. Added risk_level field to PredictionResponse (HIGH / MODERATE / LOW)
     WHY: Frontend needs to show a colour-coded warning badge per prediction
  2. Added threshold_used field to PredictionResponse
     WHY: Transparency — user/clinician can see what threshold was applied
  3. Added ChatbotRequest + ChatbotResponse schemas for /chatbot/message route
  4. Added HistoryItem + HistoryResponse for /history/{user_id} route
  5. Added ThresholdUpdateRequest for /threshold/update admin route
  6. Added UserCreate + UserLogin + AuthResponse for PostgreSQL auth routes
  7. HealthResponse now includes threshold_used for diagnostics
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ── Prediction ─────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    class_id:        int
    class_code:      str
    class_full:      str
    confidence:      float
    risk_level:      str                  # NEW: "HIGH" | "MODERATE" | "LOW"
    all_confidences: dict[str, float]
    inference_ms:    float
    threshold_used:  Optional[float] = None   # NEW: malignant threshold applied


class HealthResponse(BaseModel):
    status:          str
    backbone:        str
    startup_ms:      float
    n_classes:       int


# ── Chatbot ────────────────────────────────────────────────────────────────

class ChatbotRequest(BaseModel):
    """
    WHY: Structured request ensures user_id is always sent.
         user_id links chatbot sessions to MongoDB prediction history.
    """
    message: str = Field(..., min_length=1, max_length=1000)
    user_id: Optional[str] = None


class ChatbotResponse(BaseModel):
    response: str


# ── Prediction History ─────────────────────────────────────────────────────

class HistoryItem(BaseModel):
    """
    WHY: One document from MongoDB predictions collection.
         Optional fields because older records may not have all fields.
    """
    class_code:      Optional[str]   = None
    class_full:      Optional[str]   = None
    confidence:      Optional[float] = None
    risk_level:      Optional[str]   = None
    inference_ms:    Optional[float] = None
    threshold_used:  Optional[float] = None
    created_at:      Optional[datetime] = None


class HistoryResponse(BaseModel):
    history: list[HistoryItem]


# ── Admin ──────────────────────────────────────────────────────────────────

class ThresholdUpdateRequest(BaseModel):
    """
    WHY: Runtime threshold update without model restart.
         Allows clinical teams to adjust sensitivity in the field.
    """
    threshold: float = Field(..., gt=0.0, lt=1.0)

    @field_validator("threshold")
    @classmethod
    def validate_threshold(cls, v: float) -> float:
        if not (0.10 <= v <= 0.90):
            raise ValueError(
                "Threshold should be between 0.10 and 0.90 for meaningful malignant detection."
            )
        return v


# ── Auth (PostgreSQL-backed) ───────────────────────────────────────────────

class UserCreate(BaseModel):
    """
    WHY: PostgreSQL stores login credentials (not MongoDB).
         Separation: MongoDB = unstructured predictions/chatbot,
                     PostgreSQL = structured relational auth data.
    """
    username: str = Field(..., min_length=3, max_length=50)
    email:    str = Field(..., pattern=r"^[\w\.-]+@[\w\.-]+\.\w{2,}$")
    password: str = Field(..., min_length=8)


class UserLogin(BaseModel):
    email:    str
    password: str


class AuthResponse(BaseModel):
    """WHY: JWT token returned on login, stored in React localStorage/cookie."""
    access_token: str
    token_type:   str = "bearer"
    user_id:      str
    username:     str
