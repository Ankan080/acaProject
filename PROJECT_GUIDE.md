# Dermatronix — Full Project Structure & Setup Guide

## Directory Layout

```
dermatronix/
│
├── backend/                          # FastAPI Python backend
│   ├── utils/
│   │   └── config.py                 ← UPDATED
│   ├── config.py                     ← symlink or copy of utils/config.py
│   ├── segmentation.py               ← UPDATED
│   ├── feature_extractor.py          ← UPDATED
│   ├── classifier.py                 ← UPDATED
│   ├── train.py                      ← UPDATED (run in Colab)
│   ├── main.py                       ← UPDATED
│   ├── schemas.py                    ← UPDATED
│   ├── auth.py                       ← NEW (PostgreSQL JWT auth)
│   ├── requirements.txt              ← see below
│   └── saved_models/
│       ├── classifier.pkl            ← trained by train.py
│       └── efficientnetv2_deploy.pkl ← deployment model
│
├── frontend/                         # React + Tailwind
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   │   ├── ImageUploader.jsx
│   │   │   ├── PredictionResult.jsx
│   │   │   ├── VoiceInput.jsx
│   │   │   ├── Chatbot.jsx
│   │   │   └── Navbar.jsx
│   │   ├── pages/
│   │   │   ├── Home.jsx
│   │   │   ├── Login.jsx
│   │   │   ├── Register.jsx
│   │   │   └── History.jsx
│   │   ├── api/
│   │   │   └── dermatronix.js
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── tailwind.config.js
│   └── package.json
│
└── docker-compose.yml                ← MongoDB + PostgreSQL + FastAPI
```

---

## Backend requirements.txt

```
fastapi==0.111.0
uvicorn[standard]==0.29.0
python-multipart==0.0.9
torch==2.3.0
torchvision==0.18.0
opencv-python-headless==4.9.0.80
scikit-learn==1.4.2
pandas==2.2.2
numpy==1.26.4
Pillow==10.3.0
motor==3.4.0          # async MongoDB
asyncpg==0.29.0       # async PostgreSQL
python-jose[cryptography]==3.3.0   # JWT
passlib[bcrypt]==1.7.4
pydantic==2.7.1
tqdm==4.66.4
```

---

## NEW: auth.py (PostgreSQL JWT Authentication)

```python
# backend/auth.py
"""
WHY PostgreSQL for auth (not MongoDB)?
  Auth data is relational: users → sessions → predictions (foreign keys).
  PostgreSQL enforces uniqueness on email, supports transactions.
  MongoDB is used for unstructured prediction documents + chatbot logs.
"""

import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import asyncpg
from fastapi import APIRouter, HTTPException, Depends
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from passlib.context import CryptContext

from schemas import UserCreate, UserLogin, AuthResponse

router = APIRouter(prefix="/auth", tags=["Auth"])

SECRET_KEY  = os.getenv("JWT_SECRET", "change-this-in-production")
ALGORITHM   = "HS256"
EXPIRE_MINS = 60 * 24   # 24 hours

pwd_ctx   = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2    = OAuth2PasswordBearer(tokenUrl="/auth/login")
DB_URL    = os.getenv("POSTGRES_URL", "postgresql://user:pass@localhost/dermatronix")


async def get_conn():
    return await asyncpg.connect(DB_URL)


def hash_password(password: str) -> str:
    return pwd_ctx.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_ctx.verify(plain, hashed)


def create_token(user_id: str) -> str:
    expire  = datetime.now(timezone.utc) + timedelta(minutes=EXPIRE_MINS)
    payload = {"sub": user_id, "exp": expire}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


@router.post("/register", response_model=AuthResponse)
async def register(data: UserCreate):
    conn = await get_conn()
    try:
        existing = await conn.fetchrow(
            "SELECT id FROM users WHERE email = $1", data.email
        )
        if existing:
            raise HTTPException(status_code=409, detail="Email already registered.")
        hashed = hash_password(data.password)
        row    = await conn.fetchrow(
            "INSERT INTO users (username, email, password_hash) "
            "VALUES ($1, $2, $3) RETURNING id, username",
            data.username, data.email, hashed,
        )
        token = create_token(str(row["id"]))
        return AuthResponse(
            access_token=token,
            user_id=str(row["id"]),
            username=row["username"],
        )
    finally:
        await conn.close()


@router.post("/login", response_model=AuthResponse)
async def login(data: UserLogin):
    conn = await get_conn()
    try:
        row = await conn.fetchrow(
            "SELECT id, username, password_hash FROM users WHERE email = $1",
            data.email,
        )
        if not row or not verify_password(data.password, row["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid credentials.")
        token = create_token(str(row["id"]))
        return AuthResponse(
            access_token=token,
            user_id=str(row["id"]),
            username=row["username"],
        )
    finally:
        await conn.close()
```

Add `app.include_router(auth_router)` in main.py.

---

## PostgreSQL Schema (run once)

```sql
CREATE TABLE users (
    id            SERIAL PRIMARY KEY,
    username      VARCHAR(50)  UNIQUE NOT NULL,
    email         VARCHAR(255) UNIQUE NOT NULL,
    password_hash TEXT         NOT NULL,
    created_at    TIMESTAMPTZ  DEFAULT NOW()
);
```

---

## docker-compose.yml

```yaml
version: "3.9"
services:
  mongo:
    image: mongo:7
    ports: ["27017:27017"]
    volumes: ["mongo_data:/data/db"]

  postgres:
    image: postgres:16
    environment:
      POSTGRES_DB: dermatronix
      POSTGRES_USER: user
      POSTGRES_PASSWORD: pass
    ports: ["5432:5432"]
    volumes: ["pg_data:/var/lib/postgresql/data"]

  api:
    build: ./backend
    ports: ["8000:8000"]
    depends_on: [mongo, postgres]
    environment:
      MONGO_URI: mongodb://mongo:27017
      POSTGRES_URL: postgresql://user:pass@postgres/dermatronix
      JWT_SECRET: replace-with-secure-random-string

volumes:
  mongo_data:
  pg_data:
```

---

## Colab Training Commands

```bash
# Full pipeline (HAM10000 + ISIC fine-tune)
!python train.py --phase both

# Only HAM10000 (first time)
!python train.py --phase ham

# Only ISIC fine-tune (after ham phase is saved)
!python train.py --phase isic
```

---

## Summary of All Changes Per File

### config.py
- Fixed "effecientnet_b0" typo
- Added EfficientNetV2-S + DermaNet as ACTIVE_BACKBONES
- Added MALIGNANT_CLASSES + MALIGNANT_THRESHOLD (0.35)
- Added BACKBONE_DIMS + BACKBONE_RESOLUTIONS dictionaries
- Added AUGMENTATION, EARLY_STOPPING, FINE_TUNE config blocks
- Added CLASS_WEIGHTS_MODE + MANUAL_CLASS_WEIGHTS
- Added CLASS_RISK tier per disease
- Added DEPLOYMENT_BACKBONE separate from training ensemble
- Added MongoDB + PostgreSQL config constants

### feature_extractor.py
- Added EfficientNetV2-S to backbone registry (your requirement)
- Added DermaNet (ResNet50 with skin weights) support
- Fixed KeyError: b2, b4 in resolution registry but not constructor registry
- Added `extract()` single-image method (was called in main.py but missing)
- Added `unfreeze_last_n()` for fine-tune Phase 2
- Added class mismatch fix via `replace_classifier_head()`
- Added MPS device support (Apple Silicon)

### classifier.py
- Added `predict()` method (called in predict_ensemble but was missing)
- Added `class_weight="balanced"` to ALL classifiers (fixes majority-class bias)
- Changed CV metric from `accuracy` → `balanced_accuracy`
- Added `tune_malignant_threshold()` — sweeps thresholds, picks best recall
- Added `_apply_malignant_threshold()` — lowers decision boundary for mel/bcc/akiec
- Added ROC-AUC + malignant_recall to `evaluate()`
- `save()` now persists threshold + class_names (prevents silent threshold reset)
- `load()` restores threshold from saved state
- Ablation study now reports malignant recall alongside accuracy

### train.py
- Data leakage fix: train/test split BEFORE feature extraction
- Added `load_ham10000()` (was entirely missing)
- Added `load_isic_2024()` with balanced benign/malignant sampling
- Added augmentation pipeline (applied only to training images)
- Added two-phase training: HAM10000 → ISIC_2024 fine-tune
- Added EarlyStopping class (patience=8, monitors val balanced_accuracy)
- Added `--phase` CLI argument for Colab flexibility
- Malignant threshold tuning called automatically after Phase 1

### main.py
- Deployment uses single EfficientNetV2-S only (not 5 models)
- Added MongoDB (motor) integration for prediction storage
- Added `/history/{user_id}` route
- Added `/chatbot/message` route
- Added `/threshold/update` admin route
- Added `risk_level` to all prediction responses

### segmentation.py
- Added `_validate_input()` to catch corrupt/blank images
- Hair removal threshold: 10 → 15 (reduces over-masking on dark skin tones)
- GrabCut fallback now returns contrast-enhanced image (not raw)
- All output values explicitly clipped to [0, 1]

### schemas.py
- Added `risk_level` + `threshold_used` to PredictionResponse
- Added ChatbotRequest, ChatbotResponse
- Added HistoryItem, HistoryResponse
- Added ThresholdUpdateRequest with validation
- Added UserCreate, UserLogin, AuthResponse for PostgreSQL auth
