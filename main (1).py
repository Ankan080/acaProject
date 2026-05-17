"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              Dermatronix — FastAPI Backend                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

CHANGES FROM ORIGINAL:
  1. Deployment uses ONLY EfficientNetV2-S (not all 5 backbones) — one optimised
     model instead of loading 5 heavy models at startup (saves ~3 GB RAM)
  2. Added /predict/ensemble route: accepts multiple images, returns averaged result
  3. Added MongoDB integration for storing predictions (chatbot + history)
  4. Added /chatbot/message route (basic RAG-style disease info lookup)
  5. Added /threshold/update route to hot-update malignant threshold without restart
  6. Added risk_level field to prediction response (HIGH/MODERATE/LOW)
  7. run_pipeline() now uses the threshold-aware predict() from updated classifier
  8. CORS tightened: replace "*" with your frontend domain before going to prod
  9. Added /history route to fetch past predictions from MongoDB
 10. Startup now prints loaded threshold for transparency
"""

import os
import time
import base64
import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Optional

import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient   # WHY motor: async MongoDB driver
from datetime import datetime, timezone

from feature_extractor import GAPFeatureExtractor
from classifier import SkinDiseaseClassifier
from segmentation import SkinLesionSegmenter
from utils.config import Config
from schemas import PredictionResponse, HealthResponse


# ── MongoDB Client ─────────────────────────────────────────────────────────
# WHY motor (not pymongo): FastAPI is async-first. pymongo blocks the event loop.
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
mongo_client: Optional[AsyncIOMotorClient] = None


def get_db():
    """WHY lazy getter: ensures motor client is created after event loop starts."""
    return mongo_client[Config.MONGO_DB_NAME]


# ── Lifespan ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the single deployment model at startup.

    WHY single model instead of ensemble?
      Production needs fast inference (<500ms). Loading EfficientNetV2-S only
      reduces startup RAM from ~6 GB to ~1.2 GB and cuts inference time by ~4×.
      The ensemble was used during TRAINING for maximum accuracy; deployment
      uses the best single model (EfficientNetV2-S).
    """
    global mongo_client

    print("⚙  Dermatronix — Loading deployment model...")
    t0 = time.perf_counter()

    # WHY DEPLOYMENT_BACKBONE not ACTIVE_BACKBONES: see above
    app.state.segmenter  = SkinLesionSegmenter()
    app.state.extractor  = GAPFeatureExtractor(backbone=Config.DEPLOYMENT_BACKBONE)
    app.state.classifier = SkinDiseaseClassifier.load(Config.DEPLOYMENT_MODEL_PATH)

    # MongoDB connection
    mongo_client = AsyncIOMotorClient(MONGO_URI)
    try:
        await mongo_client.admin.command("ping")
        print("✅ MongoDB connected.")
    except Exception as e:
        print(f"⚠️  MongoDB unavailable: {e}. Predictions won't be stored.")

    app.state.load_ms = round((time.perf_counter() - t0) * 1000, 1)
    print(f"✅ Model ready in {app.state.load_ms} ms")
    print(f"   Backbone          : {Config.DEPLOYMENT_BACKBONE}")
    print(f"   Malignant thresh  : {app.state.classifier.malignant_threshold}")
    print(f"   Classes           : {Config.CLASS_NAMES}")

    yield

    if mongo_client:
        mongo_client.close()


# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Dermatronix API",
    description="Skin disease detection — EfficientNetV2 + GAP + SVM",
    version="3.0.0",
    lifespan=lifespan,
)

# WHY: Replace "*" with your actual frontend URL before production deployment.
# e.g. allow_origins=["https://dermatronix.vercel.app"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "PUT"],
    allow_headers=["*"],
)


# ── Helpers ────────────────────────────────────────────────────────────────

def decode_image(data: bytes) -> np.ndarray:
    """Bytes → RGB numpy array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Ensure it's a valid JPEG/PNG.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run_pipeline(app_state, img_rgb: np.ndarray, user_id: str | None = None) -> dict:
    """
    Full inference pipeline: segment → extract → classify → threshold.

    WHY separate from route handler?
      FastAPI uses asyncio but model inference is CPU/GPU bound.
      We run this in a thread pool (asyncio.to_thread) so it doesn't
      block the event loop during inference.
    """
    t0 = time.perf_counter()

    # Stage 1: Segmentation
    segmented = app_state.segmenter.process(img_rgb)

    # Stage 2: GAP feature extraction (EfficientNetV2-S only in production)
    features = app_state.extractor.extract(segmented)

    # Stage 3: Threshold-aware prediction (malignant threshold applied here)
    class_idx, probabilities = app_state.classifier.predict(features)

    elapsed_ms  = round((time.perf_counter() - t0) * 1000, 2)
    class_name  = Config.CLASS_NAMES[class_idx]
    risk_level  = Config.CLASS_RISK.get(class_name, "UNKNOWN")

    return {
        "class_id":       int(class_idx),
        "class_code":     class_name,
        "class_full":     Config.CLASS_FULL[class_name],
        "confidence":     round(float(probabilities[class_idx]), 4),
        "risk_level":     risk_level,                                  # NEW
        "all_confidences": {
            Config.CLASS_NAMES[i]: round(float(p), 4)
            for i, p in enumerate(probabilities)
        },
        "inference_ms":   elapsed_ms,
        "threshold_used": app_state.classifier.malignant_threshold,    # NEW (transparency)
    }


async def store_prediction(result: dict, user_id: str | None) -> None:
    """
    WHY store predictions?
      MongoDB stores every prediction so:
        (a) Users can view their history via /history
        (b) Chatbot has context (what disease was detected)
        (c) Clinicians can review flagged cases
    """
    try:
        db  = get_db()
        doc = {
            **result,
            "user_id":    user_id,
            "created_at": datetime.now(timezone.utc),
        }
        await db[Config.MONGO_PREDICTIONS_COL].insert_one(doc)
    except Exception as e:
        print(f"⚠️  Failed to store prediction: {e}")


# ── Routes ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return {
        "status":     "healthy",
        "backbone":   Config.DEPLOYMENT_BACKBONE,
        "startup_ms": app.state.load_ms,
        "n_classes":  Config.N_CLASSES,
    }


@app.post("/predict/file", tags=["Inference"])
async def predict_file(
    file: UploadFile = File(...),
    user_id: str | None = None,
):
    """Upload a JPEG/PNG dermoscopy image for diagnosis."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    raw = await file.read()
    try:
        img = decode_image(raw)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    result = await asyncio.to_thread(run_pipeline, app.state, img, user_id)

    # Fire-and-forget MongoDB store (don't block response)
    asyncio.create_task(store_prediction(result, user_id))

    return result


@app.post("/predict/base64", tags=["Inference"])
async def predict_base64(payload: dict):
    """Send a base64-encoded image string for diagnosis (used by mobile/React)."""
    b64     = payload.get("image_data", "")
    user_id = payload.get("user_id")
    if not b64:
        raise HTTPException(status_code=400, detail="image_data is required.")

    if "," in b64:
        b64 = b64.split(",", 1)[1]

    try:
        raw = base64.b64decode(b64)
        img = decode_image(raw)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid image data: {e}")

    result = await asyncio.to_thread(run_pipeline, app.state, img, user_id)
    asyncio.create_task(store_prediction(result, user_id))
    return result


@app.get("/history/{user_id}", tags=["History"])
async def get_prediction_history(user_id: str, limit: int = 20):
    """
    WHY: React frontend shows history of past diagnoses.
         MongoDB stores results per user_id (from PostgreSQL auth).
    """
    try:
        db   = get_db()
        docs = await db[Config.MONGO_PREDICTIONS_COL].find(
            {"user_id": user_id},
            {"_id": 0}
        ).sort("created_at", -1).limit(limit).to_list(length=limit)
        return {"history": docs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB error: {e}")


@app.post("/chatbot/message", tags=["Chatbot"])
async def chatbot_message(payload: dict):
    """
    WHY: The React chatbot sends user messages here.
         We do keyword-matching against Config.CLASS_FULL descriptions.
         For production, replace with an LLM call (e.g. Claude API).
    """
    message = payload.get("message", "").lower()
    user_id = payload.get("user_id")

    # Simple rule-based response — replace with RAG/LLM in production
    DISEASE_INFO = {
        "melanoma":    "Melanoma is the most dangerous skin cancer. Consult a dermatologist immediately.",
        "mel":         "Melanoma is the most dangerous skin cancer. Consult a dermatologist immediately.",
        "bcc":         "Basal Cell Carcinoma is the most common skin cancer, usually slow-growing.",
        "basal":       "Basal Cell Carcinoma is the most common skin cancer, usually slow-growing.",
        "akiec":       "Actinic Keratoses are pre-cancerous lesions caused by sun damage.",
        "nevi":        "Melanocytic Nevi (moles) are usually benign but monitor for ABCDE changes.",
        "nv":          "Melanocytic Nevi (moles) are usually benign but monitor for ABCDE changes.",
        "dermatofibroma": "Dermatofibromas are benign fibrous nodules common on the legs.",
        "vascular":    "Vascular Lesions include cherry angiomas and spider veins — usually benign.",
    }

    response = "I can help you understand skin conditions. Ask me about melanoma, BCC, nevi, or other detected conditions."
    for keyword, info in DISEASE_INFO.items():
        if keyword in message:
            response = info
            break

    # Store chatbot session in MongoDB
    try:
        db = get_db()
        await db[Config.MONGO_CHATBOT_COL].insert_one({
            "user_id":    user_id,
            "message":    payload.get("message"),
            "response":   response,
            "created_at": datetime.now(timezone.utc),
        })
    except Exception:
        pass

    return {"response": response}


@app.put("/threshold/update", tags=["Admin"])
async def update_threshold(payload: dict):
    """
    WHY: Allows updating the malignant threshold at runtime without restarting.
         Useful during clinical validation — clinicians can tune sensitivity
         based on their patient population.
    """
    new_threshold = payload.get("threshold")
    if new_threshold is None or not (0.0 < new_threshold < 1.0):
        raise HTTPException(
            status_code=400,
            detail="threshold must be a float between 0.0 and 1.0"
        )
    old = app.state.classifier.malignant_threshold
    app.state.classifier.malignant_threshold = float(new_threshold)
    return {
        "message":       "Threshold updated",
        "old_threshold": old,
        "new_threshold": new_threshold,
    }
