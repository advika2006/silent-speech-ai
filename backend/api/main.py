"""
FastAPI application for Silent Speech Recognition System.

Provides REST API and WebSocket endpoints for real-time
lip reading and speech recognition.
"""

import os
import sys
import json
import time
import base64
import asyncio
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from backend.inference.engine import InferenceEngine

app = FastAPI(
    title="Silent Speech Recognition API",
    description="Real-time lip reading and speech recognition system",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global inference engine
engine: Optional[InferenceEngine] = None

# Emergency phrases
EMERGENCY_PHRASES = [
    {"id": 1, "text": "Help me", "category": "emergency", "icon": "🆘"},
    {"id": 2, "text": "Call doctor", "category": "emergency", "icon": "🏥"},
    {"id": 3, "text": "Need assistance", "category": "emergency", "icon": "🤝"},
    {"id": 4, "text": "I am in pain", "category": "emergency", "icon": "💊"},
    {"id": 5, "text": "Call emergency", "category": "emergency", "icon": "🚑"},
    {"id": 6, "text": "I need water", "category": "basic", "icon": "💧"},
    {"id": 7, "text": "I need food", "category": "basic", "icon": "🍽️"},
    {"id": 8, "text": "Yes", "category": "response", "icon": "✅"},
    {"id": 9, "text": "No", "category": "response", "icon": "❌"},
    {"id": 10, "text": "Thank you", "category": "social", "icon": "🙏"},
]


class TextInput(BaseModel):
    text: str


class SuggestionRequest(BaseModel):
    text: str
    num_suggestions: int = 5


class VocabularyItem(BaseModel):
    word: str
    category: str = "custom"


# Custom vocabulary storage
custom_vocabulary: list[dict] = []


@app.on_event("startup")
async def startup_event():
    """Initialize the inference engine on startup."""
    global engine
    engine = InferenceEngine(
        device="cuda" if os.getenv("USE_GPU", "false").lower() == "true" else "cpu",
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
    )
    status = await engine.initialize()
    print(f"Engine initialization status: {status}")


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "service": "Silent Speech Recognition API",
        "version": "1.0.0",
    }


@app.get("/api/health")
async def health_check():
    """Detailed health check."""
    return {
        "status": "healthy",
        "engine_ready": engine is not None,
        "timestamp": time.time(),
    }


@app.get("/api/emergency-phrases")
async def get_emergency_phrases():
    """Get predefined emergency phrases."""
    return {"phrases": EMERGENCY_PHRASES}


@app.post("/api/correct")
async def correct_text(input_data: TextInput):
    """Correct grammar in recognized text."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    corrected = await engine.gemini_client.correct_grammar(input_data.text)
    return {"original": input_data.text, "corrected": corrected}


@app.post("/api/suggest")
async def get_suggestions(request: SuggestionRequest):
    """Get sentence completion suggestions."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    suggestions = await engine.gemini_client.complete_sentence(
        request.text, request.num_suggestions
    )
    return {"text": request.text, "suggestions": suggestions}


@app.post("/api/intent")
async def detect_intent(input_data: TextInput):
    """Detect intent of text."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    intent = await engine.gemini_client.detect_intent(input_data.text)
    return {"text": input_data.text, "intent": intent}


@app.post("/api/accept-suggestion")
async def accept_suggestion(input_data: TextInput):
    """Accept a suggestion and get corrected version."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    result = await engine.accept_suggestion(input_data.text)
    return result


@app.get("/api/vocabulary")
async def get_vocabulary():
    """Get custom vocabulary."""
    return {"vocabulary": custom_vocabulary}


@app.post("/api/vocabulary")
async def add_vocabulary(item: VocabularyItem):
    """Add word to custom vocabulary."""
    entry = {"word": item.word, "category": item.category}
    custom_vocabulary.append(entry)
    return {"status": "added", "vocabulary": custom_vocabulary}


@app.delete("/api/vocabulary/{word}")
async def remove_vocabulary(word: str):
    """Remove word from custom vocabulary."""
    global custom_vocabulary
    custom_vocabulary = [v for v in custom_vocabulary if v["word"] != word]
    return {"status": "removed", "vocabulary": custom_vocabulary}


@app.post("/api/reset")
async def reset_engine():
    """Reset the inference engine state."""
    if engine:
        engine.reset()
    return {"status": "reset"}


@app.websocket("/ws/speech")
async def websocket_speech(websocket: WebSocket):
    """
    WebSocket endpoint for real-time speech recognition.

    Receives base64-encoded video frames and returns recognition results.

    Message format (client → server):
        {"type": "frame", "data": "<base64_encoded_jpg>"}
        {"type": "reset"}
        {"type": "accept", "text": "suggestion text"}

    Message format (server → client):
        {
            "type": "result",
            "text": "recognized text",
            "suggestions": ["suggestion1", ...],
            "confidence": 0.95,
            "is_speaking": true,
            "emotion": "neutral",
            "motion_level": 0.5,
            "buffer_fill": 0.8,
            "fps": 30.0,
            "lip_detected": true,
            "lip_bbox": [x, y, w, h]
        }
    """
    await websocket.accept()
    print("WebSocket client connected")

    if engine is None:
        await websocket.send_json({"type": "error", "message": "Engine not ready"})
        await websocket.close()
        return

    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)

            if message["type"] == "frame":
                # Decode base64 image
                img_data = base64.b64decode(message["data"])
                np_arr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is None:
                    continue

                # Process frame
                result = await engine.process_frame(frame)
                result["type"] = "result"

                # Convert numpy types for JSON serialization
                response = {}
                for key, value in result.items():
                    if isinstance(value, (np.integer, np.int64)):
                        response[key] = int(value)
                    elif isinstance(value, (np.floating, np.float64)):
                        response[key] = float(value)
                    elif isinstance(value, np.ndarray):
                        response[key] = value.tolist()
                    elif isinstance(value, tuple):
                        response[key] = list(value)
                    else:
                        response[key] = value

                await websocket.send_json(response)

            elif message["type"] == "reset":
                engine.reset()
                await websocket.send_json({"type": "reset", "status": "ok"})

            elif message["type"] == "accept":
                result = await engine.accept_suggestion(message.get("text", ""))
                result["type"] = "accepted"
                await websocket.send_json(result)

    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


# Serve static frontend files if available
frontend_dist = os.path.join(PROJECT_ROOT, "frontend", "dist")
if os.path.exists(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
