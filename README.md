# Silent Speech Recognition System

> Real-time lip reading and speech recognition using AI/ML and Computer Vision — converting silent lip movements into readable text without audio input.

## Architecture

```
Live Camera Feed
        ↓
Face Detection (MediaPipe Face Mesh - 468 landmarks)
        ↓
Lip ROI Extraction & Landmark Normalization
        ↓
CNN Feature Extraction (MobileNet-style depthwise separable convolutions)
        ↓
BiLSTM Temporal Sequence Learning
        ↓
Transformer Attention (Multi-head self-attention)
        ↓
CTC Decoder (Greedy + Beam Search)
        ↓
LLM Sentence Autocomplete (Gemini API)
        ↓
Real-Time Text Output
```

## Features

- **Real-Time Lip Tracking**: MediaPipe Face Mesh with 40 lip landmark points at 30+ FPS
- **Deep Learning Pipeline**: CNN + BiLSTM + Transformer Attention + CTC decoder
- **Smart Autocomplete**: Gemini API-powered sentence completion with context awareness
- **Beam Search Decoding**: Multiple prediction paths for improved accuracy
- **Temporal Smoothing**: Sliding window + majority voting to reduce prediction flickering
- **Emergency Mode**: Pre-defined quick phrases for urgent communication
- **Text-to-Speech**: Voice playback of recognized text
- **Accessibility**: Large text mode, dark/light themes, customizable settings
- **Multi-Language**: Support for English, Hindi, and Kannada
- **Custom Vocabulary**: Users can add frequently used words/phrases
- **Transcript History**: Full session history with confidence scores
- **Confidence Scoring**: Real-time prediction confidence display

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 19 + TypeScript + Tailwind CSS |
| Real-Time Video | WebRTC + Canvas API |
| Backend | FastAPI + WebSockets |
| AI Model | PyTorch (CNN + BiLSTM + Transformer + CTC) |
| Lip Detection | MediaPipe Face Mesh |
| Inference | ONNX Runtime (optional) |
| LLM | Gemini API |
| Communication | WebSockets (real-time bi-directional) |
| Deployment | Docker + Docker Compose |

## Project Structure

```
silent-speech-ai/
├── frontend/               # React + TypeScript + Tailwind frontend
│   ├── src/
│   │   ├── components/     # UI components (WebcamView, SuggestionPanel, etc.)
│   │   ├── hooks/          # Custom hooks (useWebSocket, useCamera)
│   │   ├── types.ts        # TypeScript type definitions
│   │   └── App.tsx         # Main application component
│   └── package.json
├── backend/                # FastAPI backend
│   ├── api/main.py         # REST + WebSocket API endpoints
│   ├── inference/engine.py # Real-time inference pipeline
│   └── requirements.txt    # Python dependencies
├── ai_model/               # Deep learning model
│   ├── models/             # Model architecture (CNN+BiLSTM+Transformer+CTC)
│   ├── preprocessing/      # Data pipeline & augmentation
│   └── training/           # Training script with CTC loss
├── realtime_engine/        # Real-time processing
│   ├── lip_tracking/       # MediaPipe lip tracker
│   ├── sequence_buffer/    # Temporal frame buffering
│   └── decoder/            # CTC beam search decoder
├── llm/                    # Language model integration
│   └── gemini/             # Gemini API client for autocomplete
├── deployment/             # Docker configuration
│   └── docker/             # Dockerfiles + nginx config
├── docker-compose.yml      # Multi-container deployment
└── README.md
```

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- Webcam access
- (Optional) Gemini API key for sentence autocomplete
- (Optional) NVIDIA GPU for faster inference

### 1. Clone & Setup

```bash
git clone https://github.com/advika2006/silent-speech-ai.git
cd silent-speech-ai

# Create environment file
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 2. Backend Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r backend/requirements.txt

# Start the backend server
uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 in your browser.

### 4. Docker Deployment

```bash
docker-compose up --build
```

Access at http://localhost:3000

## Model Training

### Using Synthetic Data (Demo)

```bash
python -m ai_model.training.trainer --data-dir data --epochs 50 --batch-size 32
```

### Using Real Datasets

Download one of these datasets:

1. **LRW (Lip Reading in the Wild)**: 500+ word classes, real-world conditions
2. **GRID**: Sentence-level, structured commands
3. **LRS2/LRS3**: Continuous speech from BBC broadcasts

Place the dataset in `data/` with `train/` and `val/` subdirectories, then run the training script.

## API Endpoints

### REST API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/api/health` | GET | Detailed health status |
| `/api/suggest` | POST | Get sentence completions |
| `/api/correct` | POST | Grammar correction |
| `/api/intent` | POST | Intent detection |
| `/api/emergency-phrases` | GET | Emergency quick phrases |
| `/api/vocabulary` | GET/POST/DELETE | Custom vocabulary |
| `/api/reset` | POST | Reset engine state |

### WebSocket API

Connect to `ws://localhost:8000/ws/speech`

**Client → Server:**
```json
{"type": "frame", "data": "<base64_jpeg>"}
{"type": "reset"}
{"type": "accept", "text": "accepted sentence"}
```

**Server → Client:**
```json
{
  "type": "result",
  "text": "HELLO",
  "suggestions": ["Hello, how are you?", "Hello there"],
  "confidence": 0.92,
  "is_speaking": true,
  "fps": 28.5,
  "lip_detected": true
}
```

## Model Architecture Details

### CNN Feature Extractor
- 4 blocks of depthwise separable convolutions (MobileNet-style)
- Channels: 1 → 32 → 64 → 128 → 256
- Adaptive average pooling + FC layer → 256-dim features

### Landmark Feature Extractor
- 3-layer MLP: 80 → 128 → 128 → 128
- Processes 40 lip landmarks (x, y) = 80 input features

### Feature Fusion
- Concatenation: CNN (256) + Landmark (128) = 384
- Linear projection → 256-dim fused features

### BiLSTM Temporal Model
- 2-layer bidirectional LSTM
- Hidden size: 256 (512 bidirectional)
- Linear projection: 512 → 256

### Transformer Attention
- 2 encoder layers, 8 attention heads
- GELU activation, 1024 FFN dimension
- Sinusoidal positional encoding

### CTC Output
- 2-layer FC: 256 → 256 → 28 (27 chars + blank)
- Beam search decoding (width=10)

## Accuracy Improvement Techniques

1. **Beam Search**: Keeps top-k predictions vs greedy single-best
2. **Temporal Smoothing**: Majority voting over sliding window
3. **Context-Aware LLM**: Gemini API corrects grammar and completes sentences
4. **Multi-Frame Sequences**: 25-frame windows capture full word patterns
5. **Data Augmentation**: Random flip, brightness, noise, temporal jitter

## License

MIT
