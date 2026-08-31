import math
import string
import webbrowser
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Set, Tuple

import uvicorn
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# ==============================================================================
# 1. DOMAIN SCHEMAS
# ==============================================================================

class SentimentLabel(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    UNSURE = "UNSURE"
    AWAITING = "AWAITING INPUT"

class EmotionVector(BaseModel):
    joy: int = Field(ge=0, le=100)
    anger: int = Field(ge=0, le=100)
    sadness: int = Field(ge=0, le=100)
    fear: int = Field(ge=0, le=100)
    calm: int = Field(ge=0, le=100)

class AnalysisRequest(BaseModel):
    text: str = Field(..., max_length=1000, description="Input text to analyze")
    alpha: float = Field(default=1.0, ge=0.1, le=5.0)
    threshold: float = Field(default=0.55, ge=0.50, le=0.95)

class AnalysisResponse(BaseModel):
    label: SentimentLabel
    confidence: int = Field(ge=0, le=100)
    status: str
    pos_score: float
    neg_score: float
    emotions: EmotionVector

# ==============================================================================
# 2. SENTIMENT & EMOTION ENGINE
# ==============================================================================

EMOTION_LEXICON: Dict[str, List[str]] = {
    "joy": ["love", "brilliant", "great", "excellent", "fast", "fantastic", "wonderful", "amazing", "joy", "fun", "best", "delighted", "happy", "awesome", "perfect", "good", "nice", "enjoy"],
    "anger": ["terrible", "annoyed", "horrible", "worst", "rude", "garbage", "pathetic", "frustrating", "hate", "useless", "angry", "furious", "mad", "disgusting", "trash"],
    "sadness": ["disappointed", "depressing", "dull", "boring", "miserable", "tragic", "upsetting", "broken", "sad", "unhappy", "cry", "lonely"],
    "fear": ["crashing", "errors", "unusable", "broken", "warning", "caution", "risk", "danger", "scared", "afraid", "panic", "worried"],
    "calm": ["standard", "operates", "described", "manual", "basic", "components", "box", "ok", "fine", "normal"]
}

TRAINING_SET: List[Tuple[str, str]] = [
    ("I absolutely love this product, it works brilliantly!", "positive"),
    ("Great quality, excellent support, and fast delivery.", "positive"),
    ("Fantastic performance! Highly recommended to everyone.", "positive"),
    ("Wonderful experience, very pleased with the outcome.", "positive"),
    ("Superb craftmanship and amazing attention to detail.", "positive"),
    ("Not bad at all, actually quite good and impressive.", "positive"),
    ("Awesome feature, easy to use and super helpful.", "positive"),
    ("Terrible service, completely disappointed and annoyed.", "negative"),
    ("Horrible quality, stopped working after one day.", "negative"),
    ("Awful experience, waste of time and money.", "negative"),
    ("Very bad product, broken on arrival, do not buy.", "negative"),
    ("Worst customer care ever, rude and useless.", "negative"),
    ("Not good, not worth the money at all.", "negative"),
    ("Very disappointing and poorly designed.", "negative"),
    ("The package arrived yesterday in standard box.", "neutral"),
    ("It operates as described in the user manual.", "neutral")
]

@dataclass
class NaiveBayesAgent:
    alpha: float = 1.0
    confidence_threshold: float = 0.55
    pos_counts: Dict[str, int] = field(default_factory=dict)
    neg_counts: Dict[str, int] = field(default_factory=dict)
    pos_docs: int = 0
    neg_docs: int = 0
    vocabulary: Set[str] = field(default_factory=set)

    def train(self, data: List[Tuple[str, str]]) -> None:
        self.pos_counts.clear()
        self.neg_counts.clear()
        self.vocabulary.clear()
        self.pos_docs = 0
        self.neg_docs = 0

        for text, label in data:
            feats = self._extract_features(text)
            if label == "positive":
                self.pos_docs += 1
                for f in feats:
                    self.pos_counts[f] = self.pos_counts.get(f, 0) + 1
                    self.vocabulary.add(f)
            elif label == "negative":
                self.neg_docs += 1
                for f in feats:
                    self.neg_counts[f] = self.neg_counts.get(f, 0) + 1
                    self.vocabulary.add(f)

    def _extract_features(self, text: str) -> List[str]:
        if not text:
            return []
        cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
        words = cleaned.split()
        if not words:
            return []

        features: List[str] = []
        negations = {"not", "no", "never", "without", "neither", "nor", "n't"}

        for i, w in enumerate(words):
            features.append(w)
            if w in negations and i + 1 < len(words):
                features.append(f"NOT_{words[i+1]}")
            if i + 1 < len(words):
                features.append(f"{words[i]}_{words[i+1]}")

        return features

    def analyze(self, text: str, alpha: float | None = None, threshold: float | None = None) -> AnalysisResponse:
        current_alpha = alpha if alpha is not None else self.alpha
        current_thresh = threshold if threshold is not None else self.confidence_threshold

        if not text or not text.strip():
            return AnalysisResponse(
                label=SentimentLabel.AWAITING,
                confidence=0,
                status="empty",
                pos_score=0.0,
                neg_score=0.0,
                emotions=EmotionVector(joy=0, anger=0, sadness=0, fear=0, calm=100)
            )

        feats = self._extract_features(text)
        if not feats:
            return AnalysisResponse(
                label=SentimentLabel.AWAITING,
                confidence=0,
                status="empty",
                pos_score=0.0,
                neg_score=0.0,
                emotions=EmotionVector(joy=0, anger=0, sadness=0, fear=0, calm=100)
            )

        v_size = max(len(self.vocabulary), 1)
        total_pos_words = sum(self.pos_counts.values()) + (current_alpha * v_size)
        total_neg_words = sum(self.neg_counts.values()) + (current_alpha * v_size)

        total_docs = max(self.pos_docs + self.neg_docs, 1)
        log_prob_pos = math.log((self.pos_docs + current_alpha) / (total_docs + (2 * current_alpha)))
        log_prob_neg = math.log((self.neg_docs + current_alpha) / (total_docs + (2 * current_alpha)))

        known_feats = 0
        for f in feats:
            p_cnt = self.pos_counts.get(f, 0)
            n_cnt = self.neg_counts.get(f, 0)
            if p_cnt > 0 or n_cnt > 0:
                known_feats += 1

            log_prob_pos += math.log((p_cnt + current_alpha) / total_pos_words)
            log_prob_neg += math.log((n_cnt + current_alpha) / total_neg_words)

        max_log = max(log_prob_pos, log_prob_neg)
        exp_pos = math.exp(log_prob_pos - max_log)
        exp_neg = math.exp(log_prob_neg - max_log)

        prob_pos = exp_pos / (exp_pos + exp_neg)
        prob_neg = exp_neg / (exp_pos + exp_neg)

        if known_feats == 0 or max(prob_pos, prob_neg) < current_thresh:
            status = "unsure"
            label = SentimentLabel.UNSURE
            confidence = round(max(prob_pos, prob_neg) * 100) if known_feats > 0 else 50
        elif prob_pos > prob_neg:
            status = "positive"
            label = SentimentLabel.POSITIVE
            confidence = round(prob_pos * 100)
        else:
            status = "negative"
            label = SentimentLabel.NEGATIVE
            confidence = round(prob_neg * 100)

        emotions = self._compute_emotions(text, status)

        return AnalysisResponse(
            label=label,
            confidence=confidence,
            status=status,
            pos_score=round(prob_pos * 100, 1),
            neg_score=round(prob_neg * 100, 1),
            emotions=emotions
        )

    def _compute_emotions(self, text: str, status: str) -> EmotionVector:
        words = text.lower().split()
        scores = {"joy": 0, "anger": 0, "sadness": 0, "fear": 0, "calm": 1}

        for w in words:
            for emo, keywords in EMOTION_LEXICON.items():
                if w in keywords:
                    scores[emo] += 2

        if status == "positive":
            scores["joy"] += 3
        elif status == "negative":
            scores["anger"] += 2
            scores["sadness"] += 2

        total = sum(scores.values())
        return EmotionVector(
            joy=round((scores["joy"] / total) * 100),
            anger=round((scores["anger"] / total) * 100),
            sadness=round((scores["sadness"] / total) * 100),
            fear=round((scores["fear"] / total) * 100),
            calm=round((scores["calm"] / total) * 100)
        )

agent = NaiveBayesAgent()
agent.train(TRAINING_SET)

# ==============================================================================
# 3. FASTAPI SERVER
# ==============================================================================

app = FastAPI(title="Sentiment Agent API")

@app.post("/api/v1/analyze", response_model=AnalysisResponse)
async def analyze_sentiment(payload: AnalysisRequest) -> AnalysisResponse:
    try:
        return agent.analyze(text=payload.text, alpha=payload.alpha, threshold=payload.threshold)
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))

@app.get("/", response_class=HTMLResponse)
async def root() -> str:
    return HTML_CONTENT

# ==============================================================================
# 4. CLEAN FRONTEND INTERFACE
# ==============================================================================

HTML_CONTENT = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Sentiment Agent v2.0</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Inter:wght@300;400;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-dark: #050811;
            --glass-bg: rgba(13, 20, 36, 0.88);
            --border-glow: rgba(56, 189, 248, 0.35);
            --pos-color: #10b981;
            --neg-color: #ef4444;
            --unsure-color: #a855f7;
            --cyan-glow: #06b6d4;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-dark);
            color: #f8fafc;
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            overflow-x: hidden;
        }

        #canvas-3d {
            position: fixed;
            top: 0; left: 0;
            width: 100vw; height: 100vh;
            z-index: 1;
            pointer-events: none;
        }

        .app-container {
            position: relative;
            z-index: 10;
            width: 100%;
            max-width: 1050px;
            margin: 0 auto;
            padding: 2rem 1.25rem;
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 1.5rem;
        }

        .header { grid-column: 1 / -1; text-align: center; margin-bottom: 0.5rem; }
        .header h1 {
            font-family: 'Orbitron', sans-serif;
            font-size: 2.2rem;
            letter-spacing: 2px;
            background: linear-gradient(135deg, #38bdf8, #a855f7, #10b981);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .header p { color: #94a3b8; font-size: 0.85rem; margin-top: 6px; }

        .glass-card {
            background: var(--glass-bg);
            backdrop-filter: blur(16px);
            border: 1px solid var(--border-glow);
            border-radius: 20px;
            padding: 1.5rem;
            box-shadow: 0 20px 50px rgba(0,0,0,0.6);
            width: 100%;
        }

        .card-title {
            font-family: 'Orbitron', sans-serif;
            font-size: 1rem;
            color: #38bdf8;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        textarea {
            width: 100%;
            height: 140px;
            background: rgba(15, 23, 42, 0.95);
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 12px;
            color: #f8fafc;
            padding: 0.85rem;
            font-size: 0.95rem;
            resize: none;
            outline: none;
        }
        textarea:focus { border-color: #38bdf8; }

        .btn-action {
            background: rgba(56, 189, 248, 0.15);
            border: 1px solid #38bdf8;
            color: #38bdf8;
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 0.78rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
            white-space: nowrap;
        }
        .btn-action:hover { background: #38bdf8; color: #000; }

        .status-badge {
            display: inline-block;
            font-family: 'Orbitron', sans-serif;
            font-size: 1.3rem;
            font-weight: 700;
            padding: 8px 18px;
            border-radius: 12px;
            text-transform: uppercase;
            margin-bottom: 1rem;
        }

        .status-positive { background: rgba(16, 185, 129, 0.2); color: var(--pos-color); border: 1px solid var(--pos-color); }
        .status-negative { background: rgba(239, 68, 68, 0.2); color: var(--neg-color); border: 1px solid var(--neg-color); }
        .status-unsure   { background: rgba(168, 85, 247, 0.2); color: var(--unsure-color); border: 1px solid var(--unsure-color); }
        .status-empty    { background: rgba(148, 163, 184, 0.1); color: #94a3b8; border: 1px solid #64748b; }

        .slider-group { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 1rem; }
        .slider-box { font-size: 0.78rem; color: #94a3b8; }
        .slider-box input { width: 100%; margin-top: 4px; }

        .emo-row { display: flex; align-items: center; font-size: 0.8rem; gap: 10px; margin-bottom: 8px; }
        .emo-row span { width: 60px; color: #cbd5e1; }
        .emo-bar-bg { flex: 1; height: 8px; background: rgba(255,255,255,0.1); border-radius: 4px; overflow: hidden; }
        .emo-fill { height: 100%; width: 0%; transition: width 0.3s ease; }
    </style>
</head>
<body>
    <canvas id="canvas-3d"></canvas>

    <div class="app-container">
        <div class="header">
            <h1>Sentiment Agent v2.0</h1>
            <p>FastAPI ASGI Backend • Live Custom Text Sentiment & Emotion Analysis</p>
        </div>

        <div class="glass-card">
            <div class="card-title">
                <span>⚡ Type Your Text</span>
                <button id="mic-btn" class="btn-action" onclick="toggleSpeech()">🎙️ Voice Input</button>
            </div>
            <textarea id="text-input" placeholder="Start typing your sentence here..."></textarea>

            <div class="slider-group">
                <div class="slider-box">
                    <label>Laplace Alpha (&alpha;): <strong id="alpha-val">1.0</strong></label>
                    <input type="range" id="alpha-slider" min="0.1" max="5.0" step="0.1" value="1.0" oninput="updateConfig()">
                </div>
                <div class="slider-box">
                    <label>Conf Threshold: <strong id="thresh-val">55%</strong></label>
                    <input type="range" id="thresh-slider" min="50" max="95" step="5" value="55" oninput="updateConfig()">
                </div>
            </div>
        </div>

        <div class="glass-card">
            <div class="card-title">🔮 Inference & Emotion Vector</div>
            <div id="status-badge" class="status-badge status-empty">Awaiting Input</div>
            <div style="margin-top: 1rem;">
                <div class="emo-row"><span>Joy</span><div class="emo-bar-bg"><div id="emo-joy" class="emo-fill" style="background:#10b981;"></div></div></div>
                <div class="emo-row"><span>Anger</span><div class="emo-bar-bg"><div id="emo-anger" class="emo-fill" style="background:#ef4444;"></div></div></div>
                <div class="emo-row"><span>Sadness</span><div class="emo-bar-bg"><div id="emo-sadness" class="emo-fill" style="background:#6366f1;"></div></div></div>
                <div class="emo-row"><span>Fear</span><div class="emo-bar-bg"><div id="emo-fear" class="emo-fill" style="background:#a855f7;"></div></div></div>
                <div class="emo-row"><span>Calm</span><div class="emo-bar-bg"><div id="emo-calm" class="emo-fill" style="background:#06b6d4;"></div></div></div>
            </div>
        </div>
    </div>

    <script>
        let targetColorHex = 0x06b6d4;
        let speed = 0.003;

        try {
            const canvas = document.getElementById('canvas-3d');
            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
            const renderer = new THREE.WebGLRenderer({ canvas: canvas, alpha: true, antialias: true });
            renderer.setSize(window.innerWidth, window.innerHeight);
            camera.position.z = 7;

            const geometry = new THREE.IcosahedronGeometry(2.0, 10);
            const material = new THREE.MeshStandardMaterial({ color: 0x06b6d4, wireframe: true, roughness: 0.2, emissive: 0x06b6d4, emissiveIntensity: 0.3 });
            const sphere = new THREE.Mesh(geometry, material);
            scene.add(sphere);

            const light = new THREE.PointLight(0xffffff, 1.5, 100);
            light.position.set(10, 10, 10);
            scene.add(light);
            scene.add(new THREE.AmbientLight(0x404040, 1.5));

            let currentBgColor = new THREE.Color(0x06b6d4);
            function animate() {
                requestAnimationFrame(animate);
                sphere.rotation.x += speed;
                sphere.rotation.y += speed * 1.5;
                currentBgColor.lerp(new THREE.Color(targetColorHex), 0.05);
                material.color = currentBgColor;
                material.emissive = currentBgColor;
                renderer.render(scene, camera);
            }
            animate();
            window.addEventListener('resize', () => {
                camera.aspect = window.innerWidth / window.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(window.innerWidth, window.innerHeight);
            });
        } catch (e) {}

        const textInput = document.getElementById('text-input');
        textInput.addEventListener('input', () => fetchInference(textInput.value));

        function updateConfig() {
            document.getElementById('alpha-val').innerText = document.getElementById('alpha-slider').value;
            document.getElementById('thresh-val').innerText = document.getElementById('thresh-slider').value + '%';
            fetchInference(textInput.value);
        }

        async function fetchInference(text) {
            const alpha = parseFloat(document.getElementById('alpha-slider').value);
            const thresh = parseFloat(document.getElementById('thresh-slider').value) / 100.0;
            try {
                const res = await fetch('/api/v1/analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text, alpha, threshold: thresh })
                });
                const data = await res.json();
                updateUI(data);
            } catch (err) { console.error(err); }
        }

        function updateUI(data) {
            const badge = document.getElementById('status-badge');
            badge.innerText = `${data.label} (${data.confidence}%)`;
            badge.className = `status-badge status-${data.status}`;

            if (data.status === 'positive') { targetColorHex = 0x10b981; speed = 0.008; }
            else if (data.status === 'negative') { targetColorHex = 0xef4444; speed = 0.012; }
            else if (data.status === 'unsure') { targetColorHex = 0xa855f7; speed = 0.004; }
            else { targetColorHex = 0x06b6d4; speed = 0.002; }

            const emos = data.emotions || { joy:0, anger:0, sadness:0, fear:0, calm:100 };
            document.getElementById('emo-joy').style.width = emos.joy + '%';
            document.getElementById('emo-anger').style.width = emos.anger + '%';
            document.getElementById('emo-sadness').style.width = emos.sadness + '%';
            document.getElementById('emo-fear').style.width = emos.fear + '%';
            document.getElementById('emo-calm').style.width = emos.calm + '%';
        }

        function toggleSpeech() {
            const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
            if (!SpeechRec) return alert('Web Speech API not supported in this browser.');
            const rec = new SpeechRec();
            rec.onstart = () => document.getElementById('mic-btn').innerText = "🔴 Listening...";
            rec.onresult = (e) => {
                textInput.value = e.results[0][0].transcript;
                fetchInference(textInput.value);
            };
            rec.onend = () => document.getElementById('mic-btn').innerText = "🎙️ Voice Input";
            rec.start();
        }
    </script>
</body>
</html>
"""

# ==============================================================================
# 5. ENTRYPOINT
# ==============================================================================

if __name__ == "__main__":
    from threading import Timer

    def open_browser():
        webbrowser.open_new("http://127.0.0.1:8000")

    print("\n" + "="*50)
    print(" 🚀 Sentiment Agent FastAPI Server Starting")
    print(" 🔮 Web UI: http://127.0.0.1:8000")
    print(" 📚 API Docs: http://127.0.0.1:8000/docs")
    print("="*50 + "\n")

    Timer(1.5, open_browser).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)