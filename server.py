"""Embedding Game - FastAPI backend."""
import json
import os
import random
import time

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(GLOVE_PATH):
        raise RuntimeError(
            f"GloVe not found at {GLOVE_PATH}. Run: python download_glove.py"
        )
    load_embeddings()
    build_pca()
    yield

app = FastAPI(lifespan=lifespan)

# --- Globals filled at startup ---
WORDS: list[str] = []
EMBEDDINGS: np.ndarray = None  # shape (vocab, 50)
NORMS: np.ndarray = None  # pre-normalized embeddings
PCA_MODELS: dict[int, PCA] = {}  # n_components -> fitted PCA
PCA_EMBEDDINGS: dict[int, np.ndarray] = {}  # n_components -> transformed & normalized
WORD_TO_IDX: dict[str, int] = {}

# Difficulty configs: name -> n_slider_dims
DIFFICULTIES = {
    "easy": 5,
    "medium": 15,
    "hard": 50,
    "robot": 50,  # robot uses all 50 raw dims (no PCA)
}

# Words suitable as targets (common, concrete nouns/adjectives)
TARGET_WORDS = [
    "king", "queen", "water", "fire", "stone", "river", "mountain", "ocean",
    "castle", "sword", "dragon", "horse", "forest", "garden", "music",
    "silver", "golden", "battle", "magic", "storm", "bridge", "island",
    "tower", "shadow", "light", "dream", "star", "angel", "demon", "ghost",
    "bread", "wine", "iron", "steel", "cloud", "earth", "moon", "sun",
    "bird", "fish", "wolf", "lion", "snake", "eagle", "bear", "tiger",
    "ship", "train", "house", "city", "church", "school", "market", "street",
    "love", "fear", "hope", "peace", "war", "death", "life", "truth",
    "power", "money", "blood", "heart", "brain", "hand", "voice", "smile",
]

GLOVE_PATH = os.path.join(os.path.dirname(__file__), "data", "glove.6B.50d.txt")


def load_embeddings():
    global WORDS, EMBEDDINGS, NORMS, WORD_TO_IDX

    print("Loading GloVe embeddings...")
    words = []
    vectors = []
    with open(GLOVE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            word = parts[0]
            vec = np.array(parts[1:], dtype=np.float32)
            words.append(word)
            vectors.append(vec)

    WORDS = words
    EMBEDDINGS = np.array(vectors, dtype=np.float32)
    WORD_TO_IDX = {w: i for i, w in enumerate(words)}

    # Pre-normalize for cosine similarity
    norms = np.linalg.norm(EMBEDDINGS, axis=1, keepdims=True)
    norms[norms == 0] = 1
    NORMS = EMBEDDINGS / norms

    print(f"Loaded {len(WORDS)} words, dim={EMBEDDINGS.shape[1]}")


def build_pca():
    """Pre-compute PCA for reduced dimensions."""
    for n in [5, 15]:
        print(f"Fitting PCA with {n} components...")
        pca = PCA(n_components=n)
        transformed = pca.fit_transform(EMBEDDINGS)
        # Normalize
        tn = np.linalg.norm(transformed, axis=1, keepdims=True)
        tn[tn == 0] = 1
        PCA_MODELS[n] = pca
        PCA_EMBEDDINGS[n] = transformed / tn
    print("PCA ready.")


def find_nearest(vec: np.ndarray, n_dims: int, is_robot: bool, top_k: int = 10):
    """Find nearest words to a vector."""
    vec = vec.reshape(1, -1)

    if is_robot:
        # Robot mode: raw 50d, use pre-normalized
        norm = np.linalg.norm(vec)
        if norm == 0:
            return [("???", 0.0)] * top_k
        vec_normed = vec / norm
        sims = (NORMS @ vec_normed.T).flatten()
    else:
        # PCA mode
        norm = np.linalg.norm(vec)
        if norm == 0:
            return [("???", 0.0)] * top_k
        vec_normed = vec / norm
        sims = (PCA_EMBEDDINGS[n_dims] @ vec_normed.T).flatten()

    top_indices = np.argpartition(sims, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(sims[top_indices])[::-1]]

    return [(WORDS[i], float(sims[i])) for i in top_indices]


def get_target_vec(word: str, n_dims: int, is_robot: bool) -> np.ndarray:
    """Get target word vector in the appropriate space."""
    idx = WORD_TO_IDX[word]
    if is_robot:
        return EMBEDDINGS[idx]
    return PCA_MODELS[n_dims].transform(EMBEDDINGS[idx].reshape(1, -1)).flatten()


def get_slider_ranges(n_dims: int, is_robot: bool):
    """Get min/max for each slider dimension."""
    if is_robot:
        data = EMBEDDINGS
    else:
        data = PCA_MODELS[n_dims].transform(EMBEDDINGS)

    mins = data.min(axis=0).tolist()
    maxs = data.max(axis=0).tolist()
    return mins, maxs




# --- Serve frontend ---
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --- WebSocket game ---
@app.websocket("/ws")
async def game_ws(ws: WebSocket):
    await ws.accept()

    try:
        while True:
            msg = await ws.receive_text()
            data = json.loads(msg)
            action = data.get("action")

            if action == "new_game":
                difficulty = data.get("difficulty", "easy")
                n_dims = DIFFICULTIES[difficulty]
                is_robot = difficulty == "robot"

                # Pick target
                available = [w for w in TARGET_WORDS if w in WORD_TO_IDX]
                target_word = random.choice(available)
                target_vec = get_target_vec(target_word, n_dims, is_robot)

                # Slider ranges
                mins, maxs = get_slider_ranges(n_dims, is_robot)

                # Time limits per difficulty
                time_limits = {"easy": 120, "medium": 180, "hard": 300, "robot": 600}

                await ws.send_text(json.dumps({
                    "type": "game_start",
                    "target_word": target_word,
                    "n_dims": n_dims,
                    "is_robot": is_robot,
                    "slider_mins": mins,
                    "slider_maxs": maxs,
                    "time_limit": time_limits[difficulty],
                }))

            elif action == "update_sliders":
                values = np.array(data["values"], dtype=np.float32)
                n_dims = data["n_dims"]
                is_robot = data.get("is_robot", False)
                target_word = data["target_word"]

                nearest = find_nearest(values, n_dims, is_robot, top_k=10)

                # Distance to target
                target_vec = get_target_vec(target_word, n_dims, is_robot)
                norm_v = np.linalg.norm(values)
                norm_t = np.linalg.norm(target_vec)
                if norm_v > 0 and norm_t > 0:
                    similarity = float(
                        cosine_similarity(
                            values.reshape(1, -1), target_vec.reshape(1, -1)
                        )[0][0]
                    )
                else:
                    similarity = 0.0

                won = nearest[0][0] == target_word

                await ws.send_text(json.dumps({
                    "type": "update",
                    "nearest": [{"word": w, "sim": round(s, 4)} for w, s in nearest],
                    "target_similarity": round(similarity, 4),
                    "won": won,
                }))

    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
