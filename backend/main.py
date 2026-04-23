import os
import json
import uuid
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from tts_engine import engine, UPLOADS_DIR, OUTPUTS_DIR, EFFECT_PRESETS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
VOICES_DIR = PROJECT_ROOT / "voices"
VOICES_FILE = VOICES_DIR / "voices.json"
VOICES_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Voice Clone - Chatterbox TTS")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


def _load_voices() -> list:
    if VOICES_FILE.exists():
        try:
            return json.loads(VOICES_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def _save_voices(voices: list):
    VOICES_FILE.write_text(json.dumps(voices, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/frontend/{path:path}")
def frontend_files(path: str):
    fpath = FRONTEND_DIR / path
    if fpath.exists() and fpath.is_relative_to(FRONTEND_DIR):
        return FileResponse(str(fpath))
    raise HTTPException(404)


@app.post("/api/upload-reference")
async def upload_reference(audio: UploadFile = File(...)):
    ext = Path(audio.filename).suffix.lower()
    if ext not in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"):
        raise HTTPException(400, "Unsupported audio format. Use wav/mp3/flac/ogg/m4a")
    safe_name = f"ref_{uuid.uuid4().hex[:8]}{ext}"
    dest = UPLOADS_DIR / safe_name
    with open(dest, "wb") as f:
        shutil.copyfileobj(audio.file, f)
    return {"filename": dest.name}


@app.get("/api/voices")
def list_voices():
    return _load_voices()


@app.post("/api/voices")
async def save_voice(name: str = Form(...), filename: str = Form(...)):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Name cannot be empty")
    ref_name = Path(filename).name
    ref_path = UPLOADS_DIR / ref_name
    if not ref_path.exists() or not ref_path.is_relative_to(UPLOADS_DIR):
        raise HTTPException(400, "Reference audio not found")
    voice_id = uuid.uuid4().hex[:8]
    ext = ref_path.suffix
    voice_file = f"voice_{voice_id}{ext}"
    shutil.copy2(ref_path, VOICES_DIR / voice_file)
    voices = _load_voices()
    voices.append({"id": voice_id, "name": name, "file": voice_file})
    _save_voices(voices)
    return {"id": voice_id, "name": name, "file": voice_file}


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str):
    voices = _load_voices()
    voice = next((v for v in voices if v["id"] == voice_id), None)
    if not voice:
        raise HTTPException(404, "Voice not found")
    vpath = VOICES_DIR / voice["file"]
    if vpath.exists() and vpath.is_relative_to(VOICES_DIR):
        vpath.unlink()
    voices = [v for v in voices if v["id"] != voice_id]
    _save_voices(voices)
    return {"deleted": voice_id}


@app.get("/api/effects/presets")
def get_effect_presets():
    return {k: {"name": v["name"], "description": v["description"], "effects_chain": v["effects_chain"]} for k, v in EFFECT_PRESETS.items()}


@app.post("/api/generate")
async def generate(
    text: str = Form(...),
    reference: str = Form(...),
    language_id: str = Form("hi"),
    exaggeration: float = Form(0.5),
    cfg_weight: float = Form(0.5),
    temperature: float = Form(0.8),
    auto_emotion: str = Form("true"),
    effects_preset: str = Form("none"),
    effects: str = Form(""),
):
    ref_name = Path(reference).name
    ref_path = UPLOADS_DIR / ref_name
    if not ref_path.exists() or not ref_path.is_relative_to(UPLOADS_DIR):
        voices = _load_voices()
        voice = next((v for v in voices if v["id"] == ref_name or v["file"] == ref_name), None)
        if voice:
            vpath = VOICES_DIR / voice["file"]
            if vpath.exists():
                ref_path = UPLOADS_DIR / voice["file"]
                shutil.copy2(vpath, ref_path)
            else:
                raise HTTPException(400, "Saved voice file missing")
        else:
            raise HTTPException(400, "Invalid reference audio")
    if not text.strip():
        raise HTTPException(400, "Text cannot be empty")
    if len(text) > 15000:
        raise HTTPException(400, "Text too long. Max 15000 characters.")
    exaggeration = max(0.0, min(1.0, exaggeration))
    cfg_weight = max(0.0, min(1.0, cfg_weight))
    temperature = max(0.1, min(1.5, temperature))

    effects_chain = None
    if effects.strip():
        try:
            effects_chain = json.loads(effects)
        except json.JSONDecodeError:
            raise HTTPException(400, "Invalid effects JSON")
    elif effects_preset and effects_preset != "none":
        preset = EFFECT_PRESETS.get(effects_preset)
        if preset:
            effects_chain = preset["effects_chain"]

    try:
        out_name = engine.generate(
            text=text,
            reference_audio=str(ref_path),
            language_id=language_id,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
            auto_emotion=auto_emotion.lower() in ("true", "1", "yes"),
            effects_chain=effects_chain,
        )
        return {"filename": out_name, "url": f"/outputs/{out_name}"}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/status")
def status():
    return {"model_loaded": engine.model is not None}


@app.delete("/api/outputs/{filename}")
def delete_output(filename: str):
    fname = Path(filename).name
    fpath = OUTPUTS_DIR / fname
    if not fpath.exists() or not fpath.is_relative_to(OUTPUTS_DIR):
        raise HTTPException(404, "File not found")
    fpath.unlink()
    return {"deleted": fname}


@app.on_event("startup")
def startup():
    engine.load_model()
    print("[App] Server ready. Model loaded.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8808, reload=False)
