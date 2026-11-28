"""Output Layer (browser): a small Flask app to paste/upload a lecture and
review the generated notes and take the quiz."""

from __future__ import annotations

import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from .input_handler import load_file
from .pipeline import RecapAI
from .summarizer import SIMILARITIES

ALLOWED = {".txt", ".md", ".pdf", ".pptx"}
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"


def create_app() -> Flask:
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

    def samples() -> list[str]:
        return sorted(p.name for p in SAMPLES_DIR.glob("*.txt")) if SAMPLES_DIR.exists() else []

    @app.get("/")
    def index():
        return render_template("index.html", similarities=SIMILARITIES, samples=samples())

    @app.get("/sample/<name>")
    def sample(name: str):
        path = (SAMPLES_DIR / name).resolve()
        if path.parent != SAMPLES_DIR.resolve() or not path.is_file():
            return jsonify({"error": "not found"}), 404
        return jsonify({"text": path.read_text(encoding="utf-8")})

    @app.post("/api/recap")
    def recap():
        text = request.form.get("text", "")
        upload = request.files.get("file")
        if upload and upload.filename:
            suffix = Path(upload.filename).suffix.lower()
            if suffix not in ALLOWED:
                return jsonify({"error": f"Unsupported file type {suffix}"}), 400
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp) / f"upload{suffix}"
                upload.save(tmp_path)
                try:
                    text = load_file(tmp_path)
                except Exception as exc:  # surface extraction problems to the user
                    return jsonify({"error": f"Could not read file: {exc}"}), 400
        if not text.strip():
            return jsonify({"error": "Please paste lecture text or upload a file."}), 400

        def as_int(name, default):
            try:
                v = int(request.form.get(name, ""))
                return v if v > 0 else default
            except ValueError:
                return default

        similarity = request.form.get("similarity", "tfidf")
        if similarity not in SIMILARITIES:
            similarity = "tfidf"
        engine = RecapAI(num_notes=as_int("notes", None), num_questions=as_int("questions", 10),
                         similarity=similarity)
        result = engine.run(text)
        if not result.notes:
            return jsonify({"error": "Not enough text to summarise — try a longer lecture."}), 400
        return jsonify(result.to_dict())

    return app
