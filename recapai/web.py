"""Output Layer (browser): a Flask app to turn lectures into notes, flashcards
and quizzes, and keep them in a searchable library."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, send_file

from .input_handler import load_file
from .output import anki_csv_from_dict, markdown_from_dict, text_from_dict
from .pdf_export import pdf_from_dict
from .pipeline import RecapAI
from .storage import Library
from .summarizer import DEFAULT_SIMILARITY, SIMILARITIES

ALLOWED = {".txt", ".md", ".pdf", ".pptx", ".docx"}
FILE_TYPES = {
    "pdf": "application/pdf",
    "txt": "text/plain; charset=utf-8",
    "md": "text/plain; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
VIEWABLE = {"pdf", "txt", "md"}  # the browser can show these itself; Word and PowerPoint are downloaded
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"
# Summary length presets: fraction of the lecture kept as notes (None = auto).
LENGTHS = {"short": 0.12, "medium": 0.25, "long": 0.4}


def _title_from(text: str, filename: str | None) -> str:
    if filename:
        stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
        if stem:
            return stem[:1].upper() + stem[1:]
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "Untitled lecture")
    first = re.sub(r"^[#*\-\s]+", "", first)
    return (first[:60] + "…") if len(first) > 60 else first


def _slug(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-").lower() or "recap"


def create_app(db_path: str | Path | None = None) -> Flask:
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    library = Library(db_path)

    def samples() -> list[str]:
        return sorted(p.name for p in SAMPLES_DIR.glob("*.txt")) if SAMPLES_DIR.exists() else []

    def not_found():
        return jsonify({"error": "Recap not found"}), 404

    @app.get("/")
    def index():
        return render_template("index.html", similarities=SIMILARITIES, default_similarity=DEFAULT_SIMILARITY,
                               samples=samples())

    @app.get("/sample/<name>")
    def sample(name: str):
        path = (SAMPLES_DIR / name).resolve()
        if path.parent != SAMPLES_DIR.resolve() or not path.is_file():
            return jsonify({"error": "not found"}), 404
        return jsonify({"text": path.read_text(encoding="utf-8")})

    @app.post("/api/recap")
    def recap():
        text = request.form.get("text", "")
        uploads = [u for u in request.files.getlist("file") if u and u.filename]
        saved_files: list[tuple[str, bytes]] = []  # kept with the recap so they can be reopened
        filename = None
        if uploads:
            # Several files are read in order and combined into one recap.
            for upload in uploads:
                suffix = Path(upload.filename).suffix.lower()
                if suffix not in ALLOWED:
                    return jsonify({"error": f"Unsupported file type {suffix} ({upload.filename})"}), 400
            parts = []
            with tempfile.TemporaryDirectory() as tmp:
                for i, upload in enumerate(uploads):
                    data = upload.read()
                    saved_files.append((Path(upload.filename).name, data))
                    tmp_path = Path(tmp) / f"upload{i}{Path(upload.filename).suffix.lower()}"
                    tmp_path.write_bytes(data)
                    try:
                        parts.append(load_file(tmp_path))
                    except Exception as exc:  # surface extraction problems to the user
                        return jsonify({"error": f"Could not read {upload.filename}: {exc}"}), 400
            text = "\n\n".join(p for p in parts if p.strip())
            filename = uploads[0].filename
        if not text.strip():
            return jsonify({"error": "Please paste lecture text or upload a file."}), 400

        def as_int(name, default):
            try:
                v = int(request.form.get(name, ""))
                return v if v > 0 else default
            except ValueError:
                return default

        similarity = request.form.get("similarity", DEFAULT_SIMILARITY)
        if similarity not in SIMILARITIES:
            similarity = DEFAULT_SIMILARITY
        length = request.form.get("length", "auto")
        engine = RecapAI(num_notes=as_int("notes", None), num_questions=as_int("questions", 10),
                         similarity=similarity, note_fraction=LENGTHS.get(length))
        result = engine.run(text)
        if not result.notes:
            return jsonify({"error": "Not enough text to summarise — try a longer lecture."}), 400

        data = result.to_dict()
        data["sentences"] = result.document.sentences
        data["word_count"] = len(text.split())
        title = (request.form.get("title") or "").strip() or _title_from(text, filename)
        if not (request.form.get("title") or "").strip() and len(uploads) > 1:
            title += f" + {len(uploads) - 1} more"
        settings = {"similarity": similarity, "length": length,
                    "questions": engine.num_questions, "notes": as_int("notes", None)}
        return jsonify(library.create(title[:200], text, settings, data, files=saved_files))

    @app.get("/api/recaps")
    def list_recaps():
        return jsonify(library.list(request.args.get("q", "").strip()))

    @app.get("/api/recaps/<rid>")
    def get_recap(rid: str):
        rec = library.get(rid)
        return jsonify(rec) if rec else not_found()

    @app.patch("/api/recaps/<rid>")
    def update_recap(rid: str):
        if library.get(rid) is None:
            return not_found()
        body = request.get_json(silent=True) or {}
        rec = None
        if isinstance(body.get("title"), str) and body["title"].strip():
            rec = library.rename(rid, body["title"].strip()[:200])
        if isinstance(body.get("score"), (int, float)):
            rec = library.record_score(rid, body["score"])
        return jsonify(rec or library.get(rid))

    @app.delete("/api/recaps/<rid>")
    def delete_recap(rid: str):
        return ("", 204) if library.delete(rid) else not_found()

    @app.get("/api/recaps/<rid>/files/<int:index>")
    def source_file(rid: str, index: int):
        """An uploaded source file: shown in the browser (PDF viewer, plain text) or,
        with ``?download=1`` or for Word/PowerPoint, downloaded under its original name."""
        found = library.source_file(rid, index)
        if found is None:
            return jsonify({"error": "File not found"}), 404
        path, meta = found
        mime = FILE_TYPES.get(meta.get("type", ""), "application/octet-stream")
        inline = request.args.get("download") != "1" and meta.get("type") in VIEWABLE
        resp = send_file(path, mimetype=mime, as_attachment=not inline, download_name=meta["name"])
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    @app.get("/api/recaps/<rid>/export/<fmt>")
    def export_recap(rid: str, fmt: str):
        rec = library.get(rid)
        if rec is None:
            return not_found()
        d, title = rec["result"], rec["title"]
        answers = request.args.get("answers", "1") != "0"
        if fmt == "md":
            body, mime, ext = markdown_from_dict(d, title=title, show_answers=answers), "text/markdown", "md"
        elif fmt == "txt":
            body, mime, ext = text_from_dict(d, title=title, show_answers=answers), "text/plain", "txt"
        elif fmt == "anki":
            body, mime, ext = anki_csv_from_dict(d, d.get("sentences")), "text/csv", "csv"
        elif fmt == "pdf":
            body = pdf_from_dict(d, title=title, show_answers=answers, created_at=rec["created_at"])
            return Response(body, mimetype="application/pdf", headers={
                "Content-Disposition": f'attachment; filename="{_slug(title)}.pdf"'})
        else:
            return jsonify({"error": f"Unknown export format {fmt}"}), 400
        return Response(body, mimetype=f"{mime}; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="{_slug(title)}.{ext}"'})

    return app
