"""Input Handler: accept typed/pasted lecture text, .txt/.md, .pdf or .pptx files,
and perform basic cleanup so slide bullets behave like sentences."""

from __future__ import annotations

import re
from pathlib import Path

BULLET_RE = re.compile(r"^\s*(?:[-*•▪●‣⁃◦>]+|\d+[.)]|[a-zA-Z][.)])\s+")
TERMINAL_PUNCT = (".", "!", "?", ":", ";")


def load_file(path: str | Path) -> str:
    """Read lecture text from a supported file type."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ""}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".pptx":
        return _read_pptx(path)
    raise ValueError(f"Unsupported file type '{suffix}'. Use .txt, .md, .pdf or .pptx.")


def _read_pdf(path: Path) -> str:
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pdfplumber is required to read PDF files: pip install pdfplumber") from exc
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return "\n\n".join(pages)


def _read_pptx(path: Path) -> str:
    try:
        from pptx import Presentation
    except ImportError as exc:  # pragma: no cover
        raise ImportError("python-pptx is required to read PowerPoint files: pip install python-pptx") from exc
    prs = Presentation(str(path))
    slides = []
    for slide in prs.slides:
        lines = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in para.runs).strip()
                    if text:
                        lines.append(text)
        slides.append("\n".join(lines))
    return "\n\n".join(slides)


def clean_text(text: str) -> str:
    """Normalise raw lecture text.

    * strips bullet markers and turns each bullet / standalone line into its own
      sentence (adds a full stop when the line has no terminal punctuation), so
      that slide-style text tokenises into sensible units;
    * re-joins lines that were hard-wrapped in the middle of a sentence;
    * collapses whitespace and removes non-printable characters.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = "".join(ch for ch in text if ch.isprintable() or ch == "\n")
    # de-hyphenate words broken across lines (PDF extraction artefact)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    out_lines: list[str] = []
    buffer = ""
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            if buffer:
                out_lines.append(_terminate(buffer))
                buffer = ""
            continue
        is_bullet = bool(BULLET_RE.match(line))
        if is_bullet:
            line = BULLET_RE.sub("", line).strip()
        if buffer:
            # continuation of a wrapped sentence: previous line didn't end a sentence
            # and this line starts lowercase and is not a bullet
            if not is_bullet and not buffer.endswith(TERMINAL_PUNCT) and line[:1].islower():
                buffer = f"{buffer} {line}"
                continue
            out_lines.append(_terminate(buffer))
        buffer = line
    if buffer:
        out_lines.append(_terminate(buffer))

    cleaned = " ".join(out_lines)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    return cleaned.strip()


def _terminate(line: str) -> str:
    line = line.strip()
    if line.endswith(":"):
        line = line[:-1].rstrip()
    if not line.endswith((".", "!", "?")):
        line += "."
    return line
