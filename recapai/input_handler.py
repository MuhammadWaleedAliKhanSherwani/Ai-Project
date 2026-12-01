"""Input Handler: accept typed/pasted lecture text, .txt/.md, .pdf or .pptx files,
and perform basic cleanup so slide bullets behave like sentences."""

from __future__ import annotations

import re
from pathlib import Path

BULLET_RE = re.compile(r"^\s*(?:[-*•▪●‣⁃◦>]+|\d+[.)]|[a-zA-Z][.)])\s+")
TERMINAL_PUNCT = (".", "!", "?", ":", ";")
_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".pptx", ".docx"}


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
    if suffix == ".docx":
        return _read_docx(path)
    raise ValueError(f"Unsupported file type '{suffix}'. Use .txt, .md, .pdf, .pptx or .docx.")


def _boilerplate_key(line: str) -> str:
    """Line with digits removed, so 'COMP360 • FALL 2026 04' matches on every page."""
    return re.sub(r"\d+", "#", line.strip().lower())


def remove_repeated_lines(pages: list[str], min_share: float = 0.3, min_pages: int = 3) -> list[str]:
    """Drop slide headers/footers: lines that recur on many pages of a deck
    (e.g. 'WEEK 04 / ADVERSARIAL SEARCH', 'COMP360 • FALL 2026 07')."""
    if len(pages) < min_pages:
        return pages
    counts: dict[str, int] = {}
    for page in pages:
        for key in {_boilerplate_key(l) for l in page.splitlines() if l.strip()}:
            counts[key] = counts.get(key, 0) + 1
    threshold = max(min_pages, min_share * len(pages))
    repeated = {k for k, c in counts.items() if c >= threshold}
    return ["\n".join(l for l in page.splitlines() if _boilerplate_key(l) not in repeated)
            for page in pages]


def _read_pdf(path: Path) -> str:
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pdfplumber is required to read PDF files: pip install pdfplumber") from exc
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return "\n\n".join(remove_repeated_lines(pages))


def _read_docx(path: Path) -> str:
    """Paragraph text of a Word document (reads the XML directly, no extra dependency)."""
    import zipfile
    from xml.etree import ElementTree

    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        root = ElementTree.fromstring(zf.read("word/document.xml"))
    paragraphs = []
    for para in root.iter(f"{{{ns['w']}}}p"):
        text = "".join(t.text or "" for t in para.iter(f"{{{ns['w']}}}t")).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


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
    return "\n\n".join(remove_repeated_lines(slides))


def clean_text(text: str) -> str:
    """Normalise raw lecture text.

    * strips bullet markers and turns each bullet / standalone line into its own
      sentence (adds a full stop when the line has no terminal punctuation), so
      that slide-style text tokenises into sensible units;
    * re-joins lines that were hard-wrapped in the middle of a sentence;
    * collapses whitespace and removes non-printable characters.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_QUOTES)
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
