"""Output Layer: a formatted PDF study handout (notes, key terms with their
lecture definitions, quiz, and the answer key on a separate page).

Built with fpdf2 and its built-in fonts, so no font files are needed. Those
fonts only cover Latin-1, so typographic characters are mapped to plain ones.
"""

from __future__ import annotations

from datetime import datetime

from fpdf import FPDF

ACCENT = (122, 79, 36)    # the app's brown accent
INK = (34, 30, 26)
MUTED = (110, 104, 96)
RULE = (214, 206, 196)

_REPLACE = {
    "‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": " - ",
    "…": "...", "•": "-", "→": "->", "←": "<-", "≤": "<=", "≥": ">=",
    "≠": "!=", "×": "x", "−": "-", " ": " ", "​": "",
}


def _latin1(text: str) -> str:
    text = "".join(_REPLACE.get(c, c) for c in str(text))
    return text.encode("latin-1", "replace").decode("latin-1")


class _Handout(FPDF):
    def __init__(self, title: str):
        super().__init__(format="A4")
        self.doc_title = _latin1(title)
        self.set_margins(20, 18, 20)
        self.set_auto_page_break(True, margin=18)
        self.set_title(self.doc_title)
        self.set_creator("RecapAI")

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 5, f"{self.doc_title}  |  RecapAI", align="L")
        self.set_x(self.l_margin)
        self.cell(0, 5, f"{self.page_no()} / {{nb}}", align="R")

    # -- building blocks ------------------------------------------------------
    def section(self, heading: str):
        if self.get_y() > self.h - 45:  # keep a heading with its first lines
            self.add_page()
        self.ln(5)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(*ACCENT)
        self.cell(0, 8, _latin1(heading), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*RULE)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def item(self, marker: str, text: str, marker_w: float = 7):
        self.set_font("Times", "", 11.5)
        self.set_text_color(*INK)
        y = self.get_y()
        self.set_text_color(*ACCENT)
        self.cell(marker_w, 6, marker)
        self.set_text_color(*INK)
        self.set_xy(self.l_margin + marker_w, y)
        self.multi_cell(0, 6, _latin1(text), align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def term(self, name: str, explanation: str | None, label: str):
        # keep a term, its label and its sentence on one page
        self.set_font("Times", "", 11)
        lines = len(self.multi_cell(0, 5.6, _latin1(explanation or ""), dry_run=True, output="LINES"))
        if self.get_y() + 12 + lines * 5.6 > self.h - self.b_margin:
            self.add_page()
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*INK)
        self.multi_cell(0, 6, _latin1(name), new_x="LMARGIN", new_y="NEXT")
        if explanation:
            self.set_font("Helvetica", "", 7.5)
            self.set_text_color(*MUTED)
            self.cell(0, 4, label.upper(), new_x="LMARGIN", new_y="NEXT")
            self.set_font("Times", "", 11)
            self.set_text_color(*INK)
            self.multi_cell(0, 5.6, _latin1(explanation), align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(2.5)


def pdf_from_dict(d: dict, title: str = "Lecture Recap", show_answers: bool = True,
                  created_at: str | None = None) -> bytes:
    notes, terms, quiz = d.get("notes", []), d.get("key_terms", []), d.get("quiz", [])
    sentences = d.get("sentences") or []
    pdf = _Handout(title)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 9, pdf.doc_title, new_x="LMARGIN", new_y="NEXT")
    when = ""
    if created_at:
        try:
            when = datetime.fromisoformat(created_at).strftime("%d %b %Y") + "  |  "
        except ValueError:
            pass
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*MUTED)
    pdf.cell(0, 6, f"{when}{len(notes)} notes from {d.get('num_input_sentences', 0)} sentences  |  "
                   f"{len(terms)} key terms  |  {len(quiz)} questions", new_x="LMARGIN", new_y="NEXT")

    pdf.section("Notes")
    if not notes:
        pdf.item("", "No notes could be generated.")
    for n in notes:
        pdf.item(chr(149), n["text"], marker_w=5)

    if terms:
        pdf.section("Key terms")
        for t in terms:
            idx = t.get("definition_index")
            if idx is not None and 0 <= idx < len(sentences):
                pdf.term(t["term"], sentences[idx], "Defined in lecture")
            else:
                idx = t.get("sentence_index")
                ctx = sentences[idx] if idx is not None and 0 <= idx < len(sentences) else None
                pdf.term(t["term"], ctx, "Used in context")

    if quiz:
        pdf.section("Quiz")
        for i, q in enumerate(quiz, 1):
            pdf.item(f"{i}.", q["question"].replace("_____", "__________"))
        if show_answers:
            pdf.add_page()
            pdf.section("Answer key")
            for i, q in enumerate(quiz, 1):
                pdf.item(f"{i}.", q["answer"])

    return bytes(pdf.output())
