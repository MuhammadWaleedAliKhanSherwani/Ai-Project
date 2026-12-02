import csv
import io
from pathlib import Path

import pytest

from recapai.web import create_app

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "samples" / "search_algorithms_transcript.txt"


@pytest.fixture
def client(tmp_path):
    app = create_app(db_path=tmp_path / "lib.db")
    app.testing = True
    return app.test_client()


def _create(client, **extra):
    data = {"text": SAMPLE.read_text(encoding="utf-8"), "questions": "5", **extra}
    r = client.post("/api/recap", data=data)
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def test_index_renders(client):
    r = client.get("/")
    assert r.status_code == 200 and b"RecapAI" in r.data


def test_create_saves_to_library(client):
    rec = _create(client, title="Search week")
    assert rec["title"] == "Search week"
    d = rec["result"]
    assert d["notes"] and d["sentences"] and len(d["quiz"]) <= 5
    assert all("sentence_index" in t for t in d["key_terms"])
    items = client.get("/api/recaps").get_json()
    assert [i["id"] for i in items] == [rec["id"]]
    assert client.get("/api/recaps?q=heuristic").get_json()
    assert client.get("/api/recaps?q=zzzz-not-there").get_json() == []


def test_title_defaults_to_first_line(client):
    rec = _create(client)
    assert rec["title"] and len(rec["title"]) <= 61


def test_length_presets_change_note_count(client):
    short = _create(client, length="short")["num_notes"]
    long = _create(client, length="long")["num_notes"]
    assert short < long


def test_rename_score_and_delete(client):
    rid = _create(client)["id"]
    r = client.patch(f"/api/recaps/{rid}", json={"title": "Renamed"})
    assert r.get_json()["title"] == "Renamed"
    client.patch(f"/api/recaps/{rid}", json={"score": 0.8})
    rec = client.patch(f"/api/recaps/{rid}", json={"score": 0.5}).get_json()
    assert rec["best_score"] == 0.8 and rec["last_score"] == 0.5 and rec["attempts"] == 2
    assert client.delete(f"/api/recaps/{rid}").status_code == 204
    assert client.get(f"/api/recaps/{rid}").status_code == 404


def test_exports(client):
    rec = _create(client, title="Search week")
    rid = rec["id"]
    md = client.get(f"/api/recaps/{rid}/export/md")
    assert md.status_code == 200 and md.data.decode().startswith("# Search week")
    assert "search-week.md" in md.headers["Content-Disposition"]
    assert b"ANSWER KEY" in client.get(f"/api/recaps/{rid}/export/txt").data
    rows = list(csv.reader(io.StringIO(client.get(f"/api/recaps/{rid}/export/anki").data.decode())))
    assert len(rows) >= len(rec["result"]["quiz"]) and all(len(r) == 2 for r in rows)
    pdf = client.get(f"/api/recaps/{rid}/export/pdf")
    assert pdf.status_code == 200 and pdf.mimetype == "application/pdf" and pdf.data.startswith(b"%PDF")
    assert "search-week.pdf" in pdf.headers["Content-Disposition"]
    assert client.get(f"/api/recaps/{rid}/export/docx").status_code == 400


def test_multiple_files_combined_into_one_recap(client):
    other = ROOT / "data" / "samples" / "cpu_scheduling_notes.txt"
    files = [(io.BytesIO(SAMPLE.read_bytes()), "search_week.txt"),
             (io.BytesIO(other.read_bytes()), "cpu_week.txt")]
    r = client.post("/api/recap", data={"file": files, "questions": "5"},
                    content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    rec = r.get_json()
    assert rec["title"] == "Search week + 1 more"
    sentences = " ".join(rec["result"]["sentences"]).lower()
    assert "heuristic" in sentences and "round robin" in sentences
    assert len(client.get("/api/recaps").get_json()) == 1


def test_uploaded_files_are_kept_and_can_be_opened(tmp_path):
    app = create_app(db_path=tmp_path / "lib.db")
    app.testing = True
    client = app.test_client()
    search, cpu = SAMPLE.read_bytes(), (ROOT / "data" / "samples" / "cpu_scheduling_notes.txt").read_bytes()
    files = [(io.BytesIO(search), "week 4 search.txt"), (io.BytesIO(cpu), "cpu.md")]
    rec = client.post("/api/recap", data={"file": files, "questions": "5"},
                      content_type="multipart/form-data").get_json()
    rid = rec["id"]
    assert rec["settings"]["sources"] == [
        {"name": "week 4 search.txt", "size": len(search), "type": "txt"},
        {"name": "cpu.md", "size": len(cpu), "type": "md"}]

    shown = client.get(f"/api/recaps/{rid}/files/0")
    assert shown.status_code == 200 and shown.data == search
    assert shown.mimetype == "text/plain" and "attachment" not in shown.headers.get("Content-Disposition", "")
    saved = client.get(f"/api/recaps/{rid}/files/1?download=1")
    assert saved.data == cpu and "attachment" in saved.headers["Content-Disposition"]
    assert "cpu.md" in saved.headers["Content-Disposition"]
    assert client.get(f"/api/recaps/{rid}/files/2").status_code == 404
    assert client.get("/api/recaps/nope/files/0").status_code == 404

    assert client.delete(f"/api/recaps/{rid}").status_code == 204
    assert not (tmp_path / "files" / rid).exists()


def test_pasted_text_has_no_source_files(client):
    rec = _create(client)
    assert rec["settings"]["sources"] == []
    assert client.get(f"/api/recaps/{rec['id']}/files/0").status_code == 404


def test_unsupported_file_in_batch_rejected(client):
    files = [(io.BytesIO(SAMPLE.read_bytes()), "ok.txt"), (io.BytesIO(b"x"), "bad.exe")]
    r = client.post("/api/recap", data={"file": files}, content_type="multipart/form-data")
    assert r.status_code == 400 and "bad.exe" in r.get_json()["error"]


def test_empty_input_rejected(client):
    assert client.post("/api/recap", data={"text": "  "}).status_code == 400


def test_key_term_definitions_in_exports(client):
    rec = _create(client)
    d, rid = rec["result"], rec["id"]
    defined = [t for t in d["key_terms"] if t["definition_index"] is not None]
    assert defined
    t = defined[0]
    definition = d["sentences"][t["definition_index"]]
    md = client.get(f"/api/recaps/{rid}/export/md").data.decode()
    assert f"**{t['term']}**: {definition}" in md
    rows = list(csv.reader(io.StringIO(client.get(f"/api/recaps/{rid}/export/anki").data.decode())))
    assert [t["term"], definition] in rows


def test_undefined_terms_become_recall_cards(client):
    rec = _create(client)
    d, rid = rec["result"], rec["id"]
    rows = list(csv.reader(io.StringIO(client.get(f"/api/recaps/{rid}/export/anki").data.decode())))
    undefined = [t["term"] for t in d["key_terms"] if t["definition_index"] is None]
    recall = [r for r in rows if r[1] in undefined]
    assert recall and all("_____" in front for front, _ in recall)
    # no card just pairs a term with the sentence it came from
    assert not any(r[0] in undefined for r in rows)


def test_pdf_handout_contents(client):
    import pdfplumber
    rec = _create(client, title="Search \u2014 week \u201c4\u201d")
    data = client.get(f"/api/recaps/{rec['id']}/export/pdf").data
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages = [p.extract_text() or "" for p in pdf.pages]
    text = "\n".join(pages)
    assert 'Search - week "4"' in text
    for heading in ("Notes", "Key terms", "Quiz"):
        assert heading in text
    assert "DEFINED IN LECTURE" in text
    assert "Answer key" in pages[-1] and "Answer key" not in pages[0]
    no_answers = client.get(f"/api/recaps/{rec['id']}/export/pdf?answers=0").data
    with pdfplumber.open(io.BytesIO(no_answers)) as pdf:
        assert "Answer key" not in "".join(p.extract_text() or "" for p in pdf.pages)
