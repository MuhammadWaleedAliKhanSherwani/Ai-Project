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


def test_unsupported_file_in_batch_rejected(client):
    files = [(io.BytesIO(SAMPLE.read_bytes()), "ok.txt"), (io.BytesIO(b"x"), "bad.exe")]
    r = client.post("/api/recap", data={"file": files}, content_type="multipart/form-data")
    assert r.status_code == 400 and "bad.exe" in r.get_json()["error"]


def test_empty_input_rejected(client):
    assert client.post("/api/recap", data={"text": "  "}).status_code == 400
