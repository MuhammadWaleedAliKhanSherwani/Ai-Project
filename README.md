# RecapAI: Turning Lectures into Notes and Quizzes

COMP 360 — Introduction to AI · Maheen Zaheer (281136468) · Waleed Khan Sherwani (281132045)

RecapAI takes typed or pasted lecture text (slides, transcripts, or notes) and produces:

1. **Notes**: the most important sentences, selected with **TextRank** (graph-based extractive summarization, Mihalcea & Tarau, 2004).
2. **Key terms**: noun phrases scored with **TF-IDF**. Candidates come from **part-of-speech tagging**.
3. **A quiz**: **fill-in-the-blank** and **short-answer** questions built from the top sentences and their key terms with template-based transformations.

The project does not wrap a large language model. The team implements every step with classical NLP and graph ranking, as the Milestone 1 proposal and Milestone 2 report describe.

## System design

```
Lecture text ─► Input Handler ─► Preprocessing ─► TextRank Summarization ─► Top-ranked sentences (Notes)
 (.txt/.md/      (cleanup,        (sentence split,  (TF-IDF cosine graph +             │
  .pdf/.pptx)     bullets→         stopwords,        NetworkX PageRank)                 ▼
                  sentences)       lemmatization)                        Keyword & Entity Extraction
                                                                          (TF-IDF + POS noun phrases)
                                                                                         │
                         Notes + Quiz Output ◄── Quiz Generator (fill-in-blank, short-answer templates)
                         (CLI text/Markdown/JSON, web UI)
```

| Component (Milestone 2, §3) | Module |
|---|---|
| Input Handler | `recapai/input_handler.py` handles `.txt`, `.md`, `.pdf` (pdfplumber) and `.pptx` (python-pptx) files. It turns bullet points and line breaks into sentences. |
| Preprocessing Module | `recapai/preprocessing.py` uses NLTK for sentence tokenization, stopword removal and WordNet lemmatization. |
| Summarization Engine | `recapai/summarizer.py` builds the sentence-similarity graph, ranks it with PageRank, and filters out redundant sentences. It also holds the lede and random baselines. |
| Keyword & Entity Extraction | `recapai/keywords.py` scores terms with TF-IDF and chunks POS tags into noun phrases (`JJ* NN+`). |
| Quiz Generator | `recapai/quiz.py` holds the fill-in-the-blank generator and the definition-pattern short-answer templates. |
| Output Layer | `recapai/output.py` writes text, Markdown and JSON. `recapai/web.py` is the Flask browser UI with an interactive quiz. |
| Evaluation (§4) | `recapai/evaluation/` computes ROUGE-1/2 and sentence P/R/F1, runs the baselines, and supports the quiz-usability review. |

### Similarity functions (Barrios et al., 2016)

The TextRank graph can use three edge weights, chosen with `--similarity`:

- `tfidf` (default): cosine similarity of TF-IDF sentence vectors.
- `overlap`: the original TextRank word-overlap measure.
- `bm25`: a symmetrised BM25 similarity.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

NLTK data (punkt, stopwords, wordnet, POS tagger) is downloaded automatically on first run. If the download fails, the pipeline falls back to simple regex tokenization.

## Usage

```bash
# Notes + quiz for a lecture (prints to terminal)
python -m recapai recap data/samples/search_algorithms_transcript.txt

# Choose note length, number of questions, similarity function and output format
python -m recapai recap lecture.pdf --notes 6 --questions 8 --similarity bm25 --format md -o recap.md

# Pipe text in
cat notes.txt | python -m recapai recap - --format json

# Browser UI at http://127.0.0.1:5000 (paste text, upload a file, take the quiz)
python -m recapai web
```

### Web app

Open http://127.0.0.1:5000 after `python -m recapai web`.

- **Create**: paste text, or drag in a PDF, PowerPoint, Markdown or text file. Pick a note length (Auto, Brief, Standard or Detailed) and a number of questions. Press <kbd>Ctrl</kbd>+<kbd>Enter</kbd> to generate.
- **Library**: every recap is saved, searchable and renamable. The recaps live in a SQLite file at `~/.recapai/library.db`; set `RECAPAI_DB` to use a different path.
- **Notes**: key terms are highlighted. Each note has a *View in context* link that jumps to its place in the original lecture (the **Source** tab).
- **Flashcards**: one card per key term and per quiz question. Flip a card with <kbd>Space</kbd>, move with <kbd>←</kbd>/<kbd>→</kbd>, mark cards you know, and shuffle the deck.
- **Quiz**: typing answers allows small typos. Short-answer questions are graded by you. The app keeps your best and latest scores and offers *Retry missed*.
- **Export**: Markdown, plain text, flashcard CSV (imports into Anki or Quizlet), or print/save-as-PDF handout with an answer key.
- Light and dark themes.

## Evaluation (Milestone 2, §4)

### 1. Build the reference set

The plan calls for 10–15 lecture samples from 2–3 courses, spanning slides, transcripts and notes. For each sample, a team member marks the 5–6 most important sentences:

```bash
python -m recapai annotate path/to/lecture.txt               # prints numbered sentences
python -m recapai annotate path/to/lecture.txt --pick 3,7,9,12,15 \
    --course "COMP 360" --format transcript --annotator Maheen -o data/eval/lecture.json
```

Use `annotate` to pick sentences. The gold sentences must match the pipeline's own sentence split.

### 2. Summarization quality and baselines

```bash
python -m recapai evaluate         # writes results/eval_report.md and results/eval_results.json
```

The command reports ROUGE-1, ROUGE-2 and sentence-level precision/recall/F1 for TextRank with each similarity function. It compares them against the **lede** baseline (first *k* sentences) and the **random** baseline (averaged over 25 seeds), where *k* is the number of gold sentences. It also breaks results down by input format.

### 3. Quiz quality (manual review)

```bash
python -m recapai quiz-review export     # writes results/quiz_review.csv
# fill the "rating" column with: as_is | minor | not_usable
python -m recapai quiz-review report --out results/quiz_review_report.md
```

The report gives the percentage of questions that are usable as-is, usable with minor editing, or not usable, overall and per question type.

> **Note:** the four lectures in `data/samples/` and their reference annotations in `data/eval/` are **demo placeholders**. They were written to exercise the pipeline and are **not** the team's own coursework or annotations. Before reporting results, replace or extend them with your own Fall 2026 lecture material and your own independent annotations. The numbers in `results/` will then be meaningful.

## Tests

```bash
python -m pytest
```

## Scope and limitations

- Input is English text only. Raw audio and speech-to-text are out of scope.
- The project does not generate multiple-choice distractors. Questions are fill-in-the-blank and short-answer.
- A fill-in-the-blank question can be ambiguous when the source sentence has no single clearly answerable phrase.
- Short-answer questions use definition-style templates ("X is…", "X refers to…", "X is used to…"). Other sentences fall back to a generic "explain this concept" prompt.
- Heavily bulleted slides are turned into sentences heuristically, so the notes may be less fluent than notes from transcripts.
- The reference set is small and annotated by the team, which limits statistical confidence.

## References

- Mihalcea, R., & Tarau, P. (2004). TextRank: Bringing order into texts. *EMNLP*.
- Barrios, F., López, F., Argerich, L., & Wachenchauzer, R. (2016). Variations of the similarity function of TextRank for automated summarization. *arXiv:1602.03606*.
- Nwafor, C. A., & Onyenwe, I. E. (2021). An automated multiple-choice question generation using natural language processing techniques. *arXiv:2103.14757*.
- Gilal, A. R., et al. (2023). Question Guru: An automated multiple-choice question generation system. *LNNS*, 573.
- Gonzalez, H., et al. (2023). Automatically generated summaries of video lectures may enhance students' learning experience. *BEA Workshop*.
- Vora, A. N., et al. (2024). Extractive summarization using extended TextRank algorithm. *ICON*.
