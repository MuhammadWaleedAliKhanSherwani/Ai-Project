# RecapAI: Turning Lectures into Notes and Quizzes

COMP 360 — Introduction to AI · Maheen Zaheer (281136468) · Waleed Khan Sherwani (281132045)

RecapAI takes typed or pasted lecture text (slides, transcripts, or notes) and produces:

1. **Notes**: the most important sentences, selected with **TextRank** (graph-based extractive summarization, Mihalcea & Tarau, 2004).
2. **Key terms**: noun phrases scored with **TF-IDF**. Candidates come from **part-of-speech tagging**. Each term is explained with the sentence where the lecture itself defines it, found with **definition patterns** ("X is a…", "X refers to…", "…is called X"). If the lecture never defines it, the sentence it came from is shown instead.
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
| Input Handler | `recapai/input_handler.py` handles `.txt`, `.md`, `.pdf` (pdfplumber), `.pptx` (python-pptx) and `.docx` files. It removes slide headers/footers that repeat across pages and turns bullet points and line breaks into sentences. |
| Preprocessing Module | `recapai/preprocessing.py` uses NLTK for sentence tokenization, stopword removal and WordNet lemmatization. It drops slide debris (headings, questions, formulas, timing lines, verb-less labels) before ranking. |
| Summarization Engine | `recapai/summarizer.py` builds the sentence-similarity graph, ranks it with PageRank, and filters out redundant sentences. It also holds the lede and random baselines. |
| Keyword & Entity Extraction | `recapai/keywords.py` scores terms with TF-IDF and chunks POS tags into noun phrases (`JJ* NN+`). `find_definition` then looks for the sentence that defines each term, using weighted regex patterns. |
| Quiz Generator | `recapai/quiz.py` holds the fill-in-the-blank generator and the definition-pattern short-answer templates. |
| Output Layer | `recapai/output.py` writes text, Markdown, JSON and the flashcard CSV. `recapai/pdf_export.py` builds the PDF handout with fpdf2. `recapai/web.py` is the Flask browser UI with an interactive quiz. |
| Evaluation (§4) | `recapai/evaluation/` computes ROUGE-1/2 and sentence P/R/F1, runs the baselines, and supports the quiz-usability review. |

### Similarity functions (Barrios et al., 2016)

The TextRank graph can use three edge weights, chosen with `--similarity`:

- `bm25` (default): a symmetrised BM25 similarity. It is the default because it tied for the best ROUGE-1 score in the evaluation below and was best on the earlier AI-drafted reference set.
- `tfidf`: cosine similarity of TF-IDF sentence vectors. This was the original default. It was the weakest of the three on every measure, which is why the default was changed.
- `overlap`: the original TextRank word-overlap measure.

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

- **Create**: paste text, or drag in a PDF, PowerPoint, Word, Markdown or text file. Pick a note length (Auto, Brief, Standard or Detailed) and a number of questions. Press <kbd>Ctrl</kbd>+<kbd>Enter</kbd> to generate.
- **Library**: every recap is saved, searchable and renamable. The recaps live in a SQLite file at `~/.recapai/library.db`; set `RECAPAI_DB` to use a different path.
- **Notes**: key terms are highlighted. Each note has a *View in context* link that jumps to its place in the original lecture (the **Source** tab).
- **Key terms**: each term is labelled **Defined in lecture** when the lecture defines it, and shows that sentence. Otherwise it is labelled **Used in context** and shows the sentence it was taken from. Definitions always come from the lecture, never from a dictionary or a language model, so they use the lecture's own meaning. For example, "kernel" means the OS core in an operating-systems lecture, not a seed. The Markdown and Anki exports use the same definitions, and the Anki export uses the same recall cards.
- **Flashcards**: one card per key term and per quiz question. If the lecture defines a term, its card shows the term and the definition. If not, the card is a recall card: the sentence with the term blanked out, and the term on the back. Recall cards that repeat a quiz question are skipped. Flip a card with <kbd>Space</kbd>, move with <kbd>←</kbd>/<kbd>→</kbd>, mark cards you know, and shuffle the deck.
- **Quiz**: typing answers allows small typos. Short-answer questions are graded by you. The app keeps your best and latest scores and offers *Retry missed*.
- **Export**: a downloadable **PDF handout** with notes, key terms and their definitions, the quiz, and the answer key on a separate page. Also Markdown, plain text, and a flashcard CSV that imports into Anki or Quizlet.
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

### Reference set and current results

- `data/eval/` holds the **main reference set**: 12 lectures from 4 courses, each with 5–6 gold sentences marked by a team member (Maheen) from the numbered sentence list, before looking at the system's output.

  | Course | Lectures |
  |---|---|
  | COMP 360 Introduction to AI | 8 (7 slide decks, 1 reader in `notes` format) |
  | Parallel Computing | 2 |
  | Software Engineering | 1 |
  | Computer Networks | 1 |

- `data/eval_ai_draft/` holds 8 more COMP 360 lectures whose gold sentences are **AI drafts**: an AI annotator chose them from the numbered sentence lists without seeing system output. They are kept apart from the main results and used only as a secondary check.
- `data/lectures/` holds the extracted lecture text that the reference files point to. The folder is gitignored because it contains instructor material, so the evaluation cannot be re-run from the repository alone. To reproduce it, extract the same documents into that folder (for example with `recapai.input_handler.load_file`).
- `data/samples/` holds four short demo lectures written to exercise the pipeline. They are not part of the evaluation.

Main results on the 12 team-annotated lectures (`results/eval_report.md`):

| System | ROUGE-1 F1 | ROUGE-2 F1 | Sentence F1 |
|---|---|---|---|
| TextRank, BM25 similarity (default) | **0.523** | 0.349 | 0.300 |
| TextRank, overlap similarity | 0.522 | **0.360** | **0.314** |
| TextRank, TF-IDF similarity (original default) | 0.480 | 0.284 | 0.217 |
| Lede (first *k* sentences) | 0.463 | 0.309 | 0.253 |
| Random (25 seeds) | 0.376 | 0.186 | 0.153 |

Paired comparison on ROUGE-1 F1 (per lecture, 95% bootstrap confidence interval):

| System | vs random | vs lede |
|---|---|---|
| BM25 | 11/12 wins, +0.147 [+0.090, +0.202], **significant** | 6/12 wins, +0.060 [−0.036, +0.162], not significant |
| Overlap | 11/12 wins, +0.146 [+0.085, +0.204], **significant** | 8/12 wins, +0.059 [−0.022, +0.144], not significant |
| TF-IDF | 11/12 wins, +0.104 [+0.053, +0.157], **significant** | 5/12 wins, +0.017 [−0.068, +0.109], not significant |

What the results show:

- **TextRank finds the important sentences far better than chance.** All three variants beat the random baseline on 11 of 12 lectures, and the gain is significant.
- **TextRank does not reliably beat the lead baseline.** BM25 and overlap are ahead of lede on average, but the confidence intervals include zero. On ROUGE-2 and sentence F1, lede is ahead of the TF-IDF variant.
- **Why lede is strong here:** 34% of the team's gold sentences come from the first quarter of each lecture, because lectures tend to open with definitions and the main idea. Lede gets those for free. TextRank does not use sentence position, so its advantage shows on lectures where the key content is spread out (Computer Networks chapter 1: BM25 0.391 vs lede 0.120; decision trees: 0.642 vs 0.294). Lede wins on lectures that state their key definitions up front (machine-learning intro: lede 0.685 vs BM25 0.496).
- **The similarity function matters** (Barrios et al., 2016). BM25 and overlap are effectively tied (0.523 vs 0.522 ROUGE-1). TF-IDF, the original default, is the weakest variant on every measure.

**Iteration: changing the default similarity.** The first version of RecapAI used TF-IDF similarity. After comparing the three similarity functions, the team made BM25 the default, because TF-IDF was consistently the weakest and BM25 was tied for best.

**Secondary check (8 AI-drafted lectures, `results/ai_draft_check/eval_report.md`):** BM25 (ROUGE-1 0.408) and overlap (0.418) beat both lede (0.247) and random (0.293) with significance, and TF-IDF (0.341) is again the weakest TextRank variant. Only 23% of the AI-drafted gold sentences come from the first quarter of a lecture, which explains why lede is much weaker on this set. The gap between the two sets shows that the scores depend on who marks the reference sentences.

**Quiz usability review** (`results/quiz_review_report.md`). A team member (Maheen) rated 60 questions, 5 per lecture from the 12 main lectures, generated with the BM25 default:

| Question type | Rated | Usable as-is | Minor editing | Not usable | Usable total |
|---|---|---|---|---|---|
| all | 60 | 28 (47%) | 22 (37%) | 10 (17%) | **83%** |
| fill-in-the-blank | 35 | 20 (57%) | 12 (34%) | 3 (9%) | **91%** |
| short-answer | 25 | 8 (32%) | 10 (40%) | 7 (28%) | **72%** |

- Fill-in-the-blank questions are more reliable than short-answer ones.
- Most problems come from the slide text, not from the question templates: slide table headers, diagram labels and merged bullet points become "sentences" (genetic algorithms had 3 of 5 unusable).
- Other recurring problems: blanking a generic word ("data") instead of the key concept, splitting a multi-word term ("Hill | climbing"), questions that lack context ("What does the algorithm do?"), and occasional grammar errors in short-answer questions.
- Lectures with clean, sentence-like text (both Parallel lectures, Software Engineering, the machine-learning lectures) had all 5 questions usable.

An earlier AI-drafted review of 135 questions, made with the old TF-IDF default, is kept in `results/ai_draft_check/quiz_review_report_ai_draft.md` for reference (41% usable).

## Tests

```bash
python -m pytest
```

## Scope and limitations

- Input is English text only. Raw audio and speech-to-text are out of scope.
- The project does not generate multiple-choice distractors. Questions are fill-in-the-blank and short-answer.
- A fill-in-the-blank question can be ambiguous when the source sentence has no single clearly answerable phrase.
- Short-answer questions use definition-style templates ("X is…", "X refers to…", "X is used to…"). Other sentences fall back to a generic "explain this concept" prompt.
- Key term definitions are only found when the lecture states them in a recognisable form. Across the 4 samples and 20 local lectures, 30 of 233 key terms (13%) got a lecture definition. Transcripts and readers get many more than slide decks, which rarely define terms in full sentences. A slide heading such as "Fuzzy Sets: Membership Can Be Partial" can occasionally be taken as a definition.
- Heavily bulleted slides are turned into sentences heuristically, so the notes may be less fluent than notes from transcripts.
- pdfplumber reads two-column slides row by row, so sentences from side-by-side columns can be merged into one garbled line.
- The main reference set has 12 lectures from 4 courses, but 11 of them are slide decks and only one is a reader (notes). There are no transcripts, so the per-format breakdown is not meaningful.
- The 12 lectures were annotated by one team member. With a single annotator there is no inter-annotator agreement, and the scores reflect one person's idea of what is important. The AI-drafted set shows that a different annotator can change the conclusions.
- The reference set is small, which limits statistical confidence.
- TextRank ignores sentence position. A hybrid that gives early sentences a small boost could combine its strengths with the lead baseline's.

## References

- Mihalcea, R., & Tarau, P. (2004). TextRank: Bringing order into texts. *EMNLP*.
- Barrios, F., López, F., Argerich, L., & Wachenchauzer, R. (2016). Variations of the similarity function of TextRank for automated summarization. *arXiv:1602.03606*.
- Nwafor, C. A., & Onyenwe, I. E. (2021). An automated multiple-choice question generation using natural language processing techniques. *arXiv:2103.14757*.
- Gilal, A. R., et al. (2023). Question Guru: An automated multiple-choice question generation system. *LNNS*, 573.
- Gonzalez, H., et al. (2023). Automatically generated summaries of video lectures may enhance students' learning experience. *BEA Workshop*.
- Vora, A. N., et al. (2024). Extractive summarization using extended TextRank algorithm. *ICON*.
