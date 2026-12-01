# RecapAI Quiz Usability Review

Rated 135 of 135 questions.

| Question type | Rated | Usable as-is | Minor editing | Not usable | Usable total |
|---|---|---|---|---|---|
| all | 135 | 24 (18%) | 31 (23%) | 80 (59%) | **41%** |
| fill_in_blank | 67 | 20 (30%) | 22 (33%) | 25 (37%) | **63%** |
| short_answer | 68 | 4 (6%) | 9 (13%) | 55 (81%) | **19%** |

Ratings are a **draft by an AI reviewer** working only from the exported CSV (`results/quiz_review.csv`), not the team's own review. The plan (Milestone 2, §4) calls for the team to rate the questions, so re-rate them before reporting.

## Main failure patterns

- The generic short-answer fallback ("Briefly explain the following concept from the lecture: X") causes most short-answer failures. X is often not a real concept, and the "answer" is just the source sentence.
- Multi-column slides, tables and diagrams are extracted as merged "word salad" lines, which spoil both question types.
- Some fill-in-the-blank items blank a trivial word or a slide title, or depend on context that is missing ("Previously…", "This").
- Clean definitional sentences work well with both types, and so does the "What does X do?" template.
