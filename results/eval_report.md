# RecapAI Summarization Evaluation

Reference samples: 14 (k = number of gold sentences per sample; random baseline averaged over 25 seeds).

Annotator(s): AI draft (independent of system output) - replace with team annotation.

## Mean scores

| System | ROUGE-1 P | ROUGE-1 R | ROUGE-1 F1 | ROUGE-2 P | ROUGE-2 R | ROUGE-2 F1 | Sent. P | Sent. R | Sent. F1 |
|---|---|---|---|---|---|---|---|---|---|
| textrank-tfidf | 0.416 | 0.389 | 0.399 | 0.216 | 0.208 | 0.211 | 0.193 | 0.193 | 0.193 |
| textrank-overlap | 0.442 | 0.453 | 0.444 | 0.292 | 0.303 | 0.296 | 0.290 | 0.290 | 0.290 |
| textrank-bm25 | 0.448 | 0.495 | 0.466 | 0.300 | 0.336 | 0.314 | 0.295 | 0.295 | 0.295 |
| lede | 0.382 | 0.292 | 0.327 | 0.189 | 0.151 | 0.167 | 0.143 | 0.143 | 0.143 |
| random | 0.383 | 0.311 | 0.339 | 0.190 | 0.157 | 0.170 | 0.147 | 0.147 | 0.147 |

## Paired comparison against baselines (ROUGE-1 F1, per sample)

| System | vs | Wins | Mean ROUGE-1 F1 gain | 95% bootstrap CI | Significant? |
|---|---|---|---|---|---|
| textrank-tfidf | lede | 11/14 | +0.073 | [-0.019, +0.156] | no |
| textrank-tfidf | random | 10/14 | +0.060 | [+0.009, +0.111] | yes |
| textrank-overlap | lede | 8/14 | +0.117 | [+0.025, +0.211] | yes |
| textrank-overlap | random | 11/14 | +0.105 | [+0.045, +0.162] | yes |
| textrank-bm25 | lede | 10/14 | +0.140 | [+0.054, +0.226] | yes |
| textrank-bm25 | random | 12/14 | +0.127 | [+0.074, +0.180] | yes |

## By input format

| Format | Samples | textrank-tfidf ROUGE-1 F1 | lede ROUGE-1 F1 | random ROUGE-1 F1 |
|---|---|---|---|---|
| notes | 1 | 0.597 | 0.622 | 0.485 |
| slides | 13 | 0.384 | 0.304 | 0.328 |
