# RecapAI Summarization Evaluation

Reference samples: 12 (k = number of gold sentences per sample; random baseline averaged over 25 seeds).

Annotator(s): Maheen.

## Mean scores

| System | ROUGE-1 P | ROUGE-1 R | ROUGE-1 F1 | ROUGE-2 P | ROUGE-2 R | ROUGE-2 F1 | Sent. P | Sent. R | Sent. F1 |
|---|---|---|---|---|---|---|---|---|---|
| textrank-tfidf | 0.506 | 0.461 | 0.480 | 0.302 | 0.272 | 0.284 | 0.217 | 0.217 | 0.217 |
| textrank-overlap | 0.520 | 0.534 | 0.522 | 0.363 | 0.367 | 0.360 | 0.314 | 0.314 | 0.314 |
| textrank-bm25 | 0.507 | 0.553 | 0.523 | 0.340 | 0.368 | 0.349 | 0.300 | 0.300 | 0.300 |
| lede | 0.543 | 0.413 | 0.463 | 0.360 | 0.276 | 0.309 | 0.253 | 0.253 | 0.253 |
| random | 0.427 | 0.342 | 0.376 | 0.208 | 0.170 | 0.186 | 0.153 | 0.153 | 0.153 |

## Paired comparison against baselines (ROUGE-1 F1, per sample)

| System | vs | Wins | Mean ROUGE-1 F1 gain | 95% bootstrap CI | Significant? |
|---|---|---|---|---|---|
| textrank-tfidf | lede | 5/12 | +0.017 | [-0.068, +0.109] | no |
| textrank-tfidf | random | 11/12 | +0.104 | [+0.053, +0.157] | yes |
| textrank-overlap | lede | 8/12 | +0.059 | [-0.022, +0.144] | no |
| textrank-overlap | random | 11/12 | +0.146 | [+0.085, +0.204] | yes |
| textrank-bm25 | lede | 6/12 | +0.060 | [-0.036, +0.162] | no |
| textrank-bm25 | random | 11/12 | +0.147 | [+0.090, +0.202] | yes |

## By input format

| Format | Samples | textrank-tfidf ROUGE-1 F1 | lede ROUGE-1 F1 | random ROUGE-1 F1 |
|---|---|---|---|---|
| notes | 1 | 0.753 | 0.734 | 0.506 |
| slides | 11 | 0.455 | 0.438 | 0.364 |
