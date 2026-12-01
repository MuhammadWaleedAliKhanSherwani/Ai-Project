# RecapAI Summarization Evaluation

Reference samples: 8 (k = number of gold sentences per sample; random baseline averaged over 25 seeds).

Annotator(s): AI draft (independent of system output) - replace with team annotation.

## Mean scores

| System | ROUGE-1 P | ROUGE-1 R | ROUGE-1 F1 | ROUGE-2 P | ROUGE-2 R | ROUGE-2 F1 | Sent. P | Sent. R | Sent. F1 |
|---|---|---|---|---|---|---|---|---|---|
| textrank-tfidf | 0.363 | 0.327 | 0.341 | 0.144 | 0.133 | 0.138 | 0.146 | 0.146 | 0.146 |
| textrank-overlap | 0.420 | 0.421 | 0.418 | 0.279 | 0.283 | 0.280 | 0.292 | 0.292 | 0.292 |
| textrank-bm25 | 0.391 | 0.434 | 0.408 | 0.241 | 0.269 | 0.252 | 0.250 | 0.250 | 0.250 |
| lede | 0.306 | 0.215 | 0.247 | 0.094 | 0.075 | 0.082 | 0.062 | 0.062 | 0.062 |
| random | 0.340 | 0.265 | 0.293 | 0.135 | 0.107 | 0.118 | 0.093 | 0.092 | 0.093 |

## Paired comparison against baselines (ROUGE-1 F1, per sample)

| System | vs | Wins | Mean ROUGE-1 F1 gain | 95% bootstrap CI | Significant? |
|---|---|---|---|---|---|
| textrank-tfidf | lede | 7/8 | +0.094 | [-0.027, +0.203] | no |
| textrank-tfidf | random | 5/8 | +0.048 | [-0.003, +0.106] | no |
| textrank-overlap | lede | 5/8 | +0.171 | [+0.045, +0.295] | yes |
| textrank-overlap | random | 7/8 | +0.125 | [+0.039, +0.199] | yes |
| textrank-bm25 | lede | 7/8 | +0.161 | [+0.059, +0.262] | yes |
| textrank-bm25 | random | 7/8 | +0.114 | [+0.057, +0.170] | yes |

## By input format

| Format | Samples | textrank-tfidf ROUGE-1 F1 | lede ROUGE-1 F1 | random ROUGE-1 F1 |
|---|---|---|---|---|
| slides | 8 | 0.341 | 0.247 | 0.293 |
