# New-question validation

Commit: `21443368906a6d4249cf51ed9fdf3e761a3dfed1`. 12 new bilingual answerable cases; 24 requests per strategy; one pass, same corpus, no project filter.

| Strategy | Selected precision | Recall | Fixed Precision@6 | Hit | Mean chunks | Median search (s) | Mean serialized context chars | Relative selected precision gain vs basic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| basic | 0.1806 | 0.9583 | 0.1806 | 1.0000 | 6.00 | 0.079 | 3123.3 | +0.00% |
| adaptive | 0.2049 | 0.9167 | 0.1667 | 1.0000 | 5.00 | 0.078 | 2604.4 | +13.46% |
| rerank | 0.2549 | 1.0000 | 0.1944 | 1.0000 | 4.75 | 6.156 | 2503.4 | +41.15% |

## Per-case evidence losses relative to basic

| Strategy | Language | Question | Basic recall | New recall |
|---|---|---|---:|---:|
| adaptive | ru | V11 | 1.0000 | 0.5000 |
| adaptive | en | V11 | 1.0000 | 0.5000 |

Labels are known supporting excerpts, not exhaustive relevance judgments. These are new questions on the same corpus, authored after development; not an independent external dataset. One pass estimates quality, not run-to-run stability. RU/EN are paired, not independent cases. Characters are a size proxy, not tokens. Answer accuracy and abstention are not measured here.
