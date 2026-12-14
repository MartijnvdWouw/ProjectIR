# TRQA-Wiki2 test (partial corpus, 1,258 queries)

## Step 1.1: Retrieval

All our runs use the partial Wikipedia corpus (5.9M passages) with 8-bit (`Q8_0`) Elephant-1 reranking the top `N = 200` MiniLM candidates (all values in %). Bold = best partial-corpus result per column (`E-R@1000` is unchanged by construction). <sup>Δ</sup> significantly higher than our `BM25 + MiniLM-L6` baseline (*p* < 0.001, paired *t*-test and Wilcoxon); <sup>†</sup> significantly higher than `TourRank (R = 2)` (*p* < 0.01).

| Method | E-R@3 | E-R@10 | E-R@100 | E-R@1000 | nDCG@3 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| *Paper reference (Table 4)* | | | | | | |
| BM25 (paper) | 5.54 | 11.43 | 24.90 | 43.82 | — | — |
| BM25 + MiniLM-L6 (paper) | 2.28 | 6.27 | 19.95 | 43.82 | — | — |
| E5 (paper) | 2.80 | 7.36 | 23.23 | 47.13 | — | — |
| *Partial corpus — Baseline & DM Reranking (N = 200)* | | | | | | |
| BM25 + MiniLM-L6 (baseline) | 3.99 | 10.53 | 30.21 | 41.97 | 7.69 | 8.56 |
| + TourRank (R = 1) | 10.13<sup>Δ</sup> | 19.99<sup>Δ</sup> | 34.20<sup>Δ</sup> | 41.97 | 21.83<sup>Δ</sup> | 18.98<sup>Δ</sup> |
| + TourRank (R = 2) | 10.19<sup>Δ</sup> | 20.56<sup>Δ</sup> | 34.09<sup>Δ</sup> | 41.97 | 22.28<sup>Δ</sup> | 19.39<sup>Δ</sup> |
| + Pointwise | **11.07**<sup>Δ†</sup> | **21.89**<sup>Δ†</sup> | **34.64**<sup>Δ†</sup> | 41.97 | **23.96**<sup>Δ†</sup> | **21.22**<sup>Δ†</sup> |

## Step 1.2: End-to-end QA

All our runs use 4-bit quantized Search-R1 / Qwen2.5-7B alongside 8-bit (`Q8_0`) Elephant-1 under limited GPU memory, with strict answer parsing (all values in %). Bold = best result among our completed runs per panel. <sup>Δ</sup> significantly higher than our `BM25 + MiniLM-L6` baseline (*p* < 0.05, exact paired McNemar test); <sup>\*</sup> per-question outputs not yet available for paired significance testing.

| Method | EM | SM10 | SM20 | SM50 | SM90 |
|---|---:|---:|---:|---:|---:|
| ***Deep Research Agent — Search-R1 (4-bit)*** | | | | | |
| Paper reference: Search-R1 (E5, Table 8) | 4.76 | 15.18 | 17.17 | 26.23 | 53.49 |
| BM25 + MiniLM-L6 (baseline) | 5.09 | 16.69 | 18.12 | 27.82 | 54.93 |
| DM Query Adjustment: + Query Type<sup>\*</sup> | 5.01 | 16.69 | 18.20 | 26.79 | 52.38 |
| DM Query Adjustment: + Query Generation<sup>\*</sup> | 5.56 | 17.49 | 19.24 | 29.33 | 56.52 |
| DM Reranking (N = 20): + TourRank (R = 1, full context) | **6.68**<sup>Δ</sup> | 18.28<sup>Δ</sup> | 19.55 | 31.64<sup>Δ</sup> | 66.06<sup>Δ</sup> |
| DM Reranking (N = 20): + Pointwise (full context) | 6.52<sup>Δ</sup> | 18.20<sup>Δ</sup> | 20.03<sup>Δ</sup> | **32.99**<sup>Δ</sup> | 66.77<sup>Δ</sup> |
| DM Reranking (N = 20): + Pointwise (no context) | 6.28 | **18.68**<sup>Δ</sup> | **20.19**<sup>Δ</sup> | 31.72<sup>Δ</sup> | **67.97**<sup>Δ</sup> |
| ***Single-Step Retriever (K = 50, Qwen2.5-7B-Instruct, 4-bit)*** | | | | | |
| Paper reference: E5 & Qwen2.5-7B (Table 8) | 3.42 | 7.00 | 8.82 | 14.47 | 24.32 |
| BM25 + MiniLM-L6 (baseline) | 8.51 | 20.43 | 25.12 | 40.38 | 65.50 |
| DM Reranking (N = 200): + TourRank (R = 1) | 8.19 | 21.14 | 26.31 | 46.74<sup>Δ</sup> | 66.53 |
| DM Reranking (N = 200): + TourRank (R = 2) | 8.27 | 20.51 | 26.23 | **47.38**<sup>Δ</sup> | **68.44** |
| DM Reranking (N = 200): + Pointwise | **8.74** | **21.54** | **27.66**<sup>Δ</sup> | 47.06<sup>Δ</sup> | 66.85 |
