# TRQA-Wiki2 test (1258 queries)

<!-- Rows marked *partial index* use `lucene-index-wiki2-small` (partial corpus, 5.9M docs), as in the paper's Table 8 and in the reranking runs. The other rows used `lucene-index-wiki2-large` (built from the full corpus by creatingIndex.py). -->

## DRA: Search-R1

| Run | EM | SM10 | SM20 | SM50 | SM90 |
|---|---|---|---|---|---|
| Paper (Table 8, E5) | 4.76 | 15.18 | 17.17 | 26.23 | 53.49 |
| 4-bit, top_p 1.0 | 5.56 | 17.49 | 19.00 | 28.46 | 54.93 |
| 4-bit, top_p 0.9 | 5.48 | 17.33 | 18.92 | 29.09 | 57.00 |
| fp16, top_p 0.9 | 6.60 | 18.20 | 20.03 | 31.88 | 61.29 |
| 4-bit, top_p 0.9, *partial index* (job 12649019) | 5.09 | 16.69 | 18.12 | 27.82 | 54.93 |
| result query type 4-bit | 5.01 | 16.69 | 18.20 | 26.79 | 52.38 |
| result query generation 4-bit | 5.56 | 17.49 | 19.24 | 29.33 | 56.52 |
 
## Single-step retriever, K=50

| Run | EM | SM10 | SM20 | SM50 | SM90 |
|---|---|---|---|---|---|
| Paper (Table 8, E5 & Qwen2.5-7b) | 3.42 | 7.00 | 8.82 | 14.47 | 24.32 |
| 4-bit, top_p 0.9, strict | 7.79 | 19.40 | 23.37 | 40.86 | 63.59 |
| 4-bit, top_p 0.9, lenient | 7.87 | 19.55 | 23.53 | 41.34 | 64.47 |
| fp16, top_p 0.9, strict | 5.25 | 13.51 | 16.30 | 29.97 | 43.56 |
| fp16, top_p 0.9, lenient | 8.43 | 19.79 | 24.48 | 46.58 | 70.19 |
| 4-bit, top_p 0.9, strict, *partial index* (job 12649021) | 8.51 | 20.43 | 25.12 | 40.38 | 65.50 |
| 4-bit, top_p 0.9, lenient, *partial index* (job 12649021) | 8.66 | 20.83 | 25.60 | 41.10 | 66.85 |

## Step 1.1: retrieval only, *partial index*

<!-- The TRQA question is the query and 1,000 passages are ranked. E-R = entity recall, R = passage recall; all in %. -->

| Run | E-R@3 | E-R@10 | E-R@50 | E-R@100 | E-R@1000 | R@100 | nDCG@3 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| Baseline paper: | 2.28 | 6.27 | NA | 19.95 | 43.82 | NA | NA | NA |
| Baseline: BM25 + MiniLM | 2.47 | 7.39 | NA | 27.89 | 46.91 | NA | NA | NA |
| Baseline: BM25 + MiniLM 4-bit (Colab L4) | 3.99 | 10.53 | 23.96 | 30.21 | 41.97 | 20.51 | 7.69 | 8.56 |

## Validation tuning runs (first 500 validation queries, *partial index*)

<!-- Not test results: the decision model ranks the top N alone (no MiniLM prior). `tune_prior.py` uses these runs only to choose the prior and λ for the test runs. -->

| Run | E-R@3 | E-R@10 | E-R@50 | E-R@100 | E-R@1000 | R@100 | nDCG@3 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| Tourrank, no prior (N = 20) | 7.06 | 12.15 | 20.65 | 26.07 | 37.55 | 18.73 | 19.86 | 14.08 |
