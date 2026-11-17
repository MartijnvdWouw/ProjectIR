import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from pyserini.search.lucene import LuceneSearcher
from sentence_transformers.cross_encoder import CrossEncoder

DATA_DIR = Path("/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/wiki2")
SPLIT = "test"  # "test" or "validation"

QUERIES_PATH = DATA_DIR / f"{SPLIT}_queries_wiki2.jsonl"
QRELS_PATH = DATA_DIR / f"{SPLIT}_qrels_wiki2.jsonl"
CORPUS_PATH = Path("/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared/corpus_wikipedia_en-20251001_rewritten.jsonl")

COLLECTION_DIR = Path("data/wiki2_collection")
INDEX_DIR = Path("indexes/lucene-index-wiki2-large")

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
TOP_N = 1000  # BM25 candidates per query
BATCH_SIZE = 32


def build_index():
    COLLECTION_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CORPUS_PATH, COLLECTION_DIR / CORPUS_PATH.name)

    subprocess.run(
        [
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection",
            "--input", str(COLLECTION_DIR),
            "--index", str(INDEX_DIR),
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", "4",
            "--storePositions", "--storeDocvectors", "--storeRaw",
        ],
        check=True,
    )


def load_queries():
    queries = dict()
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            query = json.loads(line)
            queries[query["id"]] = query["question"]
    return queries


def load_docs():
    docs = dict()
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            docs[doc["id"]] = doc["contents"]
    return docs


def load_qrels():
    qrels = dict()
    with open(QRELS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            qrel = json.loads(line)
            qid = qrel["query_id"]
            docid = qrel["doc_id"]

            if qid not in qrels:
                qrels[qid] = dict()

            qrels[qid][docid] = qrel["relevance"]
    return qrels


def rerank(queries, docs, searcher, model):
    qrels_rank = dict()

    for i, (qid, q) in enumerate(queries.items(), start=1):
        hits = searcher.search(q, TOP_N)
        pairs = [[q, hit.lucene_document.get('raw')] for hit in hits]

        query_results = []
        if pairs:
            scores = model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=True)
            for hit, score in zip(hits, scores):
                query_results.append([qid, hit.docid, float(score)])

        query_results.sort(key=lambda item: item[2], reverse=True)
        qrels_rank[qid] = query_results

        print(f"Query {i} of {len(queries)} done ({len(hits)} hits)")

    return qrels_rank


def recall(qid, k, qrels, qrels_rank):
    if k <= 0:
        raise ValueError("k must be positive.")

    total_relevant = sum(qrels[qid].values())
    if total_relevant == 0:
        return 0.0

    doc_ids = [rank[1] for rank in qrels_rank[qid][:k]]
    found = sum(qrels[qid].get(doc_id, 0) for doc_id in doc_ids)

    return float(found / total_relevant)


def evaluate(queries, qrels, qrels_rank):
    results_per_query = {
        "recall@3": [],
        "recall@10": [],
        "recall@100": [],
        "recall@1000": [],
    }

    for qid in queries.keys():
        results_per_query["recall@3"].append(recall(qid, 3, qrels, qrels_rank))
        results_per_query["recall@10"].append(recall(qid, 10, qrels, qrels_rank))
        results_per_query["recall@100"].append(recall(qid, 100, qrels, qrels_rank))
        results_per_query["recall@1000"].append(recall(qid, 1000, qrels, qrels_rank))

    results = {}
    for key, values in results_per_query.items():
        if not values:
            raise ValueError("There are no queries to evaluate.")
        results[key] = float(np.mean(values))
    return results


def main():
    # build_index()

    queries = load_queries()
    # docs = load_docs()
    qrels = load_qrels()
    print("Loaded queries:", len(queries))
    print("Queries with relevance judgments:", len(qrels))

    searcher = LuceneSearcher(str(INDEX_DIR))
    searcher.set_bm25(k1=0.9, b=0.4)
    model = CrossEncoder(MODEL_NAME)

    qrels_rank = rerank(queries, None, searcher, model)

    results = evaluate(queries, qrels, qrels_rank)
    print(results)


if __name__ == "__main__":
    main()