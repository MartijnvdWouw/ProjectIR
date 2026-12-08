"""
Chooses the MiniLM prior (function and lambda) for TourRank and Pointwise comparison on validation, using the rerank logs of
the --no-prior validation runs. Writes run_output/prior_choice.json, which run_elephant.py reads.

    python tune_prior.py
    python tune_prior.py --report LOG [LOG ...] --split test    (sensitivity tables only)
"""
import argparse
import json
import os
from collections import OrderedDict

from inspiration import ElephantTypes, entity_recall_at_k, fuse, ndcg_at_k, order_by, recall_at_k
from run_elephant import load_qrels_decrypted

PRIORS = ["sigmoid", "softmax", "minmax", "loglinear", "linear", "dcg", "rrf"]  # tie-break order
LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
METRICS = {
    "ndcg@3": (3, lambda ids, gold: ndcg_at_k(ids, gold, 3)),
    "entity_recall@3": (3, lambda ids, gold: entity_recall_at_k(ids, gold, 3)),
    "entity_recall@10": (10, lambda ids, gold: entity_recall_at_k(ids, gold, 10)),
    "entity_recall@100": (100, lambda ids, gold: entity_recall_at_k(ids, gold, 100)),
    "recall@100": (100, lambda ids, gold: recall_at_k(ids, gold, 100)),
}
METHOD = {ElephantTypes.RERANK_POINTWISE: "pointwise", ElephantTypes.RERANK_TOURNAMENT: "tourrank"}


def load_log(path):
    entries = OrderedDict()
    with open(path, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e.get("fallback") or "cands" not in e:
                continue
            entries[(e["qid"], e["step"], e["query"])] = e  # resumed runs can log a search twice
    return list(entries.values())


def ranking(e, prior, lam):
    docs = [{"id": i, "minilm_rank": r, "minilm_score": s} for i, r, s, _ in e["cands"]]
    points = {i: v for i, _, _, v in e["cands"]}
    final = fuse(docs, points, e.get("max_points", 1.0), prior, lam)
    return [d["id"] for d in order_by(docs, final)]


def sweep(entries, qrels, metric):
    k, fn = METRICS[metric]
    usable = [e for e in entries if len(e["cands"]) >= k and e["qid"] in qrels]
    table = {}
    for prior in PRIORS:
        for lam in (LAMBDAS if prior != "rrf" else [None]):
            vals = [fn(ranking(e, prior, lam or 0.0), qrels[e["qid"]]) for e in usable]
            table[(prior, lam)] = sum(vals) / len(vals) if vals else float("nan")
    return table, len(usable)


def print_table(name, table, metric, n):
    print(f"\n=== {name}: mean {metric} over {n} searches (rows: prior, columns: lambda; lambda 0 = the DM alone)")
    print(f"{'prior':10s}" + "".join(f"{lam:>7.1f}" for lam in LAMBDAS))
    for prior in PRIORS:
        if prior == "rrf":
            print(f"{prior:10s}{table[(prior, None)]:7.3f}  (no lambda)")
        else:
            print(f"{prior:10s}" + "".join(f"{table[(prior, lam)]:7.3f}" for lam in LAMBDAS))


def choose(table):
    best = max(v for v in table.values() if v == v)
    tied = [key for key, v in table.items() if v >= best - 1e-9]
    prior, lam = sorted(tied, key=lambda pl: (1.0 if pl[1] is None else pl[1], PRIORS.index(pl[0])))[0]
    if lam == 0.0:
        return {"fusion": "none", "lambda": 0.0, "score": best}
    return {"fusion": prior, "lambda": 0.0 if lam is None else lam, "score": best}


def main():
    ME = os.environ.get("TRQA_ME", "/vol/csedu-nobackup/course/I00041_informationretrieval/users/tphilipsen")
    SHARED = os.environ.get("TRQA_SHARED", "/vol/csedu-nobackup/course/I00041_informationretrieval/shared")
    DATA = os.environ.get("TRQA_DATA", f"{SHARED}/trqa/data/wiki2")
    OUT = f"{ME}/run_output"
    p = argparse.ArgumentParser()
    p.add_argument("--metric", choices=list(METRICS), default="ndcg@3", help="selection metric")
    p.add_argument("--logs", nargs="+", default=[f"{OUT}/validation_retrieval_pointwise_noprior_partial_rerank_log.jsonl",
                                                   f"{OUT}/validation_retrieval_tourrank_noprior_partial_rerank_log.jsonl"])
    p.add_argument("--report", nargs="+", default=None, help="only print the tables for these logs")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--out", default=f"{OUT}/prior_choice.json")
    a = p.parse_args()
    qrels = load_qrels_decrypted(f"{DATA}/{a.split}_qrels_wiki2.jsonl")

    if a.report:
        for path in a.report:
            entries = load_log(path)
            for metric in METRICS:
                table, n = sweep(entries, qrels, metric)
                if n:
                    print_table(f"{os.path.basename(path)} (sensitivity only)", table, metric, n)
        return

    assert a.split == "validation", "the prior is chosen on validation only"
    choice = {"metric": a.metric}
    for path in a.logs:
        if not os.path.exists(path):
            print(f"skip: {path} not found")
            continue
        entries = load_log(path)
        method = METHOD[entries[0]["type"]]
        assert all(e.get("fusion") == "none" for e in entries), f"{path}: validation runs must use --no-prior"
        table, n = sweep(entries, qrels, a.metric)
        print_table(f"{method} ({os.path.basename(path)})", table, a.metric, n)
        choice[method] = {**choose(table), "n_searches": n, "log": os.path.basename(path)}
        print(f"-> {method}: {choice[method]}")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(choice, f, indent=2)
    print(f"\nWritten {a.out}; the test runs read it.")


if __name__ == "__main__":
    main()
