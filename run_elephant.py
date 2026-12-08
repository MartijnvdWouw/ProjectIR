import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from inspiration import (ElephantRetriever, ElephantTypes, RerankRetriever, SearchR1_Model, SingleRetrieval,
                         clean_gold_for_numeric, clean_prediction_for_numeric, evaluate_entity_retrieval,
                         evaluate_retrieval_ranking, load_qrels, soft_exact_match)
import base64, hashlib

def _decrypt(ciphertext_b64, password):
    data = base64.b64decode(ciphertext_b64)
    key = hashlib.sha256(password.encode()).digest()
    key = (key * (len(data) // len(key) + 1))[:len(data)]
    return bytes(a ^ b for a, b in zip(data, key)).decode("utf-8")

def load_dataset(dataset_file):
    """Load dataset from JSONL file."""
    query_ids, test_dataset = [], {}
    if os.path.exists(dataset_file):
        with open(dataset_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                if data.get('canary'):
                    data['question'] = _decrypt(data['question'], data['canary'])
                    data['answer'] = _decrypt(data['answer'], data['canary'])                
                
                qid = data.get('qid', data.get('id'))
                if qid:
                    data['qid'] = qid
                    query_ids.append(qid)
                    test_dataset[qid] = data
    return query_ids, test_dataset

def load_qrels_decrypted(qrel_file):
    """load_qrels, but also decrypts the doc ids of the test qrels."""
    qrels = {}
    with open(qrel_file, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["relevance"] > 0:
                pid = _decrypt(q["doc_id"], q["canary"]) if q.get("canary") else q["doc_id"]
                qrels.setdefault(q["query_id"], []).append(pid)
    return qrels

def _get_soft_match_value(record, pct):
    """Fetch stored soft match value for a tolerance pct from a result record."""
    soft_matches = record.get('soft_matches')
    if not isinstance(soft_matches, dict):
        return None

    key_variants = [pct, str(pct)]
    if isinstance(pct, float) and pct.is_integer():
        key_variants.extend([int(pct), str(int(pct))])

    for key in key_variants:
        if key in soft_matches:
            return soft_matches[key]
    return None

def aggregate_generation_metrics_from_file(output_file, tolerance_percentages):
    """
    Aggregate generation metrics across every result stored in output_file.
    This allows resumed runs to report metrics over both past and newly processed queries.
    """
    if not os.path.exists(output_file):
        return None

    exact_match_count = 0
    soft_match_counts = {pct: 0 for pct in tolerance_percentages}
    total_count = 0

    with open(output_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            total_count += 1

            prediction = str(data.get('prediction', ''))
            gt_answer = str(data.get('gt_answer', ''))

            exact_match = data.get('exact_match')
            if exact_match is None:
                exact_match = soft_exact_match(prediction, gt_answer, decimals=3, tolerance_pct=None)['exact_match']
            if exact_match:
                exact_match_count += 1

            for pct in tolerance_percentages:
                soft_match = _get_soft_match_value(data, pct)
                if soft_match is None:
                    soft_match = soft_exact_match(prediction, gt_answer, decimals=3, tolerance_pct=pct)['soft_match']
                if soft_match:
                    soft_match_counts[pct] += 1

    if total_count == 0:
        return None

    return {
        "n": total_count,
        "exact_match_count": exact_match_count,
        "soft_match_counts": soft_match_counts,
        "exact_match": exact_match_count / total_count,
        "soft_exact_match": {pct: soft_match_counts[pct] / total_count for pct in tolerance_percentages},
    }


def get_existing_results(output_file):
    """Get already processed query IDs for resumption."""
    generated_qids = set()
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                if 'qid' in data:
                    generated_qids.add(data['qid'])
    return generated_qids


def run_generation_evaluation(args):
    """
    Generation evaluation pipeline.

    For each query:
    1. Get prediction and ranked list (method-dependent)
    2. Evaluate against ground truth using exact/soft match
    3. Save results
    """
    print("=" * 70)
    print("GENERATION EVALUATION PIPELINE")
    print("=" * 70)

    # Load qrels when using oracle retriever or for deep_research retrieval evaluation
    if not Path(args.qrel_file).exists():
        print(f"Warning: Qrel file not found for deep_research retrieval eval: {args.qrel_file}")
        args.qrels = {}
    else:
        print("=== Loading QRels ===")
        args.qrels = load_qrels(args.qrel_file) #Qrel dataset
        print(f"Loaded qrels for {len(args.qrels)} queries")

    # Load dataset
    print("\n=== Loading Dataset ===")
    query_ids, test_dataset = load_dataset(args.dataset_file) #Queries dataset
    print(f"Total queries: {len(test_dataset)}")

    # Get existing results for resumption
    generated_qids = get_existing_results(args.output_file)
    filtered_dataset = {qid: data for qid, data in test_dataset.items() if qid not in generated_qids}
    print(f"Already processed: {len(generated_qids)}")
    print(f"Remaining: {len(filtered_dataset)}")

    # Tolerance percentages for soft matching
    tolerance_percentages = [10.0, 20.0, 50.0, 90.0]

    # Apply limit if specified
    if args.limit is not None and args.limit > 0:
        filtered_dataset_items = list(filtered_dataset.items())[:args.limit]
        print(f"Limiting to first {args.limit} samples")
    else:
        filtered_dataset_items = list(filtered_dataset.items())

    device_ids = getattr(args, 'device_ids', [0])
    num_workers = getattr(args, 'num_workers', None) or 0

    # Multi-GPU: split work across GPUs and spawn workers
    if len(device_ids) > 1:
        print(f"\n=== Multi-GPU Generation: {len(device_ids)} devices ===")
        worker_ids = device_ids
        worker_count = len(device_ids)
        kind = "GPU"
    # Multi-CPU: split work across CPU workers (e.g. for API-based models)
    elif num_workers > 1:
        print(f"\n=== Multi-CPU Generation: {num_workers} workers ===")
        worker_ids = list(range(num_workers))
        worker_count = num_workers
        kind = "Worker"
    else:
        worker_count = 0

    methods = {"search_r1": SearchR1_Model, "single_step": SingleRetrieval}
    model = methods[args.method](args.device, args)
       
    print("\n=== Starting Evaluation ===")
    new_queries_processed = 0
    n_single = len(filtered_dataset_items)
    trec_lines_all = []  # for deep_research: (qid, pid, rank, score, run_id), write sorted by (qid, rank)
    with open(args.output_file, 'a') as res_f:
        for i, (qid, sample) in enumerate(filtered_dataset_items):
            current = i + 1
            query = sample.get('total_recall_query', sample.get('query', sample.get('question', '')))
            if 'total_recall_answer' in sample:
                gt_answer = str(sample['total_recall_answer'])
            elif 'answer' in sample:
                answer = sample['answer']
                gt_answer = str(answer.get('value', '')) if isinstance(answer, dict) else str(answer)
            else:
                gt_answer = ''

            reasoning_path, prediction = model.inference(query, qid=qid)
            print('reasoning_path: ', reasoning_path) # returns empty but with valid found documents
            print('prediction: ', prediction) # returns empty
            
            soft_matches = {}
            for pct in tolerance_percentages:
                match_result = soft_exact_match(prediction, gt_answer, decimals=3, tolerance_pct=pct)
                soft_matches[pct] = match_result['soft_match']
            exact_result = soft_exact_match(prediction, gt_answer, decimals=3, tolerance_pct=None)
            exact_match = exact_result['exact_match']
            new_queries_processed += 1
            gt_answer_cleaned = clean_gold_for_numeric(gt_answer, decimals=2)
            prediction_cleaned = clean_prediction_for_numeric(prediction)
            path_for_output = _reasoning_path_doc_ids_only(reasoning_path, _get_passage_id)
            result_item = {
                "qid": qid,
                "query": query,
                "gt_answer": gt_answer,
                "gt_answer_cleaned": gt_answer_cleaned,
                "prediction": prediction,
                "prediction_cleaned": prediction_cleaned,
                "exact_match": float(1 if exact_match else 0),
                "soft_matches": soft_matches,
                "reasoning_path": path_for_output,
            }
            
            if 'file_id' in sample:
                result_item['file_id'] = sample['file_id']
            if 'original_query' in sample:
                result_item['original_query'] = sample['original_query']
            if 'aggregation_function' in sample:
                result_item['aggregation_function'] = sample['aggregation_function']
            res_f.write(json.dumps(result_item) + '\n')
            res_f.flush()

    if new_queries_processed == 0:
        print("\nNo new queries processed in this run.")
    else:
        print(f"\nNew queries processed in this run: {new_queries_processed}")

    # Compute metrics summary aggregated over all stored results
    aggregated_metrics = aggregate_generation_metrics_from_file(args.output_file, tolerance_percentages)
    print("\n=== Evaluation Summary (aggregated) ===")
    if aggregated_metrics:
        print(f"Total queries evaluated so far: {aggregated_metrics['n']}")

        exact_match_pct = aggregated_metrics['exact_match'] * 100
        print(f"\nExact Match:       {exact_match_pct:.2f}%")

        print("\nSoft Exact Match (with tolerance):")
        for pct in sorted(tolerance_percentages):
            soft_pct = aggregated_metrics['soft_exact_match'][pct] * 100
            print(f"  {pct:5.1f}% tolerance: {soft_pct:.2f}%")

        metrics_summary = {
            "n": aggregated_metrics['n'],
            "exact_match": aggregated_metrics['exact_match'],
            "soft_exact_match": aggregated_metrics['soft_exact_match']
        }

        with open(args.metrics_file, 'w') as f:
            json.dump(metrics_summary, f, indent=2)
        print(f"\nMetrics saved to: {args.metrics_file}")
    else:
        print("No evaluation results available yet.")

    print(f"\nResults saved to: {args.output_file}")
    return 0


def run_retrieval_evaluation(args):
    # Step 1.1
    qrels = load_qrels_decrypted(args.qrel_file)
    query_ids, dataset = load_dataset(args.dataset_file)
    qids = [q for q in query_ids if q in qrels]
    if args.limit:
        qids = qids[:args.limit]
    done = get_existing_results(args.output_file)
    todo = [q for q in qids if q not in done]
    print(f"Step 1.1 retrieval: {len(qids)} questions with qrels, {len(done)} done, {len(todo)} to go")
    retriever = ElephantRetriever(args) if args.retriever == "elephant" else RerankRetriever(args)
    ks = args.retrieval_eval_ks
    t0 = time.time()
    with open(args.output_file, "a", encoding="utf-8") as f:
        for i, qid in enumerate(todo):
            sample = dataset[qid]
            question = sample.get('total_recall_query', sample.get('query', sample.get('question', '')))
            ids = [_get_passage_id(d) for d in retriever.search(question, num=max(ks), qid=qid)]
            metrics = {**evaluate_entity_retrieval(ids, qrels[qid], ks), **evaluate_retrieval_ranking(ids, qrels[qid], ks)}
            f.write(json.dumps({"qid": qid, "query": question, "metrics": metrics, "ranked_ids": ids}) + "\n")
            f.flush()
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f"{i + 1}/{len(todo)} questions, {(time.time() - t0) / (i + 1):.1f}s per question", flush=True)

    wanted, rows = set(qids), []
    with open(args.output_file, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["qid"] in wanted:
                rows.append(r["metrics"])
    if not rows:
        print("No results yet.")
        return 0
    summary = {"n": len(rows), **{k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}}
    with open(args.metrics_file, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== Step 1.1 summary ===")
    for k in ks:
        print(f"  @{k:<5d} entity recall {summary[f'entity_recall@{k}'] * 100:6.2f}   recall {summary[f'recall@{k}'] * 100:6.2f}   nDCG {summary[f'ndcg@{k}'] * 100:6.2f}")
    print(f"Metrics saved to: {args.metrics_file}")
    return 0


def _reasoning_path_doc_ids_only(reasoning_path, get_passage_id_fn):
    """
    Return a copy of reasoning_path where each step's 'docs' list is replaced by
    a list of passage ids only (no document content). Used for single_retrieval
    and deep_research per-query output to avoid storing full doc content.
    """
    out = []
    for step in reasoning_path:
        step_copy = dict(step)
        if 'docs' in step_copy and step_copy['docs']:
            step_copy['doc_ids'] = [get_passage_id_fn(d) for d in step_copy['docs']]
            del step_copy['docs']
        if 'ranked_list' in step_copy:
            del step_copy['ranked_list']
        out.append(step_copy)
    return out

def _get_passage_id(doc):
    """
    Get passage/document id from a retrieved doc dict.
    Retrievers may use different keys: DenseRetriever returns corpus rows with 'id';
    BM25 with stored index may return only 'title', 'text', 'contents'.
    """
    for key in ('id', 'doc_id', 'passage_id', 'docid'):
        val = doc.get(key)
        if val is not None:
            return str(val)
    if 'title' in doc:
        return str(doc['title']).strip()
    raise KeyError("Retrieved doc has no id field. Keys: %s" % list(doc.keys()))


EXPERIMENTS = {
    "baseline":        dict(retriever="rerank_l6"),
    "tourrank":        dict(retriever="elephant", elephant_retriever_type=ElephantTypes.RERANK_TOURNAMENT,
                            rerank_candidates=20, decision_workers=2),
    "pointwise":       dict(retriever="elephant", elephant_retriever_type=ElephantTypes.RERANK_POINTWISE),
    "pointwise-noctx": dict(retriever="elephant", elephant_retriever_type=ElephantTypes.RERANK_POINTWISE,
                            rerank_use_question=False, rerank_use_context=False),
}
POINTWISE_DEPTH = {"retrieval": 200, "single": 100, "dra": 20}  
ALLOWED = {"retrieval": ["baseline", "tourrank", "pointwise"], "single": ["baseline", "pointwise"],
           "dra": ["baseline", "tourrank", "pointwise", "pointwise-noctx"]}


def load_prior(exp, no_prior, prior_file):
    """Prior chosen on validation by tune_prior.py. --no-prior: DM only (validation runs)."""
    if exp == "baseline":
        return {}
    if no_prior:
        return dict(rerank_fusion="none", rerank_lambda=0.0)
    method = "tourrank" if exp == "tourrank" else "pointwise"
    if os.path.exists(prior_file):
        with open(prior_file, encoding="utf-8") as f:
            choice = json.load(f)[method]
        print(f"MiniLM prior for {method} from {prior_file}: {choice}")
        return dict(rerank_fusion=choice["fusion"], rerank_lambda=choice["lambda"])
    print(f"WARNING: {prior_file} not found (run tune_prior.py first), using sigmoid with lambda 0.3")
    return dict(rerank_fusion="sigmoid", rerank_lambda=0.3)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["retrieval", "dra", "single"], required=True)
    parser.add_argument("--exp", choices=list(EXPERIMENTS), required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-prior", action="store_true", help="DM order without the MiniLM prior (for tuning)")
    parser.add_argument("--candidates", type=int, default=None, help="override N")
    parser.add_argument("--elephant-ctx", type=int, default=None, help="llama-server -c")
    parser.add_argument("--workers", type=int, default=None, help="parallel DM requests (llama-server -np)")
    parser.add_argument("--reranker-device", default=None, help="MiniLM device")
    cli = parser.parse_args(argv)
    if cli.exp not in ALLOWED[cli.mode]:
        parser.error(f"--exp {cli.exp} is not run in --mode {cli.mode} (allowed: {ALLOWED[cli.mode]})")

    ME = os.environ.get("TRQA_ME", "/vol/csedu-nobackup/course/I00041_informationretrieval/users/tphilipsen")
    SHARED = os.environ.get("TRQA_SHARED", "/vol/csedu-nobackup/course/I00041_informationretrieval/shared")
    DATA = os.environ.get("TRQA_DATA", f"{SHARED}/trqa/data/wiki2")
    SPLIT = cli.split
    OUT = f"{ME}/run_output"
    tag = cli.exp.replace("-", "_") + ("_noprior" if cli.no_prior else "")

    if cli.mode == "dra":
        # Search R1 DRA - Elephant reranking (baseline settings: run_searchr1.py)
        args = SimpleNamespace(
            method="search_r1",
            model_name_or_path=f"{SHARED}/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3",
            backend="vllm",
            quantization="4bit",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.80,
            max_model_len=8192,
            reranker_device="cuda:0",
            retrieval_topk=3,
            max_iter=20,
            device="cuda:0",
            elephant_ctx=8192,
        )
        name = f"{SPLIT}_searchr1_4bit_topp09_{tag}_partial"
    elif cli.mode == "single":
        # Single Step Retriever - Tweede groep in Table8
        args = SimpleNamespace(
            method="single_step",
            model_name_or_path=f"{SHARED}/Qwen2.5-7B-Instruct",
            backend="vllm",
            quantization="4bit",
            tensor_parallel_size=1, #2 for fp16
            gpu_memory_utilization=0.85, 
            max_model_len=12288,
            reranker_device="cuda:1",
            retrieval_topk=50,
            device="cuda:0",
            elephant_ctx=4096,
        )
        name = f"{SPLIT}_singlestep_qwen_4bit_topp09_{tag}_partial"
    else:
        # Step 1.1 retrieval
        args = SimpleNamespace(
            retrieval_topk=1000,
            retrieval_eval_ks=[3, 10, 50, 100, 1000],
            reranker_device="cuda:0",
            elephant_ctx=4096,
        )
        name = f"{SPLIT}_retrieval_{tag}_partial"

    vars(args).update(
        qrel_file=f"{DATA}/{SPLIT}_qrels_wiki2.jsonl",
        dataset_file=f"{DATA}/{SPLIT}_queries_wiki2.jsonl",
        output_file=f"{OUT}/{name}_output.jsonl",
        metrics_file=f"{OUT}/{name}_metrics.json",
        rerank_log=f"{OUT}/{name}_rerank_log.jsonl",
        limit=cli.limit,
        index_path=os.environ.get("TRQA_INDEX"),
        # Elephant
        elephant_retriever_type=ElephantTypes.RERANK_MINILM,
        elephant_path=f"{ME}/elephant-1-Q8_0/elephant-1.Q8_0.gguf",
        llama_server_path=f"{ME}/llama.cpp/build/bin/llama-server",
        elephant_log=f"{ME}/elephant-server-{os.environ.get('SLURM_JOB_ID', 'local')}.log",
        slurm_job_id=os.environ.get("SLURM_JOB_ID", "0"),
        elephant_url=os.environ.get("ELEPHANT_URL"),
        decision_workers=4,
        decision_cache=f"{OUT}/dm_cache_elephant.jsonl",
    )
    vars(args).update(EXPERIMENTS[cli.exp])
    if cli.exp in ("pointwise", "pointwise-noctx"):
        args.rerank_candidates = POINTWISE_DEPTH[cli.mode]
    vars(args).update(load_prior(cli.exp, cli.no_prior, f"{OUT}/prior_choice.json"))
    for flag, field in [("candidates", "rerank_candidates"), ("elephant_ctx", "elephant_ctx"),
                        ("workers", "decision_workers"), ("reranker_device", "reranker_device")]:
        if getattr(cli, flag) is not None:
            setattr(args, field, getattr(cli, flag))
    print(f"mode={cli.mode} exp={cli.exp} split={SPLIT}:",
          {k: v for k, v in vars(args).items() if k.startswith(("rerank_", "retriever", "elephant_ctx", "decision_", "retrieval_topk", "reranker"))})

    os.makedirs(OUT, exist_ok=True)
    if cli.mode == "retrieval":
        return run_retrieval_evaluation(args)
    return run_generation_evaluation(args)


if __name__ == "__main__":
    main()
