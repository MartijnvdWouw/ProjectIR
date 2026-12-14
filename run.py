import json
import os
from pathlib import Path
from types import SimpleNamespace
from inspiration import ElephantTypes, SearchR1_Model, SingleRetrieval, clean_gold_for_numeric, clean_prediction_for_numeric, load_qrels, soft_exact_match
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
    # BM25 with contain_doc=True builds only title/text/contents; title may be passage id in some indices
    if 'title' in doc:
        return str(doc['title']).strip()
    raise KeyError("Retrieved doc has no id field. Keys: %s" % list(doc.keys()))


if __name__ == "__main__":
    ME = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/tphilipsen"
    SHARED = "/vol/csedu-nobackup/course/I00041_informationretrieval/shared"
    DATA = f"{SHARED}/trqa/data/wiki2"
    SPLIT = "test" # validation
    
    
    # Search R1 DRA - Eerste groep in Table8
    # args = SimpleNamespace(
    #     method="search_r1",
    #     model_name_or_path=f"{SHARED}/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3",
    #     backend="vllm",
    #     quantization="4bit", #None
    #     tensor_parallel_size=1, #2 for fp16 - 1 for 4bit
    #     max_model_len=8192, # 12288 #8192 4096
    #     reranker_device="cuda:1",
    #     retrieval_topk=3,
    #     max_iter=20,
    #     device="cuda:0",
    #     qrel_file=f"{DATA}/{SPLIT}_qrels_wiki2.jsonl",
    #     dataset_file=f"{DATA}/{SPLIT}_queries_wiki2.jsonl",
    #     output_file=f"{ME}/run_output/{SPLIT}_searchr1_4bit_rerankl6_output.jsonl",
    #     metrics_file=f"{ME}/run_output/{SPLIT}_searchr1_4bit_rerankl6_metrics.json",
    #     limit=None,
    # )

    # Single Step Retriever - Tweede groep in Table8
    # args = SimpleNamespace(
    #     method="single_step",
    #     model_name_or_path=f"{SHARED}/Qwen2.5-7B-Instruct",
    #     backend="vllm",
    #     quantization="4bit",
    #     tensor_parallel_size=1, #2 for fp16
    #     max_model_len=12288,
    #     reranker_device="cuda:1",
    #     retrieval_topk=50,
    #     device="cuda:0",
    #     qrel_file=f"{DATA}/{SPLIT}_qrels_wiki2.jsonl",
    #     dataset_file=f"{DATA}/{SPLIT}_queries_wiki2.jsonl",
    #     output_file=f"{ME}/run_output/{SPLIT}_singlestep_qwen_4bit_rerankl6_output.jsonl",
    #     metrics_file=f"{ME}/run_output/{SPLIT}_singlestep_qwen_4bit_rerankl6_metrics.json",
    #     limit=5,
    # )

    TPHILIPSEN = "/vol/csedu-nobackup/course/I00041_informationretrieval/users/tphilipsen"
    SERVER_BIN = f"{TPHILIPSEN}/llama.cpp/build/bin/llama-server"
    MODEL = f"{TPHILIPSEN}/elephant-1-Q8_0/elephant-1.Q8_0.gguf"
    LOG = f"{TPHILIPSEN}/../mwouw/elephant-server-{os.environ.get('SLURM_JOB_ID', 'local')}.log"

    args = SimpleNamespace(
        method="search_r1",
        model_name_or_path=f"{SHARED}/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3",
        backend="vllm",
        quantization="4bit", #None
        tensor_parallel_size=1, #2 for fp16 - 1 for 4bit
        max_model_len=8192, # 12288 #8192 4096
        reranker_device="cuda:0",
        gpu_memory_utilization=0.80,
        retrieval_topk=3,
        max_iter=20,
        device="cuda:0",
        qrel_file=f"{DATA}/{SPLIT}_qrels_wiki2.jsonl",
        dataset_file=f"{DATA}/{SPLIT}_queries_wiki2.jsonl",
        output_file=f"{SHARED}/../users/mwouw/output.jsonl",
        metrics_file=f"{SHARED}/../users/mwouw/metrics.jsonl",
        limit = None,
        slurm_job_id=os.environ.get("SLURM_JOB_ID", "0"),
        elephant_path=MODEL,
        llama_server_path=SERVER_BIN,
        elephant_log=LOG,
        elephant_retriever_type=ElephantTypes.JUDGE_RELEVANCY
    )
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    run_generation_evaluation(args)

# args = SimpleNamespace(
#     model_name_or_path="/vol/csedu-nobackup/course/I00041_informationretrieval/shared/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3",
#     retrieval_topk=3,
#     device="cuda:0",#TODO check
#     qrel_file="?",#TODO qrels,
#     dataset_file="?",#TODO queries
#     output_file="?",#TODO output
#     metrics_file="?",#TODO metrics
#     limit = 1
# )
# run_generation_evaluation(args)