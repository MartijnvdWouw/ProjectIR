import json
import os
from types import SimpleNamespace

from inspiration import ElephantTypes
from run import aggregate_generation_metrics_from_file


def metrics(args):
    tolerance_percentages = [10.0, 20.0, 50.0, 90.0]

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

    metrics(args)