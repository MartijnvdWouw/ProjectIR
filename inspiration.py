from pathlib import Path
import time
from pyserini.search.lucene import LuceneSearcher
import requests
from sentence_transformers.cross_encoder import CrossEncoder
import json
import re
import transformers
import torch
import numpy as np
import math
from typing import List, Dict, Any, Set
import subprocess
import atexit
import os

class BaseRetriever:
    def __init__(self, config):
        self.topk = config.retrieval_topk

        self.index_path = Path("/vol/csedu-nobackup/course/I00041_informationretrieval/users/ableckmann/indexes/lucene-index-wiki2-large") #Path("/vol/csedu-nobackup/course/I00041_informationretrieval/users/ableckmann/indexes/lucene-index-wiki2-large") 
        self.retrieval_model_path = "cross-encoder/ms-marco-MiniLM-L6-v2"

    def _search(self, query: str, num: int = None, return_score: bool = False, qid: str = None, context = None):
        raise NotImplementedError

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        raise NotImplementedError

    def search(self, query: str, num: int = None, return_score: bool = False, qid: str = None, context = None):
        return self._search(query, num, return_score, qid, context)

    def batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        return self._batch_search(query_list, num, return_score)


class RerankRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        # First-stage
        self.searcher = LuceneSearcher(str(self.index_path))
        self.searcher.set_bm25(k1=0.9, b=0.4)

        self.max_process_num = 8
        
        # Second-stage
        self.cross_encoder = CrossEncoder(self.retrieval_model_path, device=getattr(config, 'reranker_device', 'cuda:1') )   

    def set_topk(self, new_k):
        self.topk = new_k
    
    def _rerank_documents(self, query, contents):
        query_doc_pairs = [(query, doc['contents']) for doc in contents]
        scores = self.cross_encoder.predict(query_doc_pairs)        
        reranked_docs = sorted(zip(scores, contents), key=lambda x: x[0], reverse=True)[:self.topk]
        scores, sorted_contents = zip(*reranked_docs)
        return list(sorted_contents), list(scores)

    def _search(self, query: str, num: int = None, return_score: bool = False, qid: str = None, context = None):
        first_stage_num = 1000
        if num is None:
            num = self.topk
            
        # First-stage
        hits = self.searcher.search(query, first_stage_num)
        if len(hits) == 0:
            return ([], []) if return_score else []
        
        if len(hits) >= first_stage_num:
            hits = hits[:first_stage_num]
        
        all_contents = [json.loads(self.searcher.doc(hit.docid).raw()) for hit in hits]
        
        # Second-stage
        if len(all_contents) > 0:
            results, scores = self._rerank_documents(query, all_contents)
        
        return (results, scores) if return_score else results

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        pass

class ElephantServer():
    def __init__(self, config):
        self.default_port = 20000
        self.port = self.default_port + int(config.slurm_job_id) % self.default_port
        self.model = config.elephant_path
        self.server_bin = config.llama_server_path
        self.log = config.elephant_log
        self.url = f"http://127.0.0.1:{self.port}"
        atexit.register(self.terminate)

    def start(self):
        env = os.environ.copy()
        gpus = env.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
        env["CUDA_VISIBLE_DEVICES"] = gpus[-1]

        with open(self.log, "w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [self.server_bin, "-m", self.model, "-ngl", "99", "-c", "16384", "-fa", "on", "--jinja",
                "--host", "127.0.0.1", "--port", str(self.port), "-b", "4096", "-ub", "4096"],
                stdout=log, stderr=subprocess.STDOUT, env=env)

            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited, see {self.log}:\n" + log.read()[-3000:])
                try:
                    if requests.get(f"{self.url}/health", timeout=2).status_code == 200:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(5)

        with open(self.log, "r", encoding="utf-8") as f:
            if "decision model type" not in f.read():
                print("WARNING: no decision metadata in log (llama.cpp too old?)")

        self.process = process

    def terminate(self):
        if self.process is not None:
            self.process.terminate()
            self.process.wait()

    def decide(self, state, questions):
        response = requests.post(f"{self.url}/v1/systemone", json={"state": state, "questions": questions}, timeout=300)
        response.raise_for_status()
        return response.json()

class ElephantRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        # First-stage
        self.searcher = LuceneSearcher(str(self.index_path))
        self.searcher.set_bm25(k1=0.9, b=0.4)

        self.max_process_num = 8
        
        # Second-stage
        self.cross_encoder = CrossEncoder(self.retrieval_model_path, device=getattr(config, 'reranker_device', 'cuda:1') )

        # Elephant
        self.server = ElephantServer(config)
        self.type = config.elephant_retriever_type
        self.server.start()

    def _search_bm25(self, query):
        first_stage_num = 1000
        hits = self.searcher.search(query, first_stage_num)
        return hits[:first_stage_num]

    def _rerank_documents(self, query, bm25_hits):
        all_contents = [json.loads(self.searcher.doc(hit.docid).raw()) for hit in bm25_hits]
        if len(all_contents) == 0:
            return ([], [])

        query_doc_pairs = [(query, doc['contents']) for doc in all_contents]
        scores = self.cross_encoder.predict(query_doc_pairs)        
        reranked_docs = sorted(zip(scores, all_contents), key=lambda x: x[0], reverse=True)
        scores, sorted_contents = zip(*reranked_docs)
        return (list(sorted_contents), list(scores))

    def _search_type_judge_relevancy(self, query: str, num: int = None, return_score: bool = False, qid: str = None, context=None):
        hits = self._search_bm25(query)
        mini_lm_result = self._rerank_documents(query, hits)
        if (context is not None):
            context = context[-2:]
        
        result = []
        if (context is None or len(context) == 0):
            result = list(zip(*mini_lm_result))

        if (context is not None and len(context) > 0):
            for (contents, score) in zip(*mini_lm_result):
                state = {"context": context, "query": query, "document": contents, "retriever_relevancy_score": float(score)}
                question = ElephantPrompts.JUDGE_RELEVANCY_PROMPT
                response = self.server.decide(state, question)

                question_result = response["answers"]["is_relevant"]
                is_relevant = question_result["noul"] >= 0.60

                if is_relevant:
                    result.append((contents, score))

                if len(result) >= self.topk:
                    break

        return result[:self.topk] if return_score else [pair[0] for pair in result[:self.topk]]

    def _search(self, query: str, num: int = None, return_score: bool = False, qid: str = None, context=None):
        match(self.type):
            case ElephantTypes.JUDGE_RELEVANCY:
                return self._search_type_judge_relevancy(query, num, return_score, qid, context)
            case _:
                raise RuntimeError(f"Unknown ElephantRetriever type: {self.type}")
    

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        pass

class ElephantTypes():
    JUDGE_RELEVANCY = "JUDGE_RELEVANCY"

class ElephantPrompts():
    JUDGE_RELEVANCY_PROMPT = {
        "is_relevant": {
            "type": "noul",
            "instructions": "Is this document relevant for answering the query given the past context? Relevant meaning that the document contains useful information to answer the given query, not necessarily all the information.",
            "criteria": {
                "true": "When the document is relevant (i.e. contains relevant information) and has not been seen before in the context",
                "false": "When the document does not contain relevant information or has been seen before in the context."
            }
        }
    }


PROMPT_SEARCHR1 = """Answer the given question.
You must conduct reasoning inside <think> and </think> first every time you get new information.
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>.
You can search as many times as your want.
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
# If you cannot find the exact value, give your best numeric estimate. The answer must be a number."""

# SYSTEM_PROMPT_NO_RETRIEVAL = 'Answer the given question. You must conduct reasoning inside <think> and </think>. Then you must provide the answer inside <answer> and </answer>. Provide only SHORT form answers, NOT complete sentence, without any additional text or explanation.'
# SYSTEM_PROMPT_SINGLE_RETRIEVAL = """You are tasked to answer the given question. To do this, first you MUST conduct reasoning inside <think> and </think>. 
# Then you MUST provide the answer inside <answer> and </answer>. 
# The retrieved information is inserted into <information> </information>. 
# Provide only SHORT form answers, NOT complete sentence, without any additional text or explanation.
# If you cannot find the exact value, give your best numeric estimate. The answer must be a number."""
SYSTEM_PROMPT_SINGLE_RETRIEVAL = 'You are tasked to answer the given question. To do this, first you MUST conduct reasoning inside <think> and </think>. Then you MUST provide the answer inside <answer> and </answer>. The retrieved information is inserted into <information> </information>. Provide only SHORT form answers, NOT complete sentence, without any additional text or explanation.'

NUMERIC_HINT = (
    "\nThe final answer must be a single number. If you cannot find the exact value, "
    "give your best numeric estimate inside <answer> and </answer>."
)   


def extract_entity_id(passage_id: str) -> str:
    """
    Extract entity ID from a passage ID.
    
    Passage IDs are formatted as 'entity_id-passage_number' (e.g., '15641-0001').
    This function extracts the entity_id part (e.g., '15641').
    
    Args:
        passage_id: Passage ID in format 'entity_id-passage_number'
        
    Returns:
        str: The entity ID
    """
    # Split on '-' and take all but the last part (in case entity_id contains '-')
    parts = passage_id.rsplit('-', 1)
    return parts[0] if len(parts) > 1 else passage_id


def entity_recall_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int = None) -> float:
    """
    Calculate Entity Recall@k - the proportion of unique entities covered by retrieved passages.
    
    Unlike standard recall which counts passages, entity recall counts unique entities.
    Multiple passages from the same entity only count as covering that entity once.
    
    Example:
        - Query has gold passages from 2 entities (15641, 42558)
        - Retrieving 5 passages all from entity 15641 gives recall = 1/2 = 0.5
        - Retrieving 1 passage from each entity gives recall = 2/2 = 1.0
    
    Args:
        retrieved_ids: List of retrieved passage IDs (in ranked order)
        gold_ids: List of gold/relevant passage IDs
        k: Number of top passages to consider (if None, use all retrieved)
        
    Returns:
        float: Entity recall score (0.0 to 1.0)
    """
    if not gold_ids:
        return 0.0
    
    if k is not None:
        retrieved_ids = retrieved_ids[:k]
    
    # Extract unique entities from gold passages
    gold_entities = set(extract_entity_id(pid) for pid in gold_ids)
    
    # Extract unique entities from retrieved passages
    retrieved_entities = set(extract_entity_id(pid) for pid in retrieved_ids)
    
    # Count how many gold entities are covered
    covered_entities = gold_entities & retrieved_entities
    
    return len(covered_entities) / len(gold_entities)


def entity_hit_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int = None) -> float:
    """
    Calculate Entity Hit@k - binary indicator of whether at least one gold entity is covered.
    
    Args:
        retrieved_ids: List of retrieved passage IDs (in ranked order)
        gold_ids: List of gold/relevant passage IDs
        k: Number of top passages to consider (if None, use all retrieved)
        
    Returns:
        float: Entity hit rate (0.0 or 1.0)
    """
    if not gold_ids or not retrieved_ids:
        return 0.0
    
    if k is not None:
        retrieved_ids = retrieved_ids[:k]
    
    gold_entities = set(extract_entity_id(pid) for pid in gold_ids)
    retrieved_entities = set(extract_entity_id(pid) for pid in retrieved_ids)
    
    return 1.0 if len(gold_entities & retrieved_entities) > 0 else 0.0


def recall_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int = None) -> float:
    """
    Calculate Recall@k - the proportion of relevant documents retrieved.

    Args:
        retrieved_ids: List of retrieved document IDs (in ranked order)
        gold_ids: List of gold/relevant document IDs
        k: Number of top documents to consider (if None, use all retrieved docs)

    Returns:
        float: Recall@k score (0.0 to 1.0)
    """
    if not gold_ids:
        return 0.0

    if k is not None:
        retrieved_ids = retrieved_ids[:k]

    retrieved_set = set(retrieved_ids)
    gold_set = set(gold_ids)

    intersection = len(retrieved_set & gold_set)
    recall = intersection / len(gold_set)

    return recall


def precision_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int = None) -> float:
    """
    Calculate Precision@k - the proportion of retrieved documents that are relevant.

    Args:
        retrieved_ids: List of retrieved document IDs (in ranked order)
        gold_ids: List of gold/relevant document IDs
        k: Number of top documents to consider (if None, use all retrieved docs)

    Returns:
        float: Precision@k score (0.0 to 1.0)
    """
    if k is not None:
        retrieved_ids = retrieved_ids[:k]

    if not retrieved_ids:
        return 0.0

    retrieved_set = set(retrieved_ids)
    gold_set = set(gold_ids)

    intersection = len(retrieved_set & gold_set)
    precision = intersection / len(retrieved_ids)

    return precision


def mean_reciprocal_rank(retrieved_ids: List[str], gold_ids: List[str]) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR) - the reciprocal of the rank of the first relevant document.

    Args:
        retrieved_ids: List of retrieved document IDs (in ranked order)
        gold_ids: List of gold/relevant document IDs

    Returns:
        float: MRR score (0.0 to 1.0)
    """
    if not gold_ids or not retrieved_ids:
        return 0.0

    gold_set = set(gold_ids)

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold_set:
            return 1.0 / rank

    return 0.0


def average_precision(retrieved_ids: List[str], gold_ids: List[str]) -> float:
    """
    Calculate Average Precision (AP) - the average of precision values at each relevant document position.

    Args:
        retrieved_ids: List of retrieved document IDs (in ranked order)
        gold_ids: List of gold/relevant document IDs

    Returns:
        float: AP score (0.0 to 1.0)
    """
    if not gold_ids or not retrieved_ids:
        return 0.0

    gold_set = set(gold_ids)
    num_relevant = 0
    sum_precisions = 0.0

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in gold_set:
            num_relevant += 1
            precision_at_rank = num_relevant / rank
            sum_precisions += precision_at_rank

    if num_relevant == 0:
        return 0.0

    return sum_precisions / len(gold_set)


def ndcg_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int = None) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain (NDCG@k).

    Args:
        retrieved_ids: List of retrieved document IDs (in ranked order)
        gold_ids: List of gold/relevant document IDs
        k: Number of top documents to consider (if None, use all retrieved docs)

    Returns:
        float: NDCG@k score (0.0 to 1.0)
    """
    if not gold_ids or not retrieved_ids:
        return 0.0

    if k is not None:
        retrieved_ids = retrieved_ids[:k]

    gold_set = set(gold_ids)

    # Calculate DCG
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        relevance = 1.0 if doc_id in gold_set else 0.0
        dcg += relevance / np.log2(rank + 1)

    # Calculate IDCG (ideal DCG)
    idcg = 0.0
    num_relevant = min(len(gold_ids), len(retrieved_ids))
    for rank in range(1, num_relevant + 1):
        idcg += 1.0 / np.log2(rank + 1)

    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def hit_rate_at_k(retrieved_ids: List[str], gold_ids: List[str], k: int = None) -> float:
    """
    Calculate Hit Rate@k - binary indicator of whether at least one relevant document is retrieved.

    Args:
        retrieved_ids: List of retrieved document IDs (in ranked order)
        gold_ids: List of gold/relevant document IDs
        k: Number of top documents to consider (if None, use all retrieved docs)

    Returns:
        float: Hit rate (0.0 or 1.0)
    """
    if not gold_ids or not retrieved_ids:
        return 0.0

    if k is not None:
        retrieved_ids = retrieved_ids[:k]

    retrieved_set = set(retrieved_ids)
    gold_set = set(gold_ids)

    return 1.0 if len(retrieved_set & gold_set) > 0 else 0.0


def evaluate_retrieval_ranking(retrieved_ids: List[str], gold_ids: List[str], k_values: List[int] = [1, 3, 5, 10]) -> Dict[str, Any]:
    """
    Compute multiple retrieval metrics for a single query.

    Args:
        retrieved_ids: List of retrieved document IDs (in ranked order)
        gold_ids: List of gold/relevant document IDs
        k_values: List of k values to compute metrics for

    Returns:
        dict: Dictionary containing various retrieval metrics
    """
    metrics = {
        'num_retrieved': len(retrieved_ids),
        'num_gold': len(gold_ids),
        'mrr': mean_reciprocal_rank(retrieved_ids, gold_ids),
        'map': average_precision(retrieved_ids, gold_ids),
    }

    # Compute metrics at different k values
    for k in k_values:
        metrics[f'recall@{k}'] = recall_at_k(retrieved_ids, gold_ids, k)
        metrics[f'precision@{k}'] = precision_at_k(retrieved_ids, gold_ids, k)
        metrics[f'ndcg@{k}'] = ndcg_at_k(retrieved_ids, gold_ids, k)
        metrics[f'hit@{k}'] = hit_rate_at_k(retrieved_ids, gold_ids, k)

    # Also compute overall metrics without k limit
    metrics['recall'] = recall_at_k(retrieved_ids, gold_ids)
    metrics['precision'] = precision_at_k(retrieved_ids, gold_ids)
    metrics['ndcg'] = ndcg_at_k(retrieved_ids, gold_ids)

    return metrics


def evaluate_entity_retrieval(retrieved_ids: List[str], gold_ids: List[str], k_values: List[int] = [1, 3, 5, 10, 20, 50, 100]) -> Dict[str, Any]:
    """
    Compute entity-based retrieval metrics for a single query.
    
    Entity recall measures how many unique entities (Wikipedia pages) are covered
    by retrieved passages, not how many individual passages are retrieved.
    
    Args:
        retrieved_ids: List of retrieved passage IDs (in ranked order)
        gold_ids: List of gold/relevant passage IDs
        k_values: List of k values to compute metrics for
        
    Returns:
        dict: Dictionary containing entity-based retrieval metrics
    """
    # Extract entities
    gold_entities = set(extract_entity_id(pid) for pid in gold_ids)
    retrieved_entities = set(extract_entity_id(pid) for pid in retrieved_ids)
    
    metrics = {
        'num_retrieved_passages': len(retrieved_ids),
        'num_gold_passages': len(gold_ids),
        'num_gold_entities': len(gold_entities),
        'num_retrieved_entities': len(retrieved_entities),
    }
    
    # Compute entity recall at different k values
    for k in k_values:
        metrics[f'entity_recall@{k}'] = entity_recall_at_k(retrieved_ids, gold_ids, k)
        metrics[f'entity_hit@{k}'] = entity_hit_at_k(retrieved_ids, gold_ids, k)
    
    # Overall entity recall (all retrieved)
    metrics['entity_recall'] = entity_recall_at_k(retrieved_ids, gold_ids)
    
    return metrics


def load_qrels(qrel_file_path: str) -> Dict[str, List[str]]:
    """
    Load qrels from a TREC-format file.
    
    Qrel format: query_id 0 passage_id relevance
    Example: 13_p569 0 15641-0001 1
    
    Args:
        qrel_file_path: Path to the qrel file
        
    Returns:
        dict: Mapping from query_id to list of relevant passage IDs
    """
    qrels = {}
    with open(qrel_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            qrel = json.loads(line)
            relevance = qrel['relevance']
            passage_id = qrel['doc_id']
            query_id = qrel['query_id']

            if relevance > 0:
                if query_id not in qrels:
                    qrels[query_id] = []
                qrels[query_id].append(passage_id)
    
    return qrels


def get_gold_entities_per_query(qrels: Dict[str, List[str]]) -> Dict[str, Set[str]]:
    """
    Extract unique gold entities for each query from qrels.
    
    Args:
        qrels: Mapping from query_id to list of relevant passage IDs
        
    Returns:
        dict: Mapping from query_id to set of gold entity IDs
    """
    return {
        query_id: set(extract_entity_id(pid) for pid in passage_ids)
        for query_id, passage_ids in qrels.items()
    }


def normalize_number(value, decimals=2):
    """Rounds numeric value to fixed decimals for comparison."""
    if value is None or math.isnan(value):
        return None
    return round(float(value), decimals)


def safe_float_convert(value):
    """Safely convert a value to float, return None if not possible."""
    if value is None or value == '':
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


# Regex to find first number in text (int or decimal, optional minus, optional comma thousands)
_NUMBER_RE = re.compile(r'[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\d*\.\d+)')


def extract_number_from_string(s):
    """
    Extract the first number from a string, stripping text/units.
    E.g. "8269 km" -> 8269.0, "8270.79237550612" -> 8270.79237550612, "The value is 1,234.5" -> 1234.5.
    Returns float or None if no number found.
    """
    if s is None or (isinstance(s, str) and s.strip() == ''):
        return None
    s = str(s).strip()
    m = _NUMBER_RE.search(s)
    if not m:
        return None
    num_str = m.group(0).replace(',', '')
    try:
        return float(num_str)
    except ValueError:
        return None


def clean_prediction_for_numeric(prediction):
    """
    Extract only the numeric part from prediction (remove text/units).
    E.g. "8269 km" -> "8269", "1,234.5 units" -> "1234.5".
    Returns string suitable for comparison; if no number found, returns original string.
    """
    num = extract_number_from_string(prediction)
    if num is None:
        return str(prediction).strip() if prediction is not None else ''
    # Prefer integer representation when equal
    if num == int(num):
        return str(int(num))
    return str(num)


def clean_gold_for_numeric(gold, decimals=2):
    """
    Normalize gold answer to a numeric string with fixed decimals.
    E.g. "8270.79237550612" -> "8270.79", "8269 km" -> "8269.00".
    Returns string; if no number found, returns original string stripped.
    """
    num = extract_number_from_string(gold)
    if num is None:
        return str(gold).strip() if gold is not None else ''
    return f'{num:.{decimals}f}'


def soft_exact_match(prediction, gold, decimals=3, tolerance_pct=None):
    """
    Compute soft exact match with optional tolerance.

    Prediction and gold are cleaned for numeric comparison when possible:
    - Prediction: text/units stripped, first number extracted (e.g. "8269 km" -> 8269).
    - Gold: first number extracted and rounded to 2 decimals for comparison (e.g. "8270.79237550612" -> 8270.79).

    Args:
        prediction: Predicted value (str, float, or None)
        gold: Gold answer value (str, float, or None)
        decimals: Number of decimals for rounding in comparison (default: 3)
        tolerance_pct: Tolerance percentage (e.g., 5.0 for 5% tolerance).
                      If None, uses exact match only.

    Returns:
        dict: Contains 'exact_match' (bool) and if tolerance_pct provided, 'soft_match' (bool)
    """
    # Try to extract numbers from text (e.g. "8269 km" -> 8269, "8270.792..." -> 8270.79...)
    pred_float = extract_number_from_string(prediction)
    gold_float = extract_number_from_string(gold)

    # Fallback: pure numeric string without extra text
    if pred_float is None:
        pred_float = safe_float_convert(prediction)
    if gold_float is None:
        gold_float = safe_float_convert(gold)

    # If either is None, no match
    if pred_float is None or gold_float is None:
        result = {'exact_match': False}
        if tolerance_pct is not None:
            result['soft_match'] = False
        return result

    # Normalize numbers for comparison (gold rounded to 2 decimals for canonical form)
    npred = normalize_number(pred_float, decimals)
    ngold = normalize_number(gold_float, decimals)

    if npred is None or ngold is None:
        result = {'exact_match': False}
        if tolerance_pct is not None:
            result['soft_match'] = False
        return result

    # Exact match
    exact = (npred == ngold)
    result = {'exact_match': exact}

    # Soft match with tolerance
    if tolerance_pct is not None:
        abs_err = abs(npred - ngold)
        soft = abs_err <= (tolerance_pct / 100.0) * abs(ngold) if ngold != 0 else (abs_err == 0)
        result['soft_match'] = soft

    return result


class StopOnSequence(transformers.StoppingCriteria):
    def __init__(self, target_sequences, tokenizer):
        # Encode the string so we have the exact token-IDs pattern
        self.target_ids = [tokenizer.encode(target_sequence, add_special_tokens=False) for target_sequence in target_sequences]
        self.target_lengths = [len(target_id) for target_id in self.target_ids]
        self._tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        # Make sure the target IDs are on the same device
        targets = [torch.as_tensor(target_id, device=input_ids.device) for target_id in self.target_ids]

        if input_ids.shape[1] < min(self.target_lengths):
            return False

        # Compare the tail of input_ids with our target_ids
        for i, target in enumerate(targets):
            if torch.equal(input_ids[0, -self.target_lengths[i]:], target):
                return True

        return False

class LLMGenerator_hf_local:
    def __init__(self, generation_model, generation_tokenizer, device, args):
        self.generator = generation_model
        self.tokenizer = generation_tokenizer
        self.device = device
        self.args = args
        
        # ReSearch, SearchR1, StepSearch
        self.curr_eos = [151645, 151643] # for Qwen2.5 series models
        rar_sequences = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
        rar_answer_sequences = ["</answer>", " </answer>", "</answer>\n", " </answer>\n", "</answer>\n\n", " </answer>\n\n"]
        self.rar_stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(rar_sequences, self.tokenizer)])
        self.rar_answer_stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(rar_answer_sequences, self.tokenizer)])
    
    def generate(
        self,
        messages,
        stopping_criteria=None,
        max_new_tokens=1024,
        do_sample=True,
        temperature=0.7,
    ):
        if self.tokenizer.chat_template:
            input_prompt = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )
        else:
            input_prompt = "\n".join(m["content"] for m in messages)

        input_ids = self.tokenizer.encode(input_prompt, return_tensors='pt').to(self.device)
        attention_mask = torch.ones_like(input_ids)
        outputs = self.generator.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            stopping_criteria=stopping_criteria,
            pad_token_id=self.tokenizer.eos_token_id,
            do_sample=do_sample,
            temperature=temperature
        )
        output_ = outputs[0]
        generated_tokens = output_[input_ids.shape[1]:]
        output_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)

        return output_text, output_
    
    
class LLMGenerator_vllm:
    def __init__(self, device, args):
        from vllm import LLM, SamplingParams
        from transformers import GenerationConfig
        
        self.SamplingParams = SamplingParams
        self.device = device
        self.args = args
        
        tp = getattr(args, 'tensor_parallel_size', 1)
        four_bit = getattr(args, 'quantization', None) == '4bit'
        self.max_model_len = getattr(args, 'max_model_len', 8192 if four_bit else 4096)
        
        
        kw = dict(
            model=args.model_name_or_path,
            dtype="float16",
            tensor_parallel_size=tp,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=getattr(args, 'gpu_memory_utilization', 0.95 if tp == 1 else 0.85),
            max_num_seqs=16,
            enforce_eager=True,
            disable_custom_all_reduce=True,
        )
        if four_bit:
            kw.update(quantization="bitsandbytes", load_format="bitsandbytes")
            
        self.llm = LLM(**kw)
        self.tokenizer = self.llm.get_tokenizer()
        try:
            gc = GenerationConfig.from_pretrained(args.model_name_or_path)
        except OSError:
            gc = GenerationConfig()
        self.sampling_defaults = dict(top_p=getattr(args, 'top_p', 0.9))  
        print("Sampling as in paper:", self.sampling_defaults)
        
        # ReSearch, SearchR1, StepSearch
        self.curr_eos = [151645, 151643] # for Qwen2.5 series models
        self.rar_stopping_criteria = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
        self.rar_answer_stopping_criteria = ["</answer>", " </answer>", "</answer>\n", " </answer>\n", "</answer>\n\n", " </answer>\n\n"]

    def generate(
        self,
        messages,
        stopping_criteria=None,
        max_new_tokens=1024,
        do_sample=True,
        temperature=0.7,
    ):
        if self.tokenizer.chat_template:
            input_prompt = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )
        else:
            input_prompt = "\n".join(m["content"] for m in messages)
        
        prompt_len = len(self.tokenizer.encode(input_prompt, add_special_tokens=False))
        max_tokens = min(max_new_tokens, self.max_model_len - prompt_len)
        if max_tokens <= 0:
            raise ValueError(f"Prompt has {prompt_len} tokens, max_model_len is {self.max_model_len}")

        sampling_params = self.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature if do_sample else 0.0,
            stop=stopping_criteria,
            include_stop_str_in_output=True,
            **self.sampling_defaults,
        )
        completion = self.llm.generate([input_prompt], sampling_params, use_tqdm=False)[0].outputs[0]
        print(f"prompt={prompt_len} finish={completion.finish_reason} stop={completion.stop_reason!r} ntok={len(completion.token_ids)}")
        return completion.text, torch.tensor(list(completion.token_ids))
    

class BasicRAG:
    def __init__(self, device, args):
        self.args = args

        if getattr(args, 'backend', 'vllm') == 'vllm':
            self.generator = LLMGenerator_vllm(device, args)
        else:
            backbone_model = transformers.AutoModelForCausalLM.from_pretrained(
                args.model_name_or_path,
                torch_dtype=torch.float16,
                device_map="auto",
                max_memory={0: "8.5GiB", 1: "8.5GiB"},
            ).eval()
            backbone_tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_name_or_path)
            self.generator = LLMGenerator_hf_local(backbone_model, backbone_tokenizer, device, args)

        self.retriever = ElephantRetriever(args)

    # --- Information Extraction Functions
    def get_unique_docs(self, docs_lst:list):
        return list({doc['id']: doc for doc in docs_lst}.values())

    def _search_for_step(self, query, qid=None, context = None):
        """
        For deep_research: retrieve up to max(retrieval_eval_ks), return (docs_for_llm, ranked_list).
        docs_for_llm = first retrieval_topk (for prompt); ranked_list = [(doc, score), ...] for evaluation.
        For other methods: return (search_docs, None).
        """
        if getattr(self.args, 'generation_method', None) != 'deep_research':
            docs = self.retriever.search(query, qid=qid, context=context)
            return docs, None
        eval_k = max(self.args.retrieval_eval_ks) if getattr(self.args, 'retrieval_eval_ks', None) else 1000
        topk = getattr(self.args, 'retrieval_topk', 3)
        docs, scores = self.retriever.search(query, num=eval_k, return_score=True, qid=qid, context=context)
        if not docs:
            return [], []
        ranked_list = list(zip(docs, scores))
        docs_for_llm = docs[:topk]
        return docs_for_llm, ranked_list 
    
    def get_think(self, text):
        m = re.findall(r"<think>(.*?)</think>", text, re.DOTALL)
        if m:
            return m[0].strip()
        m = re.search(r"<think>(.*)$", text, re.DOTALL)
        return m.group(1).strip() if m else ""

    def get_answer(self, text):
        m = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
        if m:
            return m[-1].strip()
        m = re.search(r"<answer>(.*)$", text, re.DOTALL)
        if m:
            return m.group(1).strip()
        tail = text.rsplit("</think>", 1)[-1]           
        m = re.search(r"answer\W*(.*?)(?:</answer>|$)", tail, re.DOTALL | re.IGNORECASE)
        if m and m.group(1).strip():
            print("   [repaired malformed <answer> tag]")
            return m.group(1).strip()
        return ""

    def get_query(self, text):
        m = re.findall(r"<search>(.*?)</search>", text, re.DOTALL)
        if m:
            return m[0]
        m = re.findall(r"(?<!/)search>(.*?)</search>", text, re.DOTALL)  
        if m:
            print("   [repaired malformed <search> tag]")
            return m[0]
        return None

    # def get_answer(self, text):
    #     pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    #     matches = pattern.findall(text)
    #     return matches[0] if matches else None


class SearchR1_Model(BasicRAG):
    def __init__(self, device, args):
        super().__init__(device, args)
        self.curr_step_template = '\n\n{output_text}<information>{search_results}</information>\n\n'
        
    def inference(self, question, generation_temp=0.7, qid=None):
        input_prompt = PROMPT_SEARCHR1.format(question=question)
        messages = [{"role": "user", "content": input_prompt}]
        
        reasoning_path = []
        output_text = ""
        for step_idx in range(self.args.max_iter):
            try: 
                output_text, output_ = self.generator.generate(
                    messages,
                    self.generator.rar_stopping_criteria,
                    temperature=generation_temp
                )
            except ValueError as e:
                print(f"[{qid}] context full at step {step_idx}: {e}")
                break

            print(f"[{qid}] step {step_idx} RAW: {output_text!r}")
        
            tmp_query = self.get_query(output_text)
            if tmp_query is None:
                break
            search_docs, ranked_list = self._search_for_step(tmp_query.strip(), qid=qid, context=reasoning_path)
            search_results = passages2string(search_docs)
            
            step_entry = {'think': self.get_think(output_text), 'search_query': tmp_query, 'docs': search_docs}
            if ranked_list is not None:
                step_entry['ranked_list'] = ranked_list
            reasoning_path.append(step_entry)
            search_text = self.curr_step_template.format(output_text=output_text, search_results=search_results)
            input_prompt += search_text
            messages = [{"role": "user", "content": input_prompt}]

        one_step_think = self.get_think(output_text)
        prediction = self.get_answer(output_text)
        reasoning_path.append({'think': one_step_think, 'prediction': prediction})
            
        return reasoning_path, prediction
    
def passages2string(retrieval_result):
    format_reference = ''
    for idx, doc_item in enumerate(retrieval_result):       
        if 'title' in doc_item:
            text = doc_item['contents']
            title = doc_item['title']
        else:
            content = doc_item['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            
        format_reference += f"Doc {idx+1} (Title: {title}) {text}\n"
    return format_reference

# class SingleRetrieval(BasicRAG):
#     MAX_PROMPT_TOKENS = 3500   # lower this if you still hit OOM
#     MAX_DOC_CHARS = 700        # per-document truncation

#     def __init__(self, device, args):
#         super().__init__(device, args)

#     # ---- helpers -------------------------------------------------------
#     def _truncate_docs(self, docs, max_chars=None):
#         max_chars = max_chars or self.MAX_DOC_CHARS
#         out = []
#         for d in docs:
#             d = dict(d)
#             d['contents'] = d['contents'][:max_chars]
#             out.append(d)
#         return out

#     def _n_tokens(self, text):
#         return len(self.generator.tokenizer.encode(text))

#     def _info_block(self, docs, max_chars=None):
#         return f"<information>{passages2string(self._truncate_docs(docs, max_chars))}</information>\n\n"

#     # ---- main loop -----------------------------------------------------
#     def inference(self, question, generation_temp=0.7, qid=None, max_iter=4):
#         base = PROMPT_SEARCHR1.format(question=question) + NUMERIC_HINT

#         search_docs = self.retriever.search(question, qid=qid)   # initial retrieval
#         first_info = "\n\n" + self._info_block(search_docs)
#         steps = []                      # each item: model output + its real search results

#         reasoning_path = [{'think': '', 'search_query': '', 'docs': search_docs}]
#         prediction = ""
#         final_out = ""

#         for it in range(max_iter):
#             # build prompt; drop the oldest steps until it fits
#             while True:
#                 prompt = base + first_info + "".join(steps)
#                 n_tok = self._n_tokens(prompt)
#                 if n_tok <= self.MAX_PROMPT_TOKENS or not steps:
#                     break
#                 steps.pop(0)
#             print(f"[iter {it}] prompt tokens: {n_tok}")

#             out, _ = self.generator.generate(
#                 [{"role": "user", "content": prompt}],
#                 stopping_criteria=self.generator.rar_stopping_criteria,  # stops at </search>
#                 max_new_tokens=512,
#                 temperature=generation_temp,
#             )
#             torch.cuda.empty_cache()
#             final_out = out

#             q = self.get_query(out)
#             reasoning_path.append({'think': self.get_think(out), 'search_query': q})

#             if q is None:                       # model gave its final answer
#                 prediction = self.get_answer(out)
#                 break

#             docs = self.retriever.search(q.strip(), qid=qid)       # REAL retrieval
#             reasoning_path[-1]['docs'] = docs
#             steps.append(f"{out}\n{self._info_block(docs)}")
#         else:
#             # ran out of iterations: force a final answer
#             prompt = base + first_info + "".join(steps[-1:]) + \
#                 "\nYou must give your final answer now.\n<think>"
#             out, _ = self.generator.generate(
#                 [{"role": "user", "content": prompt}],
#                 stopping_criteria=self.generator.rar_answer_stopping_criteria,
#                 max_new_tokens=256,
#                 temperature=generation_temp,
#             )
#             torch.cuda.empty_cache()
#             prediction = self.get_answer("<think>" + out)
#             reasoning_path.append({'think': self.get_think("<think>" + out), 'search_query': None})

#         reasoning_path.append({'think': '', 'prediction': prediction})
#         return reasoning_path, prediction

class SingleRetrieval(BasicRAG):
    def __init__(self, device, args):
        super().__init__(device, args)
        self.user_prompt_template = "<information>{documents}</information>\n\nQuestion: {user_query}"
    
    def inference(self, question, generation_temp=0.7, qid=None):
        search_docs = self.retriever.search(question, qid=qid)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_SINGLE_RETRIEVAL},
            {"role": "user", "content": self.user_prompt_template.format(
                documents=passages2string(search_docs),
                user_query=question
            )}
        ]
        try: 
            output_text, _ = self.generator.generate(messages, temperature=generation_temp)
        except ValueError as e:
            print(f"[{qid}] prompt too long: {e}")
            output_text = ""
            
        print(f"[{qid}] RAW: {output_text!r}")
        
        reasoning = self.get_think(output_text)
        prediction = self.get_answer(output_text)
        reasoning_path = [
            {'think': '', 'search_query': '', 'docs': search_docs},
            {'think': reasoning, 'prediction': prediction}
        ]
        
        return reasoning_path, prediction

    
# from types import SimpleNamespace

# if __name__ == "__main__":
#     args = SimpleNamespace(
#         model_name_or_path="/vol/csedu-nobackup/course/I00041_informationretrieval/shared/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-grpo-v0.3",
#         retrieval_topk=3,
#     )
#     rag = SingleRetrieval("cuda:0", args)
#     question = "How many German comedy films about emotions have a stated duration?"
#     path, prediction = rag.inference(question)
#     print("Retrieved:", [d["id"] for d in path[0]["docs"]])
#     print("Think:", path[1]["think"])
#     print("Prediction:", prediction)