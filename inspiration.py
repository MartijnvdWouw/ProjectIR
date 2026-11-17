class BaseRetriever:
    def __init__(self, config):
        self.config = config
        self.retriever_name = config.retriever_name
        self.corpus_path = config.corpus_path
        self.topk = config.retrieval_topk
        self._docid_to_doc = None
        if config.retriever_name in ['bm25', 'rerank_l6', 'rerank_l12']:
            self.index_path = f"{config.index_dir}/bm25_index"
            self.pooling_method = None
            self.retrieval_model_path = "cross-encoder/ms-marco-MiniLM-L-6-v2" # "cross-encoder/ms-marco-MiniLM-L-6-v2", "cross-encoder/ms-marco-MiniLM-L12-v2"
        elif config.retriever_name in ['oracle', 'precomputed']:
            # No neural model or index - uses qrels or precomputed TREC run
            self.index_path = None
            self.pooling_method = None
            self.retrieval_model_path = None
        elif config.retriever_name == 'spladepp':
            self.index_path = f"{config.index_dir}/spladepp_index"
            self.pooling_method = None
            self.retrieval_model_path = MODEL2PATH[config.retriever_name]
        else:
            self.index_path = f"{config.index_dir}/{config.retriever_name}_Flat.index"
            self.retrieval_model_path = MODEL2PATH[config.retriever_name]
            self.pooling_method = MODEL2POOLING[config.retriever_name]

    def _search(self, query: str, num: int = None, return_score: bool = False, qid: str = None):
        raise NotImplementedError

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        raise NotImplementedError

    def search(self, query: str, num: int = None, return_score: bool = False, qid: str = None):
        return self._search(query, num, return_score, qid)

    def batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        return self._batch_search(query_list, num, return_score)


class RerankRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        # Frist-stage
        self.searcher = LuceneSearcher(self.index_path)
        self.searcher.set_bm25(config.bm25_k1, config.bm25_b)
        self.contain_doc = self._check_contain_doc()
        if not self.contain_doc:
            self.corpus = load_corpus(self.corpus_path)
        self.max_process_num = 8
    
        # Second-stage
        self.cross_encoder = CrossEncoder(self.retrieval_model_path, max_length=config.retrieval_query_max_length)
    
    def set_topk(self, new_k):
        self.topk = new_k
      
    def _check_contain_doc(self):
        return self.searcher.doc(0).raw() is not None
    
    def _rerank_documents(self, query, contents):
        query_doc_pairs = [(query, doc['contents']) for doc in contents]
        scores = self.cross_encoder.predict(query_doc_pairs)        
        reranked_docs = sorted(zip(scores, contents), key=lambda x: x[0], reverse=True)[:self.topk]
        scores, sorted_contents = zip(*reranked_docs)
        return list(sorted_contents), list(scores)

    def _search(self, query: str, num: int = None, return_score: bool = False, qid: str = None):
        first_stage_num = 1000
        if num is None:
            num = self.topk
            
        # First-stage
        hits = self.searcher.search(query, first_stage_num)
        if len(hits) < 1:
            return ([], []) if return_score else []
        
        if len(hits) < first_stage_num:
            warnings.warn('Not enough documents retrieved for first-stage!')
        else:
            hits = hits[:first_stage_num]
        
        if self.contain_doc:
            # all_contents = [json.loads(self.searcher.doc(hit.docid).raw())['contents'] for hit in hits]
            all_contents = [json.loads(self.searcher.doc(hit.docid).raw()) for hit in hits]
        else:
            docids = [hit.docid for hit in hits]
            all_contents = load_docs(self.corpus, docids)
        
        # Second-stage
        if len(all_contents) > 0:
            results, scores = self._rerank_documents(query, all_contents)
        
        return (results, scores) if return_score else results

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        pass


PROMPT_SEARCHR1 = """Answer the given question.
You must conduct reasoning inside <think> and </think> first every time you get new information.
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>.
You can search as many times as your want.
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
# SYSTEM_PROMPT_NO_RETRIEVAL = 'Answer the given question. You must conduct reasoning inside <think> and </think>. Then you must provide the answer inside <answer> and </answer>. Provide only SHORT form answers, NOT complete sentence, without any additional text or explanation.'
SYSTEM_PROMPT_SINGLE_RETRIEVAL = 'You are tasked to answer the given question. To do this, first you MUST conduct reasoning inside <think> and </think>. Then you MUST provide the answer inside <answer> and </answer>. The retrieved information is inserted into <information> </information>. Provide only SHORT form answers, NOT complete sentence, without any additional text or explanation.'



import numpy as np
from typing import List, Dict, Any, Set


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
            parts = line.strip().split()
            if len(parts) >= 4:
                query_id = parts[0]
                passage_id = parts[2]
                relevance = int(parts[3])
                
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



class BaseRetriever:
    """Base class for all retrieval models."""

    def __init__(self, device, args):
        self.args = args
        self.device = device

    def retrieve(self, query: str) -> Tuple[List[Dict], List[str]]:
        """
        Retrieve documents for a query.

        Args:
            query: The search query

        Returns:
            Tuple of (documents, document_ids) where:
                - documents: List of retrieved documents with metadata
                - document_ids: List of document IDs in ranked order
        """
        raise NotImplementedError


class SingleStepRetriever(BaseRetriever):
    """Single-step retrieval without any reasoning or iteration."""

    def __init__(self, device, args):
        super().__init__(device, args)

        # Initialize the appropriate retriever
        if args.retriever_name == 'bm25':
            self.retriever = BM25Retriever(args)
        elif args.retriever_name in ['rerank_l6', 'rerank_l12']:
            self.retriever = RerankRetriever(args)
        elif args.retriever_name in ['contriever', 'dpr', 'e5', 'bge']:
            self.retriever = DenseRetriever(args)
        else:
            raise ValueError(f"Unknown retriever: {args.retriever_name}")

    def retrieve(self, query: str) -> Tuple[List[Dict], List[str]]:
        """Perform single-step retrieval."""
        docs = self.retriever.search(query)
        doc_ids = [doc['id'] for doc in docs]
        return docs, doc_ids

class AgenticRetriever(BaseRetriever):
    """
    Agentic retrieval that uses an LLM to iteratively refine queries.
    This is a placeholder for more sophisticated agentic retrieval strategies.
    """

    def __init__(self, device, args):
        super().__init__(device, args)

        # Initialize retriever
        if args.retriever_name == 'bm25':
            self.retriever = BM25Retriever(args)
        elif args.retriever_name in ['rerank_l6', 'rerank_l12']:
            self.retriever = RerankRetriever(args)
        elif args.retriever_name in ['contriever', 'dpr', 'e5', 'bge']:
            self.retriever = DenseRetriever(args)
        else:
            raise ValueError(f"Unknown retriever: {args.retriever_name}")

        # Initialize LLM generator for query refinement
        if args.model_source == 'api':
            self.generator = LLMGenerator_api(args.model_name_or_path)
        elif args.model_source == 'hf_local':
            backbone_model = transformers.AutoModelForCausalLM.from_pretrained(
                args.model_name_or_path,
                dtype=torch.bfloat16
            ).to(device)
            backbone_tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_name_or_path)
            self.generator = LLMGenerator_hf_local(backbone_model, backbone_tokenizer, device, args)
        else:
            raise NotImplementedError(f"Unknown model source: {args.model_source}")

    def retrieve(self, query: str) -> Tuple[List[Dict], List[str]]:
        """
        Perform agentic retrieval with query refinement.

        TODO: Implement the actual agentic retrieval logic:
        1. Generate initial query/queries
        2. Retrieve documents
        3. Optionally refine query based on results
        4. Retrieve again if needed
        5. Rank and deduplicate results
        """
        # For now, just do single-step retrieval as placeholder
        docs = self.retriever.search(query)
        doc_ids = [doc['id'] for doc in docs]
        return docs, doc_ids


class RetrievalAgentWithReasoning(BaseRetriever):
    """
    Advanced retrieval agent that uses reasoning to decompose queries
    and perform multi-step retrieval.
    """

    def __init__(self, device, args):
        super().__init__(device, args)

        # Initialize retriever
        if args.retriever_name == 'bm25':
            self.retriever = BM25Retriever(args)
        elif args.retriever_name in ['rerank_l6', 'rerank_l12']:
            self.retriever = RerankRetriever(args)
        elif args.retriever_name in ['contriever', 'dpr', 'e5', 'bge']:
            self.retriever = DenseRetriever(args)
        else:
            raise ValueError(f"Unknown retriever: {args.retriever_name}")

        # Initialize LLM generator
        if args.model_source == 'api':
            self.generator = LLMGenerator_api(args.model_name_or_path)
        elif args.model_source == 'hf_local':
            backbone_model = transformers.AutoModelForCausalLM.from_pretrained(
                args.model_name_or_path,
                dtype=torch.bfloat16
            ).to(device)
            backbone_tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_name_or_path)
            self.generator = LLMGenerator_hf_local(backbone_model, backbone_tokenizer, device, args)
        else:
            raise NotImplementedError(f"Unknown model source: {args.model_source}")

    def retrieve(self, query: str) -> Tuple[List[Dict], List[str]]:
        """
        Perform reasoning-based multi-step retrieval.

        TODO: Implement the full reasoning pipeline:
        1. Decompose complex query into sub-queries
        2. Retrieve for each sub-query
        3. Analyze retrieved documents
        4. Generate follow-up queries if needed
        5. Aggregate and rank all retrieved documents
        """
        # Placeholder: single-step retrieval
        docs = self.retriever.search(query)
        doc_ids = [doc['id'] for doc in docs]
        return docs, doc_ids


# Factory function to create retriever instances
def create_retriever(retriever_type: str, device, args) -> BaseRetriever:
    """
    Create a retriever instance based on the specified type.

    Args:
        retriever_type: Type of retriever ('single_step', 'agentic', 'reasoning')
        device: CUDA device
        args: Arguments namespace

    Returns:
        BaseRetriever instance
    """
    if retriever_type == 'single_step':
        return SingleStepRetriever(device, args)
    elif retriever_type == 'agentic':
        return AgenticRetriever(device, args)
    elif retriever_type == 'reasoning':
        return RetrievalAgentWithReasoning(device, args)
    else:
        raise ValueError(f"Unknown retriever type: {retriever_type}")


class SearchR1_Model(BasicRAG):
    def __init__(self, device, args):
        super().__init__(device, args)
        self.curr_step_template = '\n\n{output_text}<information>{search_results}</information>\n\n'
        
    def inference(self, question, generation_temp=0.7, qid=None):
        input_prompt = PROMPT_SEARCHR1.format(question=question)
        messages = [{"role": "user", "content": input_prompt}]
        
        reasoning_path = []
        for step_idx in range(self.args.max_iter):
            output_text, output_ = self.generator.generate(
                messages,
                self.generator.rar_stopping_criteria,
                temperature=generation_temp
            )
            if output_[-1].item() in self.generator.curr_eos:
                break
        
            tmp_query = self.get_query(output_text)
            if tmp_query:
                search_docs, ranked_list = self._search_for_step(tmp_query, qid=qid)
                search_results = passages2string(search_docs)
            else:
                search_docs, ranked_list, search_results = [], None, ''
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


    def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    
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

class BasicRAG:
    def __init__(self, device, args):
        self.args = args
        
        # --- Generators
        if args.model_source == 'api':
            self.generator = LLMGenerator_api(args.model_name_or_path)
        elif args.model_source == 'hf_local':
            backbone_model = transformers.AutoModelForCausalLM.from_pretrained(args.model_name_or_path, dtype=torch.bfloat16).to(device) # attn_implementation="eager"
            backbone_tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_name_or_path)
            self.generator = LLMGenerator_hf_local(backbone_model, backbone_tokenizer, device, args)
        else:
            raise NotImplementedError
        
        # --- Retrievers 
        if args.generation_model != "no_retrieval":
            precomputed_path = getattr(args, 'precomputed_retrieval_path', None)
            if precomputed_path:
                self.retriever = PrecomputedRetriever(args, precomputed_path)
            elif args.retriever_name == 'bm25':
                self.retriever = BM25Retriever(args)
            elif args.retriever_name in ['rerank_l6', 'rerank_l12']:
                self.retriever = RerankRetriever(args)
            elif args.retriever_name in ['contriever', 'dpr', 'e5', 'bge']:
                self.retriever = DenseRetriever(args)
            elif args.retriever_name == 'oracle':
                qrels = getattr(args, 'qrels', None)
                if not qrels:
                    raise ValueError("Oracle retriever requires args.qrels (load qrels when using --retriever oracle)")
                self.retriever = OracleRetriever(args, qrels)

    # --- Information Extraction Functions
    def get_unique_docs(self, docs_lst:list):
        return list({doc['id']: doc for doc in docs_lst}.values())

    def _search_for_step(self, query, qid=None):
        """
        For deep_research: retrieve up to max(retrieval_eval_ks), return (docs_for_llm, ranked_list).
        docs_for_llm = first retrieval_topk (for prompt); ranked_list = [(doc, score), ...] for evaluation.
        For other methods: return (search_docs, None).
        """
        if getattr(self.args, 'generation_method', None) != 'deep_research':
            docs = self.retriever.search(query, qid=qid)
            return docs, None
        eval_k = max(self.args.retrieval_eval_ks) if getattr(self.args, 'retrieval_eval_ks', None) else 1000
        topk = getattr(self.args, 'retrieval_topk', 3)
        docs, scores = self.retriever.search(query, num=eval_k, return_score=True, qid=qid)
        if not docs:
            return [], []
        ranked_list = list(zip(docs, scores))
        docs_for_llm = docs[:topk]
        return docs_for_llm, ranked_list 
    
    def get_think(self, text):
        pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL)
        matches = pattern.findall(text)
        return matches[0].strip() if matches else ""

    def get_query(self, text):
        pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
        matches = pattern.findall(text)
        return matches[0] if matches else None

    def get_answer(self, text):
        pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
        matches = pattern.findall(text)
        return matches[0] if matches else None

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
        output_text, _ = self.generator.generate(messages, temperature=generation_temp)
        reasoning = self.get_think(output_text)
        prediction = self.get_answer(output_text)
        reasoning_path = [
            {'think': '', 'search_query': '', 'docs': search_docs},
            {'think': reasoning, 'prediction': prediction}
        ]
        
        return reasoning_path, prediction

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
    
        # SearchO1
        searcho1_sequences = ["<|end_search_query|>", " <|end_search_query|>", "<|end_search_query|>\n", " <|end_search_query|>\n", "<|end_search_query|>\n\n", " <|end_search_query|>\n\n"]
        searcho1_res_sequences = ["<|end_search_result|>", " <|end_search_result|>", "<|end_search_result|>\n", " <|end_search_result|>\n", "<|end_search_result|>\n\n", " <|end_search_result|>\n\n"]
        self.searcho1_stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(searcho1_sequences, self.tokenizer)])

        # SelfAsk
        selfask_sequences = ["Context:", "#", "Intermediate answer:" , "Intermediate answer: ", "\nIntermediate answer:"]
        self.selfask_stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(selfask_sequences, self.tokenizer)])
    
    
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