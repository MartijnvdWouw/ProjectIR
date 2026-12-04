"""
SearchR1 + Elephant.

Two independent augmentations (pick one via args.elephant_mode):

  "query_type"     -> Elephant predicts the expected answer type of the question
                      (once per question); a short hint for that type is appended
                      to every search query SearchR1 issues.
  "specific_query" -> For every search query SearchR1 issues, Elephant writes a
                      more specific version (given the original question as
                      context). Both the original and the specific query are
                      searched and the results are merged.
  None             -> plain SearchR1.

The SearchR1 loop itself is untouched: we override `_search_for_step`, which the
loop already calls for each <search>...</search>.
"""
import re
import requests

from inspiration import SearchR1_Model, ElephantServer

# --------------------------------------------------------------------------- #
# Query types
# --------------------------------------------------------------------------- #
QUERY_TYPES = [
    "Numerical",
    "Description",
    "Enumeration (list)",
    "Location",
    "Short factual",
    "Explanatory",
    "Comparative",
]
DEFAULT_QUERY_TYPE = "Short factual"

# Words appended to the search string (BM25 first stage sees these, so they are
# natural-language cues rather than the raw label). Tune / empty out as needed.
QUERY_TYPE_HINTS = {
    "Numerical": "number amount count",
    "Description": "description",
    "Enumeration (list)": "list",
    "Location": "location",
    "Short factual": "",
    "Explanatory": "explanation reason",
    "Comparative": "comparison difference",
}

# Matching is done on these keys -> canonical label
_TYPE_PATTERNS = {
    "numerical": "Numerical",
    "description": "Description",
    "enumeration": "Enumeration (list)",
    "list": "Enumeration (list)",
    "location": "Location",
    "short factual": "Short factual",
    "factual": "Short factual",
    "explanatory": "Explanatory",
    "comparative": "Comparative",
}

PROMPT_QUERY_TYPE = """Classify the question into exactly one of these categories:
{categories}

Answer with the category name only.

Question: {question}
Category:"""

PROMPT_SPECIFIC_QUERY = """Rewrite the search query so that it is more specific and better suited to retrieve the passages that answer the question.
Keep every named entity, and make explicit what the question implies (the exact attribute asked for, dates, units, qualifiers).
Do not answer the question. Output only the rewritten query on a single line.

Question: {question}
Search query: {query}
Rewritten query:"""


# --------------------------------------------------------------------------- #
# Elephant call helper
# --------------------------------------------------------------------------- #
def elephant_complete(server: ElephantServer, prompt: str, max_tokens: int = 64) -> str:
    """
    Single place that talks to Elephant. Uses llama-server's standard OpenAI-style
    chat endpoint. If your Elephant build expects the /v1/systemone `decide`
    schema instead, swap the body of this function; nothing else needs to change.
    """
    resp = requests.post(
        f"{server.url}/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


# --------------------------------------------------------------------------- #
# Function 1: expected query type
# --------------------------------------------------------------------------- #
def parse_query_type(text: str) -> str:
    """Map free-form model output to one of QUERY_TYPES (earliest mention wins)."""
    t = text.lower()
    best, best_pos = None, len(t) + 1
    for key, label in _TYPE_PATTERNS.items():
        m = re.search(r"\b" + re.escape(key) + r"\b", t)
        if m and m.start() < best_pos:
            best, best_pos = label, m.start()
    return best or DEFAULT_QUERY_TYPE


def predict_query_type(server: ElephantServer, question: str) -> str:
    """Ask Elephant for the expected answer type of `question`."""
    prompt = PROMPT_QUERY_TYPE.format(
        categories="\n".join(f"- {c}" for c in QUERY_TYPES), question=question.strip()
    )
    try:
        return parse_query_type(elephant_complete(server, prompt, max_tokens=16))
    except requests.RequestException as e:
        print(f"[elephant] query-type call failed ({e}); using '{DEFAULT_QUERY_TYPE}'")
        return DEFAULT_QUERY_TYPE


def add_query_type_to_search(query: str, query_type: str) -> str:
    """Append the type hint to a search string."""
    hint = QUERY_TYPE_HINTS.get(query_type, "")
    return f"{query} {hint}".strip()


# --------------------------------------------------------------------------- #
# Function 2: more specific query
# --------------------------------------------------------------------------- #
def generate_specific_query(server: ElephantServer, query: str, question: str) -> str:
    """
    Ask Elephant for a more specific rewrite of `query` (the search string SearchR1
    produced), using the original `question` as context. Falls back to `query`
    if the output is empty or implausible.
    """
    prompt = PROMPT_SPECIFIC_QUERY.format(question=question.strip(), query=query.strip())
    try:
        out = elephant_complete(server, prompt, max_tokens=64)
    except requests.RequestException as e:
        print(f"[elephant] specific-query call failed ({e}); using original query")
        return query
    out = out.strip().splitlines()[0] if out.strip() else ""
    out = re.sub(r"^(rewritten query|search query|query)\s*:\s*", "", out, flags=re.I)
    out = out.strip().strip("\"'`")
    return out if 0 < len(out) <= 300 else query


# --------------------------------------------------------------------------- #
# SearchR1 with Elephant
# --------------------------------------------------------------------------- #
class SearchR1_Elephant(SearchR1_Model):
    MODES = (None, "query_type", "specific_query")

    def __init__(self, device, args):
        super().__init__(device, args)
        self.mode = getattr(args, "elephant_mode", None)
        if self.mode not in self.MODES:
            raise ValueError(f"elephant_mode must be one of {self.MODES}, got {self.mode!r}")
        self.elephant = None
        if self.mode is not None:
            self.elephant = ElephantServer(args)
            self.elephant.start()
        self._question = ""
        self._query_type = None
        self._step_log = []

    # ---- per-question setup, then the unchanged SearchR1 loop ---------------
    def inference(self, question, generation_temp=0.7, qid=None):
        self._question = question
        self._step_log = []
        self._query_type = None
        if self.mode == "query_type":
            self._query_type = predict_query_type(self.elephant, question)
            print(f"[{qid}] elephant query type: {self._query_type}")

        reasoning_path, prediction = super().inference(question, generation_temp, qid)

        # attach what Elephant did to the matching search steps (for analysis)
        i = 0
        for step in reasoning_path:
            if "search_query" in step and i < len(self._step_log):
                step["elephant"] = self._step_log[i]
                i += 1
        return reasoning_path, prediction

    # ---- hook used by the SearchR1 loop for every <search> ------------------
    def _search_for_step(self, query, qid=None, context=None):
        if self.mode is None or getattr(self.args, "generation_method", None) == "deep_research":
            return super()._search_for_step(query, qid=qid, context=context)

        query = query.strip()
        log = {"mode": self.mode, "original_query": query}
        queries = [query]

        if self.mode == "query_type":
            queries = [add_query_type_to_search(query, self._query_type)]
            log["query_type"] = self._query_type

        elif self.mode == "specific_query":
            specific = generate_specific_query(self.elephant, query, self._question)
            log["specific_query"] = specific
            if specific.lower() != query.lower():
                queries.append(specific)

        log["searched_queries"] = queries
        print(f"[{qid}] elephant search queries: {queries}")
        self._step_log.append(log)

        results = [self.retriever.search(q, qid=qid, context=context) for q in queries]
        return self._merge(results, getattr(self.args, "retrieval_topk", 3)), None

    @staticmethod
    def _merge(result_lists, k):
        """Round-robin merge of ranked lists, de-duplicated, truncated to k."""
        seen, merged = set(), []
        for rank in range(max((len(r) for r in result_lists), default=0)):
            for docs in result_lists:
                if rank < len(docs):
                    key = docs[rank].get("id", docs[rank].get("contents"))
                    if key not in seen:
                        seen.add(key)
                        merged.append(docs[rank])
        return merged[:k]