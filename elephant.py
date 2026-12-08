"""
SearchR1 + Elephant (self-contained; only needs SearchR1_Model from inspiration.py).

Elephant is a *decision* model: it cannot generate text, it only answers
choice / score / noul (yes-no) questions through POST /v1/systemone.

Two independent augmentations, chosen with args.elephant_mode:

  "query_type"     -> Elephant answers a `choice` question: what kind of answer does
                      the question expect (7 categories)? Predicted once per question.
                      A short cue for that type is appended to every search query.
  "specific_query" -> The SearchR1 model (vLLM, already loaded) rewrites each search
                      query to be more specific. Elephant then answers a `noul`
                      (yes/no) question: "is the rewrite a faithful, more specific
                      version?" If yes, both the original and the rewrite are
                      searched and merged; if no, only the original is used.
  None             -> plain SearchR1 (Elephant server is not started).

The SearchR1 loop is untouched: only `_search_for_step` is overridden.
"""
import atexit
import json
import os
import re
import subprocess
import time

import requests

from inspiration import SearchR1_Model


# --------------------------------------------------------------------------- #
# Elephant (llama.cpp) server
# --------------------------------------------------------------------------- #
class ElephantServer:
    """
    Starts llama-server for the Elephant GGUF, waits until healthy, and exposes
    decide(state, questions) -> POST /v1/systemone.

    Optional config attributes:
      elephant_gpu  : GPU index for the server (sets CUDA_VISIBLE_DEVICES for the
                      child process only). Use 1 when vLLM occupies GPU 0.
      elephant_ctx  : context size (default 4096; decision prompts are short)
      elephant_ngl  : layers offloaded to GPU (default 99 = all)
    """

    def __init__(self, config):
        base = 20000
        self.port = base + int(getattr(config, "slurm_job_id", "0")) % base
        self.model = config.elephant_path
        self.server_bin = config.llama_server_path
        self.log = config.elephant_log
        self.ctx = getattr(config, "elephant_ctx", 4096)
        self.ngl = getattr(config, "elephant_ngl", 99)
        self.gpu = getattr(config, "elephant_gpu", None)
        self.url = f"http://127.0.0.1:{self.port}"
        self.process = None
        self._raw_printed = 0
        atexit.register(self.terminate)

    def _read_log(self, tail=3000):
        try:
            with open(self.log, "r", encoding="utf-8", errors="replace") as f:
                return f.read()[-tail:]
        except FileNotFoundError:
            return ""

    def start(self, timeout=900):
        log_dir = os.path.dirname(self.log)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        env = dict(os.environ)
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)

        cmd = [
            self.server_bin, "-m", self.model,
            "-ngl", str(self.ngl), "-c", str(self.ctx), "-np", "1",
            "-fa", "on", "--jinja",
            "--host", "127.0.0.1", "--port", str(self.port),
        ]
        print(f"[elephant] starting: {' '.join(cmd)}  (CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')})")
        with open(self.log, "w", encoding="utf-8") as log:
            self.process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

        deadline = time.time() + timeout
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited, see {self.log}:\n" + self._read_log())
            if time.time() > deadline:
                self.terminate()
                raise RuntimeError(f"llama-server not healthy after {timeout}s, see {self.log}:\n" + self._read_log())
            try:
                if requests.get(f"{self.url}/health", timeout=2).status_code == 200:
                    break
            except (requests.ConnectionError, requests.Timeout):
                pass
            time.sleep(5)
        if "decision model type" not in self._read_log(tail=10**7):
            print("WARNING: no decision metadata in elephant log (llama.cpp too old?)")
        print(f"[elephant] server ready at {self.url}")

    def terminate(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

    def decide(self, state, questions):
        r = requests.post(f"{self.url}/v1/systemone",
                          json={"state": state, "questions": questions}, timeout=300)
        r.raise_for_status()
        resp = r.json()
        if self._raw_printed < 3:   # show the real response shape for the first calls
            self._raw_printed += 1
            print(f"[elephant] raw /v1/systemone response: {json.dumps(resp)[:600]}")
        return resp


# --------------------------------------------------------------------------- #
# Response parsing (tolerant: the exact JSON layout is found by key search)
# --------------------------------------------------------------------------- #
def _find(obj, key):
    """First value stored under `key` anywhere in a nested dict/list structure."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def parse_choice(resp, qname, labels):
    """Return the chosen label (one of `labels`, in option order) or None."""
    node = _find(resp, qname)
    cand = None
    if isinstance(node, str):
        cand = node
    elif isinstance(node, dict):
        for k in ("choice", "label", "answer", "key"):
            if isinstance(node.get(k), str):
                cand = node[k]
                break
        if cand is None and isinstance(node.get("probabilities"), dict) and node["probabilities"]:
            cand = max(node["probabilities"], key=node["probabilities"].get)
    if cand is None:
        return None
    c = cand.strip()
    for lab in labels:                                   # exact / case-insensitive label
        if c.lower() == lab.lower():
            return lab
    if len(c) == 1 and c.isalpha():                      # letter A, B, C ... -> option index
        idx = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".find(c.upper())
        if 0 <= idx < len(labels):
            return labels[idx]
    return None


def parse_noul(resp, qname):
    """
    Return the noul answer as a score in [0, 1] (probability of "yes"), or None if it
    cannot be read. Real response: {"answers": {"<name>": {"type": "noul", "noul": 0.81}}}
    """
    node = _find(resp, qname)
    val = node.get("noul") if isinstance(node, dict) else node
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        v = val.strip().lower()
        if v in ("true", "yes"):
            return 1.0
        if v in ("false", "no"):
            return 0.0
        try:
            return float(v)
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- #
# Function 1: expected query type  (Elephant `choice`)
# --------------------------------------------------------------------------- #
# label sent to Elephant -> (final label, description shown to the model)
QUERY_TYPE_OPTIONS = {
    "Numerical": ("Numerical", "the answer is a number, count, amount, date or other quantity"),
    "Description": ("Description", "the answer is a description or definition of something"),
    "Enumeration": ("Enumeration (list)", "the answer is a list of several items"),
    "Location": ("Location", "the answer is a place, or where something is"),
    "Short factual": ("Short factual", "the answer is one short fact such as a name or an entity"),
    "Explanatory": ("Explanatory", "the answer is an explanation of why or how something happens"),
    "Comparative": ("Comparative", "the answer compares two or more things"),
}
QUERY_TYPES = [v[0] for v in QUERY_TYPE_OPTIONS.values()]
DEFAULT_QUERY_TYPE = "Short factual"

# Cue words appended to the search string (BM25 sees them). Tune or empty out.
QUERY_TYPE_HINTS = {
    "Numerical": "number amount count",
    "Description": "description",
    "Enumeration (list)": "list",
    "Location": "location",
    "Short factual": "",
    "Explanatory": "explanation reason",
    "Comparative": "comparison difference",
}


def predict_query_type(server: ElephantServer, question: str) -> str:
    """Ask Elephant what kind of answer `question` expects."""
    questions = {
        "qtype": {
            "type": "choice",
            "instructions": "What kind of answer does the question expect?",
            "criteria": {k: v[1] for k, v in QUERY_TYPE_OPTIONS.items()},
        }
    }
    try:
        resp = server.decide(question.strip(), questions)
    except requests.RequestException as e:
        print(f"[elephant] query-type call failed ({e}); using '{DEFAULT_QUERY_TYPE}'")
        return DEFAULT_QUERY_TYPE
    chosen = parse_choice(resp, "qtype", list(QUERY_TYPE_OPTIONS))
    if chosen is None:
        print(f"[elephant] could not read query type from response; using '{DEFAULT_QUERY_TYPE}'")
        return DEFAULT_QUERY_TYPE
    return QUERY_TYPE_OPTIONS[chosen][0]


def add_query_type_to_search(query: str, query_type: str) -> str:
    hint = QUERY_TYPE_HINTS.get(query_type, "")
    return f"{query} {hint}".strip()


# --------------------------------------------------------------------------- #
# Function 2: more specific query  (vLLM writes it, Elephant `noul` verifies it)
# --------------------------------------------------------------------------- #
PROMPT_SPECIFIC_QUERY = """Rewrite the search query so that it is more specific, keeping its current focus.
Add only details from the question that the search query is missing (full entity names, the exact attribute asked for, dates, units, qualifiers). Do not restate the whole question, do not drop anything from the search query, and do not answer.
Output only the rewritten query on a single line.

Question: {question}
Search query: {query}
Rewritten query:"""


def rewrite_query_with_llm(generator, query: str, question: str) -> str:
    """Rewrite `query` using the already-loaded vLLM generator. Returns '' on failure."""
    prompt = PROMPT_SPECIFIC_QUERY.format(question=question.strip(), query=query.strip())
    try:
        text, _ = generator.generate(
            [{"role": "user", "content": prompt}],
            stopping_criteria=["\n"], max_new_tokens=64, do_sample=False,
        )
    except ValueError as e:                      # prompt too long for the context window
        print(f"[elephant] rewrite skipped: {e}")
        return ""
    out = text.strip().splitlines()[0] if text.strip() else ""
    out = re.sub(r"^(rewritten query|search query|query)\s*:\s*", "", out, flags=re.I)
    out = out.strip().strip("\"'`").strip()
    return out if 0 < len(out) <= 300 else ""


def elephant_rewrite_score(server: ElephantServer, question: str, original: str, rewritten: str):
    """Elephant `noul`: P(rewrite is a faithful, more specific version) in [0,1], or None."""
    state = {"question": question.strip(), "original_query": original, "rewritten_query": rewritten}
    questions = {
        "faithful": {
            "type": "noul",
            "instructions": ("Is rewritten_query a more specific version of original_query that keeps "
                             "the same meaning, stays relevant to the question, and does not answer it?"),
        }
    }
    try:
        return parse_noul(server.decide(state, questions), "faithful")
    except requests.RequestException as e:
        print(f"[elephant] rewrite check failed ({e})")
        return None


def generate_specific_query(generator, server, query: str, question: str,
                            verify: bool = True, threshold: float = 0.5):
    """
    Returns (specific_query_or_None, info_dict). None means "use the original only".
    The rewrite is kept when Elephant's yes-probability is >= threshold.
    """
    rewritten = rewrite_query_with_llm(generator, query, question)
    info = {"rewrite": rewritten, "elephant_score": None, "elephant_accepts": None}
    if not rewritten or rewritten.lower() == query.lower():
        return None, info
    if verify:
        score = elephant_rewrite_score(server, question, query, rewritten)
        info["elephant_score"] = score
        if score is None:
            print("[elephant] could not read verification answer; accepting the rewrite")
        else:
            info["elephant_accepts"] = score >= threshold
            if score < threshold:
                return None, info
    return rewritten, info


# --------------------------------------------------------------------------- #
# SearchR1 with Elephant
# --------------------------------------------------------------------------- #
class SearchR1_Elephant(SearchR1_Model):
    MODES = (None, "query_type", "specific_query")

    def __init__(self, device, args):
        super().__init__(device, args)      # vLLM generator + reranker retriever
        self.mode = getattr(args, "elephant_mode", None)
        if self.mode not in self.MODES:
            raise ValueError(f"elephant_mode must be one of {self.MODES}, got {self.mode!r}")
        self.verify = getattr(args, "elephant_verify_rewrite", True)
        self.threshold = getattr(args, "elephant_accept_threshold", 0.5)
        self.elephant = None
        if self.mode is not None:
            self.elephant = ElephantServer(args)
            self.elephant.start()
        self._question = ""
        self._query_type = None
        self._step_log = []

    def inference(self, question, generation_temp=0.7, qid=None):
        self._question = question
        self._step_log = []
        self._query_type = None
        if self.mode == "query_type":
            self._query_type = predict_query_type(self.elephant, question)
            print(f"[{qid}] elephant query type: {self._query_type}")

        reasoning_path, prediction = super().inference(question, generation_temp, qid)

        i = 0
        for step in reasoning_path:          # attach what Elephant did to each search step
            if "search_query" in step and i < len(self._step_log):
                step["elephant"] = self._step_log[i]
                i += 1
        return reasoning_path, prediction

    def _search_for_step(self, query, qid=None, context=None):
        if self.mode is None:
            return super()._search_for_step(query, qid=qid)

        query = query.strip()
        log = {"mode": self.mode, "original_query": query}
        queries = [query]

        if self.mode == "query_type":
            queries = [add_query_type_to_search(query, self._query_type)]
            log["query_type"] = self._query_type

        elif self.mode == "specific_query":
            specific, info = generate_specific_query(
                self.generator, self.elephant, query, self._question,
                verify=self.verify, threshold=self.threshold)
            log.update(info)
            if specific is not None:
                queries.append(specific)

        log["searched_queries"] = queries
        print(f"[{qid}] elephant search queries: {queries}")
        self._step_log.append(log)

        results = [self.retriever.search(q, qid=qid) for q in queries]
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