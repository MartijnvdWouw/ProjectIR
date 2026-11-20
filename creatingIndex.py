"""
Build a Lucene (BM25) index with stored raw documents from ONE corpus file.

Each index gets its own private collection folder containing a single link to the
corpus file, so the shared folder (which holds both corpora) is never indexed as a whole.

Usage:
    python build_index.py full       # -> indexes/lucene-index-wiki2-large
    python build_index.py partial    # -> indexes/lucene-index-wiki2-small
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path("/vol/csedu-nobackup/course/I00041_informationretrieval/users/ableckmann")
SHARED = Path("/vol/csedu-nobackup/course/I00041_informationretrieval/shared/trqa/data/shared")

CORPORA = {
    "full": (SHARED / "corpus_wikipedia_en-20251001_rewritten.jsonl",
             BASE / "indexes/lucene-index-wiki2-large"),
    "partial": (SHARED / "corpus_wikipedia_en-20251001_rewritten_partial.jsonl",
                BASE / "indexes/lucene-index-wiki2-small"),
}
THREADS = 4


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n

def build_index(corpus_path, index_dir):
    if not corpus_path.exists():
        raise FileNotFoundError(corpus_path)

    # one private collection folder per index
    collection_dir = BASE / "data" / f"collection_{index_dir.name}"
    for d in (index_dir, collection_dir):  # start from a clean state
        if d.exists():
            shutil.rmtree(d)
    collection_dir.mkdir(parents=True)
    index_dir.parent.mkdir(parents=True, exist_ok=True)

    target = collection_dir / corpus_path.name
    try:
        os.symlink(corpus_path, target)         # no extra disk space
    except OSError:
        print("symlink failed, copying the corpus instead (needs disk space)")
        shutil.copyfile(corpus_path, target)

    subprocess.run(
        [
            sys.executable, "-m", "pyserini.index.lucene",
            "--collection", "JsonCollection",
            "--input", str(collection_dir),
            "--index", str(index_dir),
            "--generator", "DefaultLuceneDocumentGenerator",
            "--threads", str(THREADS),
            "--storeRaw",
        ],
        check=True,
    )

        # verify: number of indexed docs must equal number of corpus lines
    # (importing pyserini.search needs this variable to exist, the value is never used)
    os.environ.setdefault("OPENAI_API_KEY", "dummy")
    from pyserini.search.lucene import LuceneSearcher
    n_docs = LuceneSearcher(str(index_dir)).num_docs
    n_lines = count_lines(corpus_path)
    print(f"index docs: {n_docs} | corpus lines: {n_lines}")
    if n_docs != n_lines:
        print("WARNING: counts differ. If the index has more docs, something was indexed twice; "
              "if 0, the symlink was not followed, so use a real copy.")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "full"
    if which not in CORPORA:
        sys.exit(f"Unknown option '{which}', use: {' | '.join(CORPORA)}")
    corpus, index = CORPORA[which]
    build_index(corpus, index)
