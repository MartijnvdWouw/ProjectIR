from sentence_transformers.cross_encoder import CrossEncoder
from pyserini.search.lucene import LuceneSearcher


# BM25 - First ranker
lucene_bm25_searcher = LuceneSearcher.from_prebuilt_index('msmarco-v1-passage')
hits = lucene_bm25_searcher.search('what is a lobster roll?')

for i in range(0, 10):
    print(f'{i+1:2} {hits[i].docid:7} {hits[i].score:.5f}')


# MiniLM - Second ranker
minilm_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
scores = minilm_model.predict([["My first", "sentence pair"], ["Second text", "pair"]])
print(scores)

# for qid, q in queries.items():
#     hits = searcher.search(q, 1000)     # Top 1000 resultaten BM25
    
#     query_results = []
#     for hit in hits:    # MiniLM reranker?
#         d = hit.docid
#         score = minilm_model.predict()


# /vol/csedu-nobackup/course/I00041_informationretrieval/shared/msmarco/corpus.jsonl