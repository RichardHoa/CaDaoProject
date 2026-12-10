"""
Hybrid retrieval for the search page (spec: GitHub issue #1).

Candidates come from several sources at once, with no score thresholds, and are
merged by rank with Reciprocal Rank Fusion, because the sources' raw scores are
on different scales. The best of them are then reranked by a CrossEncoder, whose
score is the one shown to visitors. ML models are injected, so this module runs without them.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, NamedTuple

from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz, process

DENSE_POOL = 100
LEXICAL_POOL = 100
FUZZY_POOL = 20
FUZZY_MIN_RATIO = 85
RRF_K = 60
KEYWORD_TOP = 3
KEYWORD_POOL = 50
KEYWORD_WEIGHT = 0.5
RERANK_POOL = 50
RELEVANCE_CUTOFF = 0.02
SUGGESTION_COUNT = 5

LABEL_TEXT = "Khớp theo lời thơ"
LABEL_MEANING = "Khớp theo ý nghĩa"
LABEL_FUZZY = "Gần giống lời thơ"
LABEL_KEYWORD = "Khớp từ khóa: {}"
SUGGESTION_SUFFIX = " (gợi ý)"

# query (as typed), number of Entries -> [(entry index, match label)], best first
DenseRetriever = Callable[[str, int], list[tuple[int, str]]]
# query -> [(keyword, similarity)], best first
KeywordMatcher = Callable[[str], list[tuple[str, float]]]
# [(query, document)] -> relevance scores in 0..1, one per pair
Reranker = Callable[[list[tuple[str, str]]], list[float]]


def strip_diacritics(text):
    text = unicodedata.normalize("NFC", text).lower()
    # NFD does not decompose đ, so it would survive the combining-mark removal
    text = text.replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def syllables(text):
    return re.findall(r"\w+", strip_diacritics(text))


def tokens(text):
    """Syllables plus adjacent-syllable pairs, so multi-syllable words and quoted phrases score highly."""
    sylls = syllables(text)
    return sylls + [f"{a}_{b}" for a, b in zip(sylls, sylls[1:])]


def _keyword_key(keyword):
    return unicodedata.normalize("NFC", keyword).strip().lower()


def clean_category_string(c):
    return c.replace('(', '').replace(')', '').strip().lower()


class _FusedHit(NamedTuple):
    index: int
    score: float
    label: str
    best_list: str


@dataclass
class SearchResult:
    entry: dict
    label: str
    score: float


class _Bm25Source:
    def __init__(self, texts, label):
        self.label = label
        self.index = BM25Okapi([tokens(t) or [""] for t in texts])

    def rank(self, query):
        scores = self.index.get_scores(tokens(query))
        matched = [i for i in range(len(scores)) if scores[i] > 0]
        matched.sort(key=lambda i: -scores[i])
        return [(i, self.label) for i in matched[:LEXICAL_POOL]]


class _FuzzySource:
    def __init__(self, texts):
        self.texts = [" ".join(syllables(t)) for t in texts]

    def rank(self, query):
        query_sylls = syllables(query)
        if len(query_sylls) < 2:
            return []
        matches = process.extract(
            " ".join(query_sylls),
            self.texts,
            scorer=fuzz.partial_ratio,
            limit=FUZZY_POOL,
            score_cutoff=FUZZY_MIN_RATIO,
        )
        return [(idx, LABEL_FUZZY) for _, _, idx in matches]


class _KeywordSource:
    def __init__(self, entries, matcher: KeywordMatcher):
        self.matcher = matcher
        self.entries_by_keyword = {}
        for i, entry in enumerate(entries):
            for keyword in entry.get("keywords", "").split(","):
                if keyword.strip():
                    self.entries_by_keyword.setdefault(_keyword_key(keyword), []).append(i)

    def rank(self, query, dense_ranked):
        best_keyword = {}
        for keyword, similarity in self.matcher(query)[:KEYWORD_TOP]:
            for idx in self.entries_by_keyword.get(_keyword_key(keyword), []):
                if idx not in best_keyword or similarity > best_keyword[idx][1]:
                    best_keyword[idx] = (keyword, similarity)
        dense_rank = {idx: rank for rank, (idx, _) in enumerate(dense_ranked)}
        order = sorted(
            best_keyword,
            key=lambda i: (-best_keyword[i][1], dense_rank.get(i, len(dense_rank)), i),
        )
        return [(i, LABEL_KEYWORD.format(best_keyword[i][0])) for i in order[:KEYWORD_POOL]]


class SearchEngine:
    def __init__(self, entries, dense: DenseRetriever, keywords: KeywordMatcher, reranker: Reranker):
        self.entries = entries
        self.dense = dense
        self.reranker = reranker
        entry_texts = [e.get("poem", "") for e in entries]
        self.text_source = _Bm25Source(entry_texts, LABEL_TEXT)
        self.meaning_source = _Bm25Source([e.get("meaning", "") for e in entries], LABEL_MEANING)
        self.fuzzy_source = _FuzzySource(entry_texts)
        self.keyword_source = _KeywordSource(entries, keywords)

    def search(self, query, category=None, k=20):
        dense_ranked = self.dense(query, DENSE_POOL)
        ranked_by_source = {
            "dense": dense_ranked,
            "text": self.text_source.rank(query),
            "meaning": self.meaning_source.rank(query),
            "fuzzy": self.fuzzy_source.rank(query),
            "keyword": self.keyword_source.rank(query, dense_ranked),
        }
        fused = self._fuse(ranked_by_source)
        filtered = fused
        wanted = clean_category_string(category or "")
        if wanted not in ("all", ""):
            filtered = [
                hit for hit in fused
                if clean_category_string(self.entries[hit.index].get("category", "")) == wanted
            ]
        reranked = self._rerank(query, filtered[:max(RERANK_POOL, k)])
        relevant = [(hit, score) for hit, score in reranked if score >= RELEVANCE_CUTOFF]
        if relevant:
            results = [SearchResult(self.entries[hit.index], hit.label, score) for hit, score in relevant[:k]]
        else:
            results = [
                SearchResult(self.entries[hit.index], hit.label + SUGGESTION_SUFFIX, score)
                for hit, score in reranked[:min(k, SUGGESTION_COUNT)]
            ]
        self._log(query, category, ranked_by_source, fused, reranked, results)
        return results

    def _rerank(self, query, hits):
        if not hits:
            return []
        pairs = [
            (query, f"{self.entries[hit.index].get('poem', '')}\n{self.entries[hit.index].get('meaning', '')}")
            for hit in hits
        ]
        scores = [float(s) for s in self.reranker(pairs)]
        # sorted() is stable, so equal scores keep their fused order
        return sorted(zip(hits, scores), key=lambda pair: -pair[1])

    def _log(self, query, category, ranked_by_source, fused, reranked, results):
        print(f"\n[SEARCH] Query: '{query}' (Filter: '{category}')")
        counts = ", ".join(f"{name}={len(ranked)}" for name, ranked in ranked_by_source.items())
        print(f"  [CANDIDATES] {counts}")
        print(f"  [FUSED] Top {min(10, len(fused))} before filter:")
        for i, hit in enumerate(fused[:10]):
            entry = self.entries[hit.index]
            print(f"    [{i}] {hit.score:.4f} | best: {hit.best_list} | {entry.get('category', '')} | {entry.get('poem', '')[:80]!r}")
        print(f"  [RERANKED] Top {min(10, len(reranked))} after filter (cut-off {RELEVANCE_CUTOFF}):")
        for i, (hit, score) in enumerate(reranked[:10]):
            entry = self.entries[hit.index]
            print(f"    [{i}] {score:.4f} | {hit.label} | {entry.get('category', '')} | {entry.get('poem', '')[:80]!r}")
        print(f"[FINAL] Returning {len(results)} Entries")

    @staticmethod
    def _fuse(ranked_by_source):
        scores = {}
        best = {}
        for name, ranked in ranked_by_source.items():
            weight = KEYWORD_WEIGHT if name == "keyword" else 1.0
            for rank, (idx, label) in enumerate(ranked, start=1):
                scores[idx] = scores.get(idx, 0.0) + weight / (RRF_K + rank)
                if idx not in best or rank < best[idx][0]:
                    best[idx] = (rank, name, label)
        order = sorted(scores, key=lambda i: (-scores[i], best[i][0], i))
        return [_FusedHit(i, scores[i], best[i][2], best[i][1]) for i in order]
