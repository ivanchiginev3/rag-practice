"""Optional, request-local second retrieval pass. No mutation of the active index."""
import asyncio
import re
from dataclasses import dataclass

import numpy as np

from embeddings import BGE
from retrieval import Match, SearchIndex, normalize

MIN_TFIDF = 0.13
RETRY_LIMIT = 0.34
MIN_SIMILARITY = 0.57
MIN_LEAD = 0.025


@dataclass(frozen=True)
class Candidate:
    mode: str
    hits: list[Match]
    context: list[Match]
    required: set[str]


def split_question(text):
    parts = re.split(
        r"\?\s+(?:[аи]\s+)?|(?:,\s*|\s+(?:и|а)\s+)(?=(?:ка[кч]\w*|где|когда|куда|почему|зачем|сколько|"
        r"до какого|на сколько|кто|можно ли|надо ли|что)\b)", text.strip(), maxsplit=1, flags=re.I,
    )
    if len(parts) == 2 and all(len(re.findall(r"\w{3,}", part)) >= 3 for part in parts):
        return parts
    return []


def by_best_chunk(index, scores):
    best = {}
    for i in np.argsort(-scores, kind="stable"):
        best.setdefault(index.chunks[i].doc_id, int(i))
    return best


def focus(index, vectors, parts, queries, hits, top_k, cited):
    """Require two distinct documents and keep the original citation."""
    evidence = {}
    for part, vector in zip(parts, queries):
        raw = vectors @ vector
        dense = by_best_chunk(index, raw)
        if len(dense) < 2:
            return None
        doc, other = list(dense)[:2]
        best = dense[doc]
        lexical, _ = index.search(part, 5, "final")
        ids = {m.chunk.doc_id: m.chunk.chunk_id for m in lexical}
        if doc not in ids or raw[best] < MIN_SIMILARITY:
            return None
        if doc != lexical[0].chunk.doc_id and raw[best] - raw[dense[other]] < MIN_LEAD:
            return None
        group = index.by_doc[doc]
        anchor = next(i for i in group if index.chunks[i].chunk_id == ids[doc])
        if sum(len(index.chunks[i].text) for i in group) <= 1600:
            take = [best, *group]
        else:
            take = [best, anchor] + [i+1 for i in (best, anchor) if i+1 in group]
        evidence[doc] = list(dict.fromkeys(take))

    required = set(evidence)
    if len(required) != 2 or not cited <= required:
        return None
    # Alternate passages so that a long first document cannot fill the context.
    matches = [Match(index.chunks[line[i]], hits[0].score)
               for i in range(max(map(len, evidence.values())))
               for line in evidence.values() if i < len(line)]
    kept = [m for m in hits if m.chunk.doc_id not in required]
    return Candidate("split", (matches[:2] + kept)[:top_k], matches, required)


def fuse(index, vectors, question, query, top_k):
    """Reciprocal rank fusion at document and passage level after model abstention."""
    text = normalize(question)
    lex = index.scores(text, "final")
    raw = vectors @ query
    left = by_best_chunk(index, lex)
    right = by_best_chunk(index, raw)
    leaders = list(right.values())[:2]
    margin = raw[leaders[0]] - raw[leaders[1]] if len(leaders) > 1 else 0
    weight = 3.0 if margin >= 0.04 else 2.0
    ranks = {doc: i for i, doc in enumerate(right, 1)}
    combined = {doc: 1 / (4+i) + weight / (4+ranks[doc]) for i, doc in enumerate(left, 1)}
    order = sorted(left, key=combined.get, reverse=True)
    keep = set(list(left)[:min(3, top_k)])
    for doc in order:
        if len(keep) >= max(top_k, 5):
            break
        keep.add(doc)
    selected = [d for d in order if d in keep]
    confidence = float(lex.max())
    scores = lex.copy()
    anchors, retrieved = [], []
    for doc in selected:
        group = index.by_doc[doc]
        local_rank = np.argsort(np.argsort(-lex[group], kind="stable"))
        dense_rank = np.argsort(np.argsort(-raw[group], kind="stable"))
        chunk_scores = 1/(2+local_rank) + weight/(2+dense_rank)
        chosen = group[int(chunk_scores.argmax())]
        score = confidence * combined[doc] / combined[selected[0]]
        scores[group] = score * chunk_scores / chunk_scores.max()
        anchors.append(chosen)
        retrieved.append(Match(index.chunks[chosen], score))
    candidates = [i for doc in selected for i in index.by_doc[doc]]
    best = sorted(candidates, key=scores.__getitem__, reverse=True)[:12]
    context = index._context_order(text, anchors, best, scores)
    allowed = {index.chunks[i].doc_id for i in context}
    front = []
    for doc in selected[:2]:
        if doc in allowed and len(index.by_doc[doc]) > 4:
            front.extend([left[doc], right[doc]])
    ordered = list(dict.fromkeys(front + context))[:14]
    matches = [Match(index.chunks[i], float(scores[i])) for i in ordered]
    return Candidate("retry", retrieved[:top_k], matches, {selected[0]})


async def propose(model: BGE, index: SearchIndex, vectors, question, top_k, hits, answer, cited):
    if not hits or hits[0].score < MIN_TFIDF:
        return None
    refused = answer.status == "insufficient_evidence"
    if refused and answer.grounding_status != "not_checked":
        return None
    if not refused and len(cited) != 1:
        return None
    parts = split_question(question)
    if parts and top_k >= 2:
        queries = await model.query(parts)
        candidate = await asyncio.to_thread(focus, index, vectors, parts, queries, hits, top_k, cited)
        if candidate:
            return candidate
    if refused and hits[0].score < RETRY_LIMIT:
        query = (await model.query([question]))[0]
        return await asyncio.to_thread(fuse, index, vectors, question, query, top_k)
    return None
