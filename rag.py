"""Small, offline lexical retrieval index for Allomaze."""
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

STOPWORDS = set("acaba ama bana ben bilgi bir bu da de daha ile ilgili için mi mı mu mü nasıl ne nedir o olarak sana şu ve veya verir misin hakkında anlat önceki sohbet".split())


def terms(text: str) -> list[str]:
    normalized = text.translate(str.maketrans("İI", "iı")).lower()
    return [word for word in re.findall(r"[^\W_]+", normalized) if word not in STOPWORDS and len(word) > 1]


@dataclass(frozen=True)
class Passage:
    source: str
    text: str


def passages(source: str, text: str) -> Iterable[Passage]:
    words = text.split()
    for start in range(0, len(words), 160):
        yield Passage(source, " ".join(words[start:start + 200]))
        if start + 200 >= len(words):
            break


def local_passages(directory: Path) -> list[Passage]:
    documents = []
    for path in sorted(directory.glob("*.md")):
        documents.extend(passages(path.stem, path.read_text(encoding="utf-8")))
    return documents


def retrieve(query: str, documents: list[Passage], limit: int = 4) -> list[Passage]:
    query_terms = set(terms(query))
    if not query_terms or not documents:
        return []
    frequencies = [Counter(terms(doc.source + " " + doc.text)) for doc in documents]
    lengths = [sum(counter.values()) for counter in frequencies]
    average = max(1, sum(lengths) / len(lengths))
    idf = {}
    for word in query_terms:
        count = sum(word in counter for counter in frequencies)
        idf[word] = math.log(1 + (len(documents) - count + 0.5) / (count + 0.5))
    ranked = []
    for doc, counter, length in zip(documents, frequencies, lengths):
        matched = query_terms.intersection(counter)
        if not matched:
            continue
        score = sum(idf[word] * counter[word] * 2.2 / (counter[word] + 1.2 * (0.25 + 0.75 * length / average)) for word in matched)
        ranked.append((score, doc))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in ranked[:limit]]
