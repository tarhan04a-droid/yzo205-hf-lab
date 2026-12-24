"""Small, offline lexical retrieval index for Allomaze."""
import math
import os
import sqlite3
import re
from collections import Counter
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

STOPWORDS = set("acaba ama bana ben bilgi bir bu da de daha ile ilgili için mi mı mu mü nasıl ne nedir o olarak sana şu ve veya verir misin hakkında anlat önceki sohbet merhaba selam teşekkür ederim lütfen söyler misin".split())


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


WIKIPEDIA_DB = Path(os.environ.get("WIKIPEDIA_DB", "/data/wiki.sqlite"))


def wikipedia_count() -> int:
    if not WIKIPEDIA_DB.is_file():
        return 0
    with closing(sqlite3.connect(f"file:{WIKIPEDIA_DB}?mode=ro", uri=True)) as connection:
        return int(connection.execute("SELECT value FROM metadata WHERE key='passages'").fetchone()[0])


def retrieve_wikipedia(query: str, limit: int = 4) -> list[Passage]:
    if not WIKIPEDIA_DB.is_file():
        return []
    words = list(dict.fromkeys(terms(query)))[:12]
    if not words:
        return []
    expression = " OR ".join(f'"{word}"' for word in words)
    with closing(sqlite3.connect(f"file:{WIKIPEDIA_DB}?mode=ro", uri=True)) as connection:
        rows = connection.execute(
            "SELECT title, body FROM wiki WHERE wiki MATCH ? ORDER BY bm25(wiki, 5.0, 1.0) LIMIT ?",
            (expression, limit * 3),
        ).fetchall()
    results = []
    seen = set()
    for title, body in rows:
        if title in seen:
            continue
        seen.add(title)
        source = f"Türkçe Vikipedi: {title} (https://tr.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}) – CC BY-SA 3.0, 21.07.2023"
        results.append(Passage(source, body))
        if len(results) == limit:
            break
    return results
