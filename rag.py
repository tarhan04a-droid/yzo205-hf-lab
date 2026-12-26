"""Disk-based multi-route retrieval and A* ranking for Allomaze."""
from __future__ import annotations

import ast
import hashlib
import heapq
import os
import re
import sqlite3
import time
import unicodedata
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, replace
from itertools import count
from fractions import Fraction
from decimal import Decimal, localcontext
from pathlib import Path
from urllib.parse import quote

ROUTES = ("cografya", "tarih", "bilim", "genel")
LABELS = {"cografya": "coğrafya", "tarih": "tarih", "bilim": "bilim", "genel": "genel"}
KEYWORDS = {
    "cografya": (
        "coğrafya", "harita", "konum", "ülke", "şehir", "ilçe", "köy", "mahalle", "kıta",
        "dağ", "göl", "deniz", "nehir", "akarsu", "boğaz", "geçit", "geçid", "ova",
        "yayla", "ada", "yarımada", "iklim", "rakım", "nüfus", "başkent", "bölge",
        "nerede", "nerde", "neresi",
    ),
    "tarih": (
        "tarih", "tarihçe", "yüzyıl", "antik", "medeniyet", "imparator", "osmanlı",
        "savaş", "fetih", "krallık", "padişah", "cumhuriyet", "inkılap", "arkeoloji",
        "hanedan", "milattan", "kuruluş", "dönem", "devrim",
    ),
    "bilim": (
        "bilim", "fizik", "kimya", "biyoloji", "matematik", "astronomi", "gezegen",
        "hücre", "atom", "molekül", "enerji", "elektrik", "teknoloji", "teor", "deney",
        "evrim", "tıp", "hastalık", "genetik", "algoritma", "bilgisayar", "yazılım",
    ),
}
STOPWORDS = set(
    "acaba ama bana ben bilgi bir bu da de daha ile ilgili için mi mı mu mü nasıl ne nedir "
    "o olarak sana şu ve veya verir misin hakkında anlat nerede nerde nerededir nerdedir "
    "neresi neresinde hangi kaç kimdir kim önceki sohbet sordum sormuştum sordun hatırla "
    "hatırlıyor musun söyle demiştim merhaba selam teşekkür ederim lütfen söyler "
    "nasılsın nasilsin iyiyim günaydın gunaydin "
    "hello hi hey how are you your i am is the a an of and or in on to for with "
    "what which who where when why do does did can could would please tell me about "
    "thanks thank good morning evening".split()
)
PLACE_TYPES = {"geçit", "geçidi", "dağ", "dağı", "göl", "gölü", "köy", "köyü",
               "mahalle", "mahallesi", "nehir", "nehri", "boğaz", "boğazı", "yayla",
               "yaylası", "ova", "ovası"}
LOCATION_WORDS = {"nerede", "nerde", "nerededir", "nerdedir", "neresi", "neresinde", "konumu"}


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).translate(str.maketrans("İI", "iı")).lower()
    return re.findall(r"[^\W_]+", text)


def terms(text: str) -> list[str]:
    return ["geçidi" if word == "geçiti" else word
            for word in words(text) if word not in STOPWORDS and len(word) > 1]



def fold_turkish(text: str) -> str:
    """Compare Turkish spelling including missing accents and dotless i."""
    text = unicodedata.normalize("NFD", text.replace("ı", "i"))
    return "".join(char for char in text if not unicodedata.combining(char))


def edit_distance(left: str, right: str) -> int:
    """Optimal string alignment distance, including adjacent transpositions."""
    left, right = fold_turkish(left), fold_turkish(right)
    previous = list(range(len(right) + 1))
    older = previous
    for i, char in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            cost = min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other))
            if i > 1 and j > 1 and char == right[j - 2] and left[i - 2] == other:
                cost = min(cost, older[j - 2] + 1)
            current.append(cost)
        older, previous = previous, current
    return previous[-1]


def normalize_intent(question: str) -> str:
    """Repair a misspelled 'eski' only when followed by a name-related word."""
    tokens = words(question)
    for index, token in enumerate(tokens[:-1]):
        if len(token) == 4 and edit_distance(token, "eski") <= 1 and tokens[index + 1] in {"adı", "adi", "ismi", "isim"}:
            tokens[index] = "eski"
    return " ".join(tokens)


def old_name_phrase(question: str) -> str | None:
    tokens = words(normalize_intent(question))
    for index in range(1, len(tokens) - 1):
        if tokens[index] == "eski" and tokens[index + 1] in {"adı", "adi", "ismi", "isim"}:
            entity = [token for token in tokens[:index]
                      if token not in STOPWORDS and token not in {'nın', 'nin', 'nun', 'nün', 'ın', 'in', 'un', 'ün'}]
            return " ".join(entity[-3:]) or None
    return None


def title_variants(token: str, db: sqlite3.Connection) -> str:
    """Resolve a title token using only indexed, bounded vocabulary lookups."""
    folded = fold_turkish(token)
    spellings = tuple(dict.fromkeys((token, folded, token.replace("i", "ı"))))
    # First prefer exact title words, then Turkish possessive/case suffixes.
    for spelling in spellings:
        if db.execute("SELECT 1 FROM temp.title_vocab WHERE term=? AND col='title' LIMIT 1", (spelling,)).fetchone():
            return spelling
    for suffix in ("larının", "lerinin", "nın", "nin", "nun", "nün", "ın", "in", "un", "ün"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            stem = token[:-len(suffix)]
            for spelling in dict.fromkeys((stem, fold_turkish(stem), stem.replace("i", "ı"))):
                if db.execute("SELECT 1 FROM temp.title_vocab WHERE term=? AND col='title' LIMIT 1", (spelling,)).fetchone():
                    return spelling
    if len(token) < 5:
        return token
    # Prefix range searches are indexed by FTS5 and avoid scanning the corpus.
    candidates = {}
    for prefix in dict.fromkeys(spelling[:3] for spelling in spellings):
        upper = prefix[:-1] + chr(ord(prefix[-1]) + 1)
        for term, count in db.execute(
            "SELECT term, doc FROM temp.title_vocab WHERE term >= ? AND term < ? AND col='title' LIMIT 128",
            (prefix, upper),
        ):
            distance = edit_distance(token, term)
            if distance <= (2 if len(token) >= 8 else 1):
                candidates[term] = (distance, -count)
    if not candidates:
        return token
    ranked = sorted(candidates, key=lambda term: candidates[term])
    # Do not guess when several equally close spellings compete.
    if len(ranked) > 1 and candidates[ranked[0]][0] == candidates[ranked[1]][0]:
        return token
    return ranked[0]


def repair_title_phrase(phrase: str) -> str:
    if not WIKI_DB_PATH.is_file():
        return phrase
    with closing(sqlite3.connect(WIKI_DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("CREATE VIRTUAL TABLE temp.title_vocab USING fts5vocab(main, genel, 'col')")
        return " ".join(title_variants(token, db) for token in words(phrase))

def route_scores(text: str) -> dict[str, int]:
    """Match Turkish keyword stems with a minimum length for prefix matching."""
    tokens = set(words(text))
    return {
        category: sum(any(token == keyword or (len(keyword) >= 3 and token.startswith(keyword))
                          for token in tokens) for keyword in keywords)
        for category, keywords in KEYWORDS.items()
    }


def article_routes(title: str, text: str) -> tuple[str, ...]:
    """General is the full fallback collection; a document may also enter several topics."""
    scores = route_scores(f"{title} {text[:300]}")
    return ("genel", *(category for category in KEYWORDS if scores[category]))


def choose_routes(question: str) -> tuple[str, ...]:
    scores = route_scores(question)
    ranked = sorted((category for category in KEYWORDS if scores[category]),
                    key=lambda category: -scores[category])
    return tuple(ranked[:2]) or ("genel",)


def named_place_phrase(question: str) -> str | None:
    """Extract a geographic name and feature type from a question."""
    tokens = terms(question)
    for index, token in enumerate(tokens[1:], 1):
        if token in PLACE_TYPES and tokens[index - 1] not in PLACE_TYPES:
            return " ".join(tokens[index - 1:index + 1])
    return None


def place_phrase(question: str) -> str | None:
    """For location questions, require the named feature and abstain without it."""
    if not set(words(question)).intersection(LOCATION_WORDS):
        return None
    return named_place_phrase(question)


def clean_text(text: str) -> str:
    return " ".join(text.replace("\x00", " ").split())


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    url: str = ""
    extra: bool = False


@dataclass(frozen=True)
class SearchResult:
    routes: tuple[str, ...]
    titles: tuple[str, ...]
    elapsed_ms: float
    passages: list[Passage]
    candidates: int = 0
    expanded: int = 0
    normalized_question: str = ""

    def breadcrumb(self, used_count: int | None = None) -> str:
        if not self.routes:
            return "[Rota: aritmetik] → [A*: atlandı]"
        route = " + ".join(LABELS[name] for name in self.routes)
        count = len(self.passages) if used_count is None else used_count
        return f"[Rota: {route}] → [A*: {count} parça · {self.elapsed_ms:.0f}ms]"


WIKI_DB_PATH = Path(os.environ.get("WIKI_DB_PATH", "/data/allomaze_wiki.db"))
EXTRA_DOCS_DIR = Path(os.environ.get("EXTRA_DOCS_DIR", Path(__file__).parent / "extra_docs"))


def sync_extra_docs(db_path: Path = WIKI_DB_PATH, directory: Path = EXTRA_DOCS_DIR) -> int:
    """Idempotently synchronize Markdown records into the existing four FTS5 tables."""
    if not db_path.is_file() or not directory.is_dir():
        return 0
    records = []
    digest = hashlib.sha256()
    for file in sorted(directory.glob("*.md")):
        content = file.read_text(encoding="utf-8-sig")
        digest.update(file.name.encode("utf-8") + b"\0" + content.encode("utf-8"))
        lines = content.splitlines()
        heading = next((i for i, line in enumerate(lines) if line.startswith("# ")), None)
        if heading is None:
            raise ValueError(f"{file.name}: ilk başlık '# Başlık' biçiminde olmalı.")
        title = clean_text(lines[heading][2:])
        body = "\n".join(lines[heading + 1:])
        text = clean_text(body[:1500])
        if not title or not text:
            raise ValueError(f"{file.name}: başlık ve metin gerekli.")
        records.append((file.name, title, body, text))

    fingerprint = digest.hexdigest()
    # A read-only comparison avoids acquiring a write lock on normal questions.
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        existing = db.execute("SELECT value FROM metadata WHERE key='extra_digest'").fetchone()
    if existing and existing[0] == fingerprint:
        return len(records)

    with closing(sqlite3.connect(db_path, timeout=15)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT value FROM metadata WHERE key='extra_digest'").fetchone()
            if existing and existing[0] == fingerprint:
                return len(records)
            db.execute("CREATE TABLE IF NOT EXISTS extra_records (route TEXT NOT NULL, article_rowid INTEGER NOT NULL, filename TEXT NOT NULL, PRIMARY KEY(route, article_rowid))")
            for route in ROUTES:
                db.execute(f"DELETE FROM {route} WHERE rowid IN (SELECT article_rowid FROM extra_records WHERE route=?)", (route,))
            db.execute("DELETE FROM extra_records")
            for filename, title, body, text in records:
                for route in article_routes(title, body):
                    cursor = db.execute(f"INSERT INTO {route}(title,text) VALUES (?,?)", (title, text))
                    db.execute("INSERT INTO extra_records VALUES (?,?,?)", (route, cursor.lastrowid, filename))
            db.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?)",
                           [("extra_digest", fingerprint), ("extra_docs", len(records))])
    return len(records)



def wikipedia_count() -> int:
    if not WIKI_DB_PATH.is_file():
        return 0
    with closing(sqlite3.connect(WIKI_DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT value FROM metadata WHERE key='articles'").fetchone()
        return int(row[0]) if row else 0


def passages(source: str, text: str) -> Iterable[Passage]:
    """Bound optional uploaded document chunks to the same size as Wikipedia excerpts."""
    text = clean_text(text)
    for start in range(0, len(text), 1300):
        yield Passage(source, text[start:start + 1500])
        if start + 1500 >= len(text):
            break


def local_passages(directory: Path) -> list[Passage]:
    return [passage for path in sorted(directory.glob("*.md"))
            for passage in passages(path.stem, path.read_text(encoding="utf-8"))]


def focused_passage(question: str, passage: Passage, max_words: int = 80) -> Passage:
    """Use a short contiguous excerpt near query words to limit CPU prefill."""
    tokens = passage.text.split()
    if old_name_phrase(question) or len(tokens) <= max_words:
        return passage
    query = set(terms(question))
    hit = [bool(query.intersection(terms(word))) for word in tokens]
    score = sum(hit[:max_words])
    best_score, best_start = score, 0
    for start in range(1, len(tokens) - max_words + 1):
        score += hit[start + max_words - 1] - hit[start - 1]
        if score > best_score:
            best_score, best_start = score, start
    return Passage(passage.source, " ".join(tokens[best_start:best_start + max_words]), passage.url, passage.extra)


def match_expression(question: str) -> str:
    phrase = named_place_phrase(question)
    if phrase:
        return f'"{phrase}"'
    tokens = list(dict.fromkeys(terms(question)))[:10]
    return " OR ".join(f'"{token}"' for token in tokens)


@dataclass(frozen=True)
class Candidate:
    title: str
    text: str
    rank: float
    route: str
    url: str = ""
    extra: bool = False


def bm25_cost(rank: float) -> float:
    return 1 / (1 + max(0.0, -rank))


def title_penalty(title: str, name: str | None) -> float:
    """A known non-negative lower bound for the remaining candidate cost."""
    penalty = 0.45 if "(" in title or "anlam ayrımı" in title.lower() else 0.0
    normalized_title = fold_turkish(" ".join(terms(title)))
    name = fold_turkish(name) if name else None
    if name and normalized_title != name:
        penalty += 0.25 if normalized_title.startswith(name + " ") else 0.65
    return penalty


def priority_cost(value: float, extra: bool) -> float:
    # This monotone transformation preserves an admissible lower bound.
    return max(0.0, value * 0.3 - 0.2) if extra else value


def lower_bound(candidate: Candidate, name: str | None) -> float:
    """A*: g is BM25 cost, h is the unavoidable title/ambiguity penalty."""
    return priority_cost(bm25_cost(candidate.rank) + title_penalty(candidate.title, name), candidate.extra)


def candidate_cost(candidate: Candidate, query: set[str], name: str | None) -> float | None:
    """Finish evaluating the coverage and route penalties only when expanded."""
    candidate_words = {fold_turkish(word) for word in terms(f"{candidate.title} {candidate.text}")}
    matched = len({fold_turkish(word) for word in query}.intersection(candidate_words))
    if matched < min(2, len(query)):
        return None
    coverage_cost = (1 - matched / max(1, len(query))) * 0.5
    category_cost = 0.15 if candidate.route != "genel" and route_scores(f"{candidate.title} {candidate.text[:300]}")[candidate.route] == 0 else 0.0
    total = bm25_cost(candidate.rank) + title_penalty(candidate.title, name) + coverage_cost + category_cost
    return priority_cost(total, candidate.extra)


# Arithmetic is evaluated locally using a bounded AST. The allowlist excludes
# names, function calls, attributes and executable code.
def arithmetic_expression(question: str) -> str | None:
    expression = question.strip().casefold()
    expression = re.sub(r"^(?:what is|what's|how much is|calculate|compute|hesapla)\s+", "", expression)
    expression = re.sub(r"\s*(?:kaç(?:tır)?|nedir|ne eder|equals)\s*[?.!]*$", "", expression)
    expression = expression.rstrip(" ?!=.")
    expression = expression.translate(str.maketrans("×÷−", "*/-"))
    if not expression or len(expression) > 128:
        return None
    if not re.fullmatch(r"[0-9+*/().\s-]+", expression) or "**" in expression or "//" in expression:
        return None
    if not re.search(r"[+*/-]", expression[1:]):
        return None
    if any(len(number.replace(".", "")) > 8 for number in re.findall(r"\d+(?:\.\d+)?", expression)):
        return None
    # Treat a number with leading zeroes as ordinary decimal notation.
    expression = re.sub(r"(?<![\d.])0+(?=\d)", "", expression)
    try:
        ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    return expression


def calculate_arithmetic(expression: str) -> str:
    """Return the exact result when possible, without calling the language model."""
    def evaluate(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError("Unsupported arithmetic operation")

    result = evaluate(ast.parse(expression, mode="eval").body)
    if result.denominator == 1:
        return str(result.numerator)
    denominator = result.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    with localcontext() as context:
        context.prec = max(40, len(str(abs(result.numerator))) + 30)
        decimal = Decimal(result.numerator) / Decimal(result.denominator)
        if denominator == 1:
            return format(decimal, "f")
        approximate = format(decimal, ".12f").rstrip("0").rstrip(".")
    return f"{result.numerator}/{result.denominator} ≈ {approximate}"


def search(question: str, top_k: int = 2, documents: Iterable[Passage] = ()) -> SearchResult:
    started = time.perf_counter()
    if arithmetic_expression(question) is not None:
        return SearchResult((), (), 0.0, [])
    documents = tuple(documents)
    old_name = old_name_phrase(question)
    if old_name:
        corrected = repair_title_phrase(old_name)
        normalized = (f"{corrected} eski adı nedir? Yeni adından hemen önceki adıyla "
                      "birlikte belgede geçen diğer eski adları dönemleriyle kısaca belirt.")
        result = _search(normalized, top_k, documents, title_phrase=corrected)
    else:
        normalized = question
        result = _search(question, top_k, documents)
        if not result.passages and WIKI_DB_PATH.is_file():
            query_words = terms(question)[:10]
            if query_words:
                repaired = repair_title_phrase(" ".join(query_words))
                corrections = dict(zip(query_words, words(repaired)))
                normalized = " ".join(corrections.get(word, word) for word in words(question))
                if normalized != " ".join(words(question)):
                    result = _search(normalized, top_k, documents)
    return replace(result, elapsed_ms=(time.perf_counter() - started) * 1000,
                   normalized_question=normalized)


def _search(question: str, top_k: int, documents: Iterable[Passage],
            title_phrase: str | None = None) -> SearchResult:
    started = time.perf_counter()
    routes = ("genel", "tarih") if title_phrase else choose_routes(question)
    match = f'title:"{title_phrase}"' if title_phrase else match_expression(question)
    query = set(terms(title_phrase or question))
    name = title_phrase or named_place_phrase(question)
    if not match or top_k <= 0:
        return SearchResult(routes, (), (time.perf_counter() - started) * 1000, [])

    # Each candidate has an admissible f=g+h score. Expansion computes the
    # remaining non-negative penalties, then inserts a goal with h=0.
    # The first k distinct goals popped are the minimum-cost retrieved articles.
    frontier: list[tuple[float, int, int, Candidate]] = []
    serial = count()
    total = 0

    def enqueue(candidate: Candidate) -> None:
        nonlocal total
        total += 1
        heapq.heappush(frontier, (lower_bound(candidate, name), 1, next(serial), candidate))

    if WIKI_DB_PATH.is_file():
        with closing(sqlite3.connect(WIKI_DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA cache_size=-8192")
            has_extras = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='extra_records'").fetchone() is not None
            for route in routes:
                # SQLite's rank column uses the same BM25 weights but can return
                # a limited ranked result set more efficiently than sorting bm25().
                rows = db.execute(
                    f"SELECT rowid,title,text,rank FROM {route} WHERE {route} MATCH ? "
                    f"AND rank MATCH 'bm25(6.0,1.0)' ORDER BY rank LIMIT 32",
                    (match,),
                ).fetchall()
                extra_ids = set()
                if has_extras:
                    extra_rows = db.execute(
                        f"SELECT {route}.rowid,{route}.title,{route}.text,bm25({route},6.0,1.0) "
                        f"FROM {route} JOIN extra_records ON extra_records.article_rowid={route}.rowid "
                        f"AND extra_records.route=? WHERE {route} MATCH ?",
                        (route, match),
                    ).fetchall()
                    extra_ids = {row[0] for row in extra_rows}
                    rows.extend(extra_rows)
                processed = set()
                for rowid, title, text, rank in rows:
                    if rowid in processed:
                        continue
                    processed.add(rowid)
                    if title_phrase and fold_turkish(" ".join(terms(title))) != fold_turkish(title_phrase):
                        continue
                    extra = rowid in extra_ids
                    url = "" if extra else "https://tr.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="")
                    enqueue(Candidate(title, text, rank, route, url, extra))

    for document in documents:
        if title_phrase and fold_turkish(" ".join(terms(document.source))) != fold_turkish(title_phrase):
            continue
        tokens = terms(document.source + " " + document.text)
        coverage = len({fold_turkish(word) for word in query}.intersection(fold_turkish(word) for word in tokens))
        if coverage < min(2, len(query)):
            continue
        if name and f" {name} " not in " " + " ".join(tokens) + " ":
            continue
        if not set(routes).intersection(article_routes(document.source, document.text)):
            continue
        enqueue(Candidate(document.source, document.text, -float(coverage), routes[0], document.url, document.extra))

    selected: list[Passage] = []
    seen: set[str] = set()
    expanded = 0
    while frontier and len(selected) < top_k:
        _, phase, _, candidate = heapq.heappop(frontier)
        key = candidate.title.casefold()
        if key in seen:
            continue
        if phase == 1:
            expanded += 1
            cost = candidate_cost(candidate, query, name)
            if cost is not None:
                heapq.heappush(frontier, (cost, 0, next(serial), candidate))
            continue
        seen.add(key)
        selected.append(Passage(candidate.title, clean_text(candidate.text), candidate.url, candidate.extra))

    return SearchResult(routes, tuple(item.source for item in selected),
                        (time.perf_counter() - started) * 1000, selected, total, expanded)
