"""Stream Turkish Wikipedia into four on-disk SQLite FTS5 indexes."""
import argparse
import os
import sqlite3
from collections import Counter
from pathlib import Path

from rag import ROUTES, article_routes, clean_text, sync_extra_docs

DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.tr"
BATCH_SIZE = 1000


def build(output: Path, extra_docs: Path) -> None:
    from datasets import load_dataset
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".building")
    if temporary.exists():
        raise FileExistsError(f"An incomplete build exists: {temporary}")
    counts = Counter()
    pending = {route: [] for route in ROUTES}
    total = 0

    # Stream full records without loading the data set or an embedding model into RAM.
    articles = load_dataset(DATASET, CONFIG, split="train", streaming=True)
    with sqlite3.connect(temporary) as db:
        db.execute("PRAGMA cache_size=-16384")
        db.execute("PRAGMA temp_store=FILE")
        for route in ROUTES:
            db.execute(f"CREATE VIRTUAL TABLE {route} USING fts5(title, text, tokenize='unicode61 remove_diacritics 2')")
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

        def flush() -> None:
            with db:
                for route, rows in pending.items():
                    db.executemany(f"INSERT INTO {route}(title,text) VALUES (?,?)", rows)
                    counts[route] += len(rows)
                    rows.clear()

        for article in articles:
            title = clean_text(article["title"])
            original = article["text"]
            text = clean_text(original[:1500])
            if not title or not text:
                continue
            total += 1
            for route in article_routes(title, original):
                pending[route].append((title, text))
            if total % BATCH_SIZE == 0:
                flush()
            if total % 25000 == 0:
                print(f"{total:,} articles | {dict(counts)}", flush=True)
        flush()
        db.executemany("INSERT INTO metadata VALUES (?,?)",
                       [("articles", total), ("dataset", DATASET), ("config", CONFIG),
                        *((route, counts[route]) for route in ROUTES)])
        db.commit()
    extra_count = sync_extra_docs(temporary, extra_docs)
    print(f"Indexed {extra_count} extra documents", flush=True)
    # Publish only a fully written database, keeping an existing index usable until then.
    os.replace(temporary, output)
    print(f"Completed {total:,} articles | {dict(counts)} | {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(os.environ.get("WIKI_DB_PATH", "data/allomaze_wiki.db")))
    parser.add_argument("--extra-docs", type=Path, default=Path(__file__).parent / "extra_docs")
    parser.add_argument("--extras-only", action="store_true", help="Synchronize extra docs without reloading Wikipedia")
    args = parser.parse_args()
    if args.extras_only:
        if not args.output.is_file():
            parser.error("Existing index is required for --extras-only")
        print(f"Synchronized {sync_extra_docs(args.output, args.extra_docs)} extra documents")
    else:
        build(args.output, args.extra_docs)
