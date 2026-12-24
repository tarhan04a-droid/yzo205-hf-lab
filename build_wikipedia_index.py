"""Build a local FTS5 index from the Kaggle Turkish Wikipedia JSON archive."""
import argparse
import io
import json
import sqlite3
import zipfile
from pathlib import Path

from rag import passages


def records(stream):
    decoder = json.JSONDecoder()
    buffer = stream.read(1024 * 1024).lstrip()
    if not buffer.startswith("["):
        raise ValueError("Expected a JSON array")
    buffer = buffer[1:]
    while True:
        buffer = buffer.lstrip()
        if not buffer:
            buffer = stream.read(1024 * 1024)
            if not buffer:
                raise ValueError("Unexpected end of JSON array")
            continue
        if buffer.startswith("]"):
            return
        if buffer.startswith(","):
            buffer = buffer[1:]
            continue
        try:
            record, end = decoder.raw_decode(buffer)
        except json.JSONDecodeError:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                raise
            buffer += chunk
            continue
        yield record
        buffer = buffer[end:]


def build(archive: Path, output: Path):
    temporary = output.with_suffix(".building")
    if temporary.exists():
        raise FileExistsError(f"Incomplete index already exists: {temporary}")
    articles = count = 0
    pending = []
    with sqlite3.connect(temporary) as db, zipfile.ZipFile(archive) as zipped:
        db.execute("PRAGMA cache_size=-16000")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE VIRTUAL TABLE wiki USING fts5(title, body, tokenize='unicode61 remove_diacritics 2')")
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value INTEGER NOT NULL)")
        filename = next(name for name in zipped.namelist() if name.endswith(".json"))
        with zipped.open(filename) as member, io.TextIOWrapper(member, encoding="utf-8") as stream:
            for record in records(stream):
                title = record.get("title", "").strip()
                body = record.get("text", "").strip()
                if not title or not body:
                    continue
                articles += 1
                for passage in passages(title, body):
                    pending.append((title, passage.text))
                if len(pending) >= 2000:
                    db.executemany("INSERT INTO wiki(title, body) VALUES (?, ?)", pending)
                    count += len(pending)
                    pending.clear()
                    db.commit()
                if articles % 25000 == 0:
                    print(f"{articles:,} articles, {count:,} passages indexed", flush=True)
        db.executemany("INSERT INTO wiki(title, body) VALUES (?, ?)", pending)
        count += len(pending)
        db.executemany("INSERT INTO metadata VALUES (?, ?)", [("articles", articles), ("passages", count)])
        db.commit()
    temporary.replace(output)
    print(f"Completed: {articles:,} articles, {count:,} passages", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.output)
