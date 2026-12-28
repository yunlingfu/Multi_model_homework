"""SQLite stores source metadata and normalized float32 embedding vectors."""

import sqlite3
from pathlib import Path

import numpy as np


class Index:
    def __init__(self, path):
        path = path.expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY, kind TEXT NOT NULL, path TEXT NOT NULL,
                model TEXT NOT NULL, modified INTEGER NOT NULL, size INTEGER NOT NULL,
                UNIQUE(kind, path)
            );
            CREATE TABLE IF NOT EXISTS vectors (
                file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                ordinal INTEGER NOT NULL, page INTEGER, excerpt TEXT NOT NULL,
                embedding BLOB NOT NULL, PRIMARY KEY(file_id, ordinal)
            );
            CREATE INDEX IF NOT EXISTS files_model ON files(kind, model);
        """)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def current(self, kind, path, model, stamp):
        return self.db.execute(
            "SELECT id FROM files WHERE kind=? AND path=? AND model=? AND modified=? AND size=?",
            (kind, str(path), model, *stamp),
        ).fetchone()

    def get(self, file_id):
        rows = self.db.execute(
            "SELECT page, excerpt, embedding FROM vectors WHERE file_id=? ORDER BY ordinal", (file_id,)
        ).fetchall()
        parts = [(page, excerpt) for page, excerpt, _ in rows]
        return parts, np.stack([np.frombuffer(blob, dtype="<f4") for _, _, blob in rows])

    def save(self, kind, path, model, stamp, parts, vectors):
        self.delete(kind, path)
        file_id = self.db.execute(
            "INSERT INTO files(kind,path,model,modified,size) VALUES(?,?,?,?,?)",
            (kind, str(path), model, *stamp),
        ).lastrowid
        self.db.executemany(
            "INSERT INTO vectors(file_id,ordinal,page,excerpt,embedding) VALUES(?,?,?,?,?)",
            [(file_id, i, page, excerpt, vector.astype("<f4").tobytes())
             for i, ((page, excerpt), vector) in enumerate(zip(parts, vectors))],
        )

    def delete(self, kind, path):
        self.db.execute("DELETE FROM files WHERE kind=? AND path=?", (kind, str(path)))

    def prune(self, kind, root):
        paths = self.db.execute("SELECT path FROM files WHERE kind=?", (kind,)).fetchall()
        with self.db:
            for (name,) in paths:
                path = Path(name)
                if root in path.parents and not path.is_file():
                    self.delete(kind, path)

    def has_model(self, kind, model):
        return self.db.execute("SELECT 1 FROM files WHERE kind=? AND model=? LIMIT 1", (kind, model)).fetchone()

    def search(self, kind, model, query, limit):
        rows = self.db.execute(
            """SELECT f.path, v.page, v.excerpt, v.embedding, f.modified, f.size, v.ordinal FROM files f
               JOIN vectors v ON f.id=v.file_id WHERE f.kind=? AND f.model=? ORDER BY f.path,v.ordinal""",
            (kind, model),
        ).fetchall()
        if not rows:
            return []
        vectors = np.stack([np.frombuffer(row[3], dtype="<f4") for row in rows])
        if vectors.shape[1:] != query.shape:
            raise ValueError("Embedding dimensions differ. Re-index with the configured model.")
        best = {}
        opening = {}
        available = {}
        for (path, page, excerpt, _, modified, size, ordinal), score in zip(rows, vectors @ query):
            if path not in available:
                try:
                    stat = Path(path).stat()
                    available[path] = (stat.st_mtime_ns, stat.st_size) == (modified, size)
                except OSError:
                    available[path] = False
            if not available[path]:
                continue
            if kind == "paper" and ordinal < 2:
                opening[path] = max(opening.get(path, -1), float(score))
            if path not in best or score > best[path][0]:
                best[path] = (float(score), path, page, excerpt)
        for path, score in opening.items():
            best_score, _, page, excerpt = best[path]
            # Consider whether the subject is also present near the title and abstract.
            best[path] = (0.75 * best_score + 0.25 * score, path, page, excerpt)
        return sorted(best.values(), key=lambda hit: -hit[0])[:limit]
