#!/usr/bin/env python3

import sqlite3
from pathlib import Path
import unicodedata

DB_PATH = Path("eigen.sqlite")
WORDLIST_PATH = Path("data/words.txt")


def normalize(word: str) -> str:
    """
    Normalise for lookup / joining purposes.
    We keep the original surface form elsewhere.
    """
    return unicodedata.normalize("NFKC", word).lower()


def main():
    if not WORDLIST_PATH.exists():
        raise FileNotFoundError(f"Missing word list: {WORDLIST_PATH}")

    print(f"📖 Reading words from {WORDLIST_PATH}")

    words = []
    with WORDLIST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if not w:
                continue
            words.append(w)

    print(f"🔤 Loaded {len(words):,} words")

    print(f"🗄️  Opening database {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Pragmas tuned for bulk load (safe enough for local use)
    cur.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA temp_store = MEMORY;
        PRAGMA foreign_keys = ON;
        """
    )

    print("📐 Creating schema (if missing)")
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS words (
        word_id INTEGER PRIMARY KEY,
        word TEXT NOT NULL UNIQUE,
        norm TEXT NOT NULL,
        has_apostrophe INTEGER NOT NULL,
        has_hyphen INTEGER NOT NULL,
        has_digit INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_words_norm ON words(norm);

        -- Track embedding spaces (so you can have multiple)
        CREATE TABLE IF NOT EXISTS embeddings (
        emb_id TEXT PRIMARY KEY,
        dims INTEGER NOT NULL,
        created_at TEXT DEFAULT (datetime('now')),
        notes TEXT
        );

        -- Store vectors as float32 bytes
        CREATE TABLE IF NOT EXISTS vectors (
        emb_id TEXT NOT NULL,
        word_id INTEGER NOT NULL,
        vec BLOB NOT NULL,
        PRIMARY KEY (emb_id, word_id),
        FOREIGN KEY (emb_id) REFERENCES embeddings(emb_id) ON DELETE CASCADE,
        FOREIGN KEY (word_id) REFERENCES words(word_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_vectors_word ON vectors(word_id);
        """
    )

    print("✍️  Inserting words")
    batch = []
    for w in words:
        batch.append(
            (
                w,
                normalize(w),
                1 if "'" in w else 0,
                1 if "-" in w else 0,
                1 if any(ch.isdigit() for ch in w) else 0,
            )
        )

    cur.executemany(
        """
        INSERT OR IGNORE INTO words
          (word, norm, has_apostrophe, has_hyphen, has_digit)
        VALUES (?, ?, ?, ?, ?)
        """,
        batch,
    )

    conn.commit()

    cur.execute("SELECT COUNT(*) FROM words")
    count = cur.fetchone()[0]
    print(f"✅ Database ready: {count:,} unique words stored")

    conn.close()


if __name__ == "__main__":
    main()
