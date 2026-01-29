#!/usr/bin/env python3

import sqlite3
import numpy as np
from pathlib import Path
from tqdm import tqdm
import fasttext

DB_PATH = Path("eigen.sqlite")
MODEL_PATH = Path("models/fasttext/cc.en.300.bin")

EMB_ID = "fasttext_cc_en_300d"
NOTES = "fastText Common Crawl English 300d (subword-based)"

BATCH_SIZE = 1000


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError("eigen.sqlite not found — run build_db.py first")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"fastText model missing: {MODEL_PATH}")

    print("📦 Loading fastText model (this may take a moment)")
    model = fasttext.load_model(str(MODEL_PATH))
    dims = model.get_dimension()

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;
        """
    )

    # Register embedding space (idempotent)
    cur.execute(
        """
        INSERT OR IGNORE INTO embeddings (emb_id, dims, notes)
        VALUES (?, ?, ?)
        """,
        (EMB_ID, dims, NOTES),
    )
    conn.commit()

    # Fetch words that don't yet have vectors for this emb_id
    cur.execute(
        """
        SELECT w.word_id, w.word
        FROM words w
        LEFT JOIN vectors v
          ON v.word_id = w.word_id AND v.emb_id = ?
        WHERE v.word_id IS NULL
        ORDER BY w.word_id
        """,
        (EMB_ID,),
    )

    rows = cur.fetchall()
    print(f"🔢 Embedding {len(rows):,} words")

    batch = []

    for word_id, word in tqdm(rows, unit="word"):
        vec = model.get_word_vector(word)
        vec = np.asarray(vec, dtype=np.float32)

        batch.append(
            (
                EMB_ID,
                word_id,
                vec.tobytes(),
            )
        )

        if len(batch) >= BATCH_SIZE:
            cur.executemany(
                """
                INSERT INTO vectors (emb_id, word_id, vec)
                VALUES (?, ?, ?)
                """,
                batch,
            )
            conn.commit()
            batch.clear()

    if batch:
        cur.executemany(
            """
            INSERT INTO vectors (emb_id, word_id, vec)
            VALUES (?, ?, ?)
            """,
            batch,
        )
        conn.commit()

    cur.execute(
        "SELECT COUNT(*) FROM vectors WHERE emb_id = ?", (EMB_ID,)
    )
    count = cur.fetchone()[0]

    print(f"✅ Done — {count:,} vectors stored ({dims}d)")
    conn.close()


if __name__ == "__main__":
    main()
