#!/usr/bin/env python3
import sqlite3
from pathlib import Path
import numpy as np
from tqdm import tqdm
from gensim.models import KeyedVectors

DB_PATH = Path("eigen.sqlite")
MODEL_PATH = Path("models/word2vec/GoogleNews-vectors-negative300.bin")

EMB_ID = "word2vec_googlenews_300d"
NOTES = "word2vec GoogleNews 300d; OOV words skipped"
BATCH_SIZE = 2000

def main():
    if not DB_PATH.exists():
        raise FileNotFoundError("eigen.sqlite not found — run build_db.py first")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")

    print("📦 Loading word2vec KeyedVectors (can take a bit)")
    kv = KeyedVectors.load_word2vec_format(str(MODEL_PATH), binary=True)
    dims = int(kv.vector_size)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript("""
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;
    """)

    cur.execute(
        "INSERT OR IGNORE INTO embeddings (emb_id, dims, notes) VALUES (?, ?, ?)",
        (EMB_ID, dims, NOTES),
    )
    conn.commit()

    # Only words not yet embedded for this emb_id
    cur.execute("""
        SELECT w.word_id, w.word
        FROM words w
        LEFT JOIN vectors v
          ON v.word_id = w.word_id AND v.emb_id = ?
        WHERE v.word_id IS NULL
        ORDER BY w.word_id
    """, (EMB_ID,))
    rows = cur.fetchall()
    print(f"🔢 Considering {len(rows):,} words from your lexicon")

    batch = []
    embedded = 0
    oov = 0

    for word_id, word in tqdm(rows, unit="word"):
        if word in kv:
            vec = np.asarray(kv[word], dtype=np.float32)
            batch.append((EMB_ID, word_id, vec.tobytes()))
            embedded += 1
        else:
            oov += 1

        if len(batch) >= BATCH_SIZE:
            cur.executemany(
                "INSERT INTO vectors (emb_id, word_id, vec) VALUES (?, ?, ?)",
                batch,
            )
            conn.commit()
            batch.clear()

    if batch:
        cur.executemany(
            "INSERT INTO vectors (emb_id, word_id, vec) VALUES (?, ?, ?)",
            batch,
        )
        conn.commit()

    print(f"✅ Done — embedded {embedded:,}, OOV skipped {oov:,} (dims={dims})")

    cur.execute("SELECT COUNT(*) FROM vectors WHERE emb_id = ?", (EMB_ID,))
    print(f"🗄️  Stored vectors for emb_id={EMB_ID}: {cur.fetchone()[0]:,}")

    conn.close()

if __name__ == "__main__":
    main()
