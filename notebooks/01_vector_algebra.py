# notebooks/01_vector_algebra.py
# Run with: marimo edit notebooks/01_vector_algebra.py

import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import sqlite3
    import numpy as np

    return mo, np, sqlite3


@app.cell
def _(mo):
    mo.md(
        """
    # Vector Algebra Sketchbook

    Explore semantic directions in embedding space.

    **Classic example:** `king - man + woman ≈ queen`

    The vector `king - man` encodes a "royalty" direction.
    Apply it to `woman` and you should get `queen`.
    """
    )
    return


@app.cell
def _(mo):
    db_path = mo.ui.text(value="eigen.sqlite", label="SQLite DB")
    db_path
    return (db_path,)


@app.cell
def _(db_path, mo, sqlite3):
    _conn = sqlite3.connect(db_path.value)
    _cur = _conn.cursor()
    _cur.execute("SELECT emb_id, dims FROM embeddings ORDER BY emb_id")
    _emb_options = {f"{row[0]} ({row[1]}d)": row[0] for row in _cur.fetchall()}
    _conn.close()
    
    emb_id = mo.ui.dropdown(
        options=_emb_options,
        value=list(_emb_options.keys())[0] if _emb_options else None,
        label="Embedding Space"
    )
    emb_id
    return (emb_id,)


@app.cell
def _(db_path, emb_id, mo, np, sqlite3):
    conn = sqlite3.connect(db_path.value)
    cur = conn.cursor()

    cur.execute("SELECT dims FROM embeddings WHERE emb_id = ?", (emb_id.value,))
    row = cur.fetchone()
    if not row:
        mo.stop(True, mo.md(f"❌ Embedding `{emb_id.value}` not found"))
    dims = row[0]

    cur.execute(
        """
        SELECT w.word, v.vec
        FROM vectors v
        JOIN words w ON w.word_id = v.word_id
        WHERE v.emb_id = ?
        """,
        (emb_id.value,),
    )
    rows = cur.fetchall()

    word2vec = {}
    for word, blob in rows:
        word2vec[word] = np.frombuffer(blob, dtype=np.float32, count=dims).copy()

    def normalize(v):
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else v

    def get_vec(word):
        v = word2vec.get(word)
        if v is None:
            v = word2vec.get(word.lower())
        return v

    def nearest(vec, top_k=10, exclude=None):
        exclude = set(exclude or [])
        vec_n = normalize(vec)
        results = []
        for w, v in word2vec.items():
            if w in exclude:
                continue
            sim = float(np.dot(normalize(v), vec_n))
            results.append((w, sim))
        results.sort(key=lambda x: -x[1])
        return results[:top_k]

    mo.md(f"Loaded **{len(word2vec):,}** vectors ({dims}d)")
    return get_vec, nearest


@app.cell
def _(mo):
    mo.md(
        """
    ## Vector Arithmetic

    Enter an expression like: `king - man + woman`

    Supports `+` and `-` with word tokens.
    """
    )
    return


@app.cell
def _(mo):
    expr = mo.ui.text(value="king - man + woman", label="Expression", full_width=True)
    top_k = mo.ui.slider(value=10, start=5, stop=50, step=5, label="Top K results")
    mo.hstack([expr, top_k], widths=[3, 1], gap=2)
    return expr, top_k


@app.cell
def _(expr, get_vec, mo, nearest, top_k):
    import re

    raw = expr.value.strip()
    if not raw:
        mo.stop(True, mo.md("Enter an expression above."))

    tokens = re.split(r"\s*([+-])\s*", raw)
    tokens = [t.strip() for t in tokens if t.strip()]

    result_vec = None
    sign = 1.0
    used_words = set()
    errors = []

    for tok in tokens:
        if tok == "+":
            sign = 1.0
        elif tok == "-":
            sign = -1.0
        else:
            v = get_vec(tok)
            if v is None:
                errors.append(tok)
            else:
                used_words.add(tok)
                used_words.add(tok.lower())
                if result_vec is None:
                    result_vec = sign * v
                else:
                    result_vec = result_vec + sign * v
            sign = 1.0

    if errors:
        mo.stop(True, mo.md(f"❌ Words not found: {', '.join(errors)}"))

    if result_vec is None:
        mo.stop(True, mo.md("❌ No valid vectors in expression"))

    expr_neighbors = nearest(result_vec, top_k=int(top_k.value), exclude=used_words)
    expr_rows = [
        {"rank": i + 1, "word": w, "similarity": f"{s:.4f}"}
        for i, (w, s) in enumerate(expr_neighbors)
    ]

    mo.vstack(
        [
            mo.md(f"**`{raw}`** → nearest neighbors:"),
            mo.ui.table(expr_rows),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
    ---
    ## Extract & Apply a Direction

    Find the vector that transforms one word into another, then apply it to a third word.

    Example: direction from `man` → `king`, applied to `woman` → ?
    """
    )
    return


@app.cell
def _(mo):
    from_word = mo.ui.text(value="man", label="From")
    to_word = mo.ui.text(value="king", label="To")
    apply_to = mo.ui.text(value="woman", label="Apply to")
    dir_top_k = mo.ui.slider(value=10, start=5, stop=50, step=5, label="Top K")
    mo.hstack([from_word, to_word, apply_to, dir_top_k], gap=2)
    return apply_to, dir_top_k, from_word, to_word


@app.cell
def _(apply_to, dir_top_k, from_word, get_vec, mo, nearest, to_word):
    v_from = get_vec(from_word.value)
    v_to = get_vec(to_word.value)
    v_apply = get_vec(apply_to.value)

    missing = []
    if v_from is None:
        missing.append(from_word.value)
    if v_to is None:
        missing.append(to_word.value)
    if v_apply is None:
        missing.append(apply_to.value)

    if missing:
        mo.stop(True, mo.md(f"❌ Words not found: {', '.join(missing)}"))

    direction = v_to - v_from
    result = v_apply + direction

    dir_exclude = {
        from_word.value,
        to_word.value,
        apply_to.value,
        from_word.value.lower(),
        to_word.value.lower(),
        apply_to.value.lower(),
    }
    dir_neighbors = nearest(result, top_k=int(dir_top_k.value), exclude=dir_exclude)

    dir_rows = [
        {"rank": i + 1, "word": w, "similarity": f"{s:.4f}"}
        for i, (w, s) in enumerate(dir_neighbors)
    ]

    mo.vstack(
        [
            mo.md(f"**Direction:** `{from_word.value}` → `{to_word.value}`"),
            mo.md(f"**Applied to:** `{apply_to.value}`"),
            mo.md("**Result:**"),
            mo.ui.table(dir_rows),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
    ---
    ## Word Similarity

    Find the nearest neighbors for a single word.
    """
    )
    return


@app.cell
def _(mo):
    query_word = mo.ui.text(value="queen", label="Word")
    sim_top_k = mo.ui.slider(value=15, start=5, stop=50, step=5, label="Top K")
    mo.hstack([query_word, sim_top_k], gap=2)
    return query_word, sim_top_k


@app.cell
def _(get_vec, mo, nearest, query_word, sim_top_k):
    qv = get_vec(query_word.value)
    if qv is None:
        mo.stop(True, mo.md(f"❌ Word not found: `{query_word.value}`"))

    sim_exclude = {query_word.value, query_word.value.lower()}
    sim_neighbors = nearest(qv, top_k=int(sim_top_k.value), exclude=sim_exclude)

    sim_rows = [
        {"rank": i + 1, "word": w, "similarity": f"{s:.4f}"}
        for i, (w, s) in enumerate(sim_neighbors)
    ]

    mo.vstack(
        [
            mo.md(f"**Nearest neighbors of `{query_word.value}`:**"),
            mo.ui.table(sim_rows),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
