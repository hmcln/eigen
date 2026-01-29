# notebooks/02_semantic_axes.py
# Run with: marimo edit notebooks/02_semantic_axes.py
#
# Define semantic axes from word pairs. Project the lexicon. See where meaning becomes geometry.

import marimo

__generated_with = "0.15.2"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import sqlite3
    import numpy as np
    import matplotlib.pyplot as plt
    return mo, np, plt, sqlite3


@app.cell
def _(mo):
    mo.md(
        """
    # Semantic Axes

    Define opposing concepts with anchor words. Project the entire lexicon onto these axes.

    **The question:** Do your intuitions about meaning carve the embedding space cleanly?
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
    _conn = sqlite3.connect(db_path.value)
    _cur = _conn.cursor()

    _cur.execute("SELECT dims FROM embeddings WHERE emb_id = ?", (emb_id.value,))
    _row = _cur.fetchone()
    if not _row:
        mo.stop(True, mo.md(f"❌ Embedding `{emb_id.value}` not found"))
    dims = _row[0]

    _cur.execute(
        """
        SELECT w.word, v.vec
        FROM vectors v
        JOIN words w ON w.word_id = v.word_id
        WHERE v.emb_id = ?
        """,
        (emb_id.value,),
    )
    _rows = _cur.fetchall()

    word2vec = {}
    all_words = []
    _vecs_list = []
    for _word, _blob in _rows:
        _vec = np.frombuffer(_blob, dtype=np.float32, count=dims).copy()
        word2vec[_word] = _vec
        all_words.append(_word)
        _vecs_list.append(_vec)

    all_vecs = np.vstack(_vecs_list)
    _norms = np.linalg.norm(all_vecs, axis=1, keepdims=True)
    all_vecs_norm = all_vecs / (_norms + 1e-9)

    def get_vec(word):
        _v = word2vec.get(word)
        if _v is None:
            _v = word2vec.get(word.lower())
        return _v

    def normalize(v):
        _n = np.linalg.norm(v)
        return v / _n if _n > 1e-9 else v

    mo.md(f"Loaded **{len(word2vec):,}** vectors ({dims}d)")
    return all_vecs_norm, all_words, get_vec, normalize


@app.cell
def _(mo):
    mo.md(
        """
    ---
    ## Define Axis 1

    Enter comma-separated words for each pole.

    **Examples:**
    - `man, boy, father` vs `woman, girl, mother` (gender)
    - `love, joy, peace` vs `hate, fear, anger` (valence)
    """
    )
    return


@app.cell
def _(mo):
    pole_a_input = mo.ui.text(
        value="abstract, theoretical, conceptual, idea",
        label="Pole A",
        full_width=True
    )
    pole_b_input = mo.ui.text(
        value="concrete, physical, tangible, object",
        label="Pole B",
        full_width=True
    )
    axis_name = mo.ui.text(value="abstract ↔ concrete", label="Axis name")
    mo.vstack([pole_a_input, pole_b_input, axis_name], gap=1)
    return axis_name, pole_a_input, pole_b_input


@app.cell
def _(axis_name, get_vec, mo, normalize, np, pole_a_input, pole_b_input):
    _pole_a_words = [_t.strip().lower() for _t in pole_a_input.value.split(",") if _t.strip()]
    _pole_b_words = [_t.strip().lower() for _t in pole_b_input.value.split(",") if _t.strip()]

    _pole_a_vecs = [get_vec(_w) for _w in _pole_a_words if get_vec(_w) is not None]
    _pole_b_vecs = [get_vec(_w) for _w in _pole_b_words if get_vec(_w) is not None]

    _missing_a = [_w for _w in _pole_a_words if get_vec(_w) is None]
    _missing_b = [_w for _w in _pole_b_words if get_vec(_w) is None]

    _warnings = []
    if _missing_a:
        _warnings.append(f"⚠️ Pole A missing: {', '.join(_missing_a)}")
    if _missing_b:
        _warnings.append(f"⚠️ Pole B missing: {', '.join(_missing_b)}")

    if len(_pole_a_vecs) == 0 or len(_pole_b_vecs) == 0:
        mo.stop(True, mo.md("❌ Need at least one valid word in each pole"))

    _centroid_a = np.mean(_pole_a_vecs, axis=0)
    _centroid_b = np.mean(_pole_b_vecs, axis=0)

    axis1_vec = normalize(_centroid_b - _centroid_a)
    pole_a_words = _pole_a_words
    pole_b_words = _pole_b_words

    _summary = f"**{axis_name.value}**\n\n"
    _summary += f"- Pole A ({len(_pole_a_vecs)} words): {', '.join(_pole_a_words)}\n"
    _summary += f"- Pole B ({len(_pole_b_vecs)} words): {', '.join(_pole_b_words)}\n"
    if _warnings:
        _summary += "\n" + "\n".join(_warnings)

    mo.md(_summary)
    return axis1_vec, pole_a_words, pole_b_words


@app.cell
def _(all_vecs_norm, all_words, axis1_vec, mo, pole_a_words, pole_b_words):
    projections = all_vecs_norm @ axis1_vec

    _anchor_set = set(pole_a_words + pole_b_words)
    _word_proj = [(all_words[_i], projections[_i]) for _i in range(len(all_words)) if all_words[_i].lower() not in _anchor_set]
    _word_proj.sort(key=lambda _x: _x[1])

    _pole_a_extreme = _word_proj[:25]
    _pole_b_extreme = _word_proj[-25:][::-1]

    mo.hstack([
        mo.vstack([
            mo.md("### ← Pole A extremes"),
            mo.ui.table([
                {"rank": _i+1, "word": _wp[0], "projection": f"{_wp[1]:.4f}"}
                for _i, _wp in enumerate(_pole_a_extreme)
            ])
        ]),
        mo.vstack([
            mo.md("### Pole B extremes →"),
            mo.ui.table([
                {"rank": _i+1, "word": _wp[0], "projection": f"{_wp[1]:.4f}"}
                for _i, _wp in enumerate(_pole_b_extreme)
            ])
        ])
    ], gap=4)
    return (projections,)


@app.cell
def _(axis_name, np, plt, projections):
    _fig, _ax = plt.subplots(figsize=(12, 4))

    _ax.hist(projections, bins=100, alpha=0.7, color="#4a90d9", edgecolor="none")
    _ax.axvline(0, color="#e74c3c", linestyle="--", linewidth=1.5, label="Origin")
    _ax.axvline(np.mean(projections), color="#2ecc71", linestyle="-", linewidth=1.5, label=f"Mean: {np.mean(projections):.3f}")

    _ax.set_xlabel(axis_name.value, fontsize=12)
    _ax.set_ylabel("Word count", fontsize=12)
    _ax.set_title(f"Lexicon projection onto: {axis_name.value}", fontsize=14)
    _ax.legend()
    _ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""---\n## The Ambivalent Middle\n\nWords near zero — they refuse to choose.""")
    return


@app.cell
def _(all_vecs_norm, all_words, axis1_vec, mo, pole_a_words, pole_b_words):
    _proj = all_vecs_norm @ axis1_vec
    _anchor_set = set(pole_a_words + pole_b_words)
    _filtered = [(_w, _proj[_i]) for _i, _w in enumerate(all_words) if _w.lower() not in _anchor_set]
    _middle = sorted(_filtered, key=lambda _x: abs(_x[1]))[:50]

    mo.ui.table([
        {"word": _m[0], "projection": f"{_m[1]:.4f}", "ambivalence": f"{abs(_m[1]):.4f}"}
        for _m in _middle
    ])
    return


@app.cell
def _(mo):
    mo.md("""---\n## Query a Word""")
    return


@app.cell
def _(mo):
    query_word = mo.ui.text(value="democracy", label="Word to query")
    query_word
    return (query_word,)


@app.cell
def _(
    axis1_vec,
    axis_name,
    get_vec,
    mo,
    normalize,
    np,
    projections,
    query_word,
):
    _qword = query_word.value.strip().lower()
    _qvec = get_vec(_qword)

    if _qvec is None:
        mo.stop(True, mo.md(f"❌ Word not found: `{_qword}`"))

    _qproj = float(np.dot(normalize(_qvec), axis1_vec))
    _percentile = float(np.mean(projections <= _qproj) * 100)

    mo.md(
        f"""
        **`{_qword}`** on axis **{axis_name.value}**:

        - Projection: **{_qproj:.4f}**
        - Percentile: **{_percentile:.1f}%**
        """
    )
    return


@app.cell
def _(mo):
    mo.md("""---\n## Two-Axis Projection (2D)\n\nDefine a second axis.""")
    return


@app.cell
def _(mo):
    pole_c_input = mo.ui.text(value="good, virtue, moral", label="Axis 2 - Pole A", full_width=True)
    pole_d_input = mo.ui.text(value="evil, vice, immoral", label="Axis 2 - Pole B", full_width=True)
    axis2_name = mo.ui.text(value="good ↔ evil", label="Axis 2 name")
    mo.vstack([pole_c_input, pole_d_input, axis2_name], gap=1)
    return axis2_name, pole_c_input, pole_d_input


@app.cell
def _(get_vec, mo, normalize, np, pole_c_input, pole_d_input):
    _pole_c_words = [_t.strip().lower() for _t in pole_c_input.value.split(",") if _t.strip()]
    _pole_d_words = [_t.strip().lower() for _t in pole_d_input.value.split(",") if _t.strip()]

    _pole_c_vecs = [get_vec(_w) for _w in _pole_c_words if get_vec(_w) is not None]
    _pole_d_vecs = [get_vec(_w) for _w in _pole_d_words if get_vec(_w) is not None]

    if len(_pole_c_vecs) == 0 or len(_pole_d_vecs) == 0:
        mo.stop(True, mo.md("❌ Need valid words for axis 2"))

    _centroid_c = np.mean(_pole_c_vecs, axis=0)
    _centroid_d = np.mean(_pole_d_vecs, axis=0)
    axis2_vec = normalize(_centroid_d - _centroid_c)
    pole_c_words = _pole_c_words
    pole_d_words = _pole_d_words

    return axis2_vec, pole_c_words, pole_d_words


@app.cell
def _(mo):
    sample_2d = mo.ui.slider(value=5000, start=1000, stop=20000, step=1000, label="Sample size")
    sample_2d
    return (sample_2d,)


@app.cell
def _(
    all_vecs_norm,
    all_words,
    axis1_vec,
    axis2_name,
    axis2_vec,
    axis_name,
    np,
    plt,
    pole_a_words,
    pole_b_words,
    pole_c_words,
    pole_d_words,
    sample_2d,
):
    _proj1 = all_vecs_norm @ axis1_vec
    _proj2 = all_vecs_norm @ axis2_vec

    _n = min(int(sample_2d.value), len(all_words))
    _rng = np.random.default_rng(42)
    _idx = _rng.choice(len(all_words), size=_n, replace=False)

    _fig, _ax = plt.subplots(figsize=(10, 10))
    _ax.scatter(_proj1[_idx], _proj2[_idx], s=3, alpha=0.3, c="#4a90d9")

    _anchors = set(pole_a_words + pole_b_words + pole_c_words + pole_d_words)
    for _i, _word in enumerate(all_words):
        if _word.lower() in _anchors:
            _ax.scatter(_proj1[_i], _proj2[_i], s=80, c="#e74c3c", zorder=10)
            _ax.annotate(_word, (_proj1[_i], _proj2[_i]), fontsize=9, fontweight="bold")

    _ax.axhline(0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
    _ax.axvline(0, color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
    _ax.set_xlabel(axis_name.value)
    _ax.set_ylabel(axis2_name.value)
    _ax.set_title(f"2D Semantic Space: {_n:,} words")
    _ax.grid(True, alpha=0.2)

    plt.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""---\n## Three-Axis Projection (3D)\n\nDefine a third axis.""")
    return


@app.cell
def _(mo):
    pole_e_input = mo.ui.text(value="ancient, old, historical", label="Axis 3 - Pole A", full_width=True)
    pole_f_input = mo.ui.text(value="modern, new, contemporary", label="Axis 3 - Pole B", full_width=True)
    axis3_name = mo.ui.text(value="ancient ↔ modern", label="Axis 3 name")
    mo.vstack([pole_e_input, pole_f_input, axis3_name], gap=1)
    return axis3_name, pole_e_input, pole_f_input


@app.cell
def _(get_vec, mo, normalize, np, pole_e_input, pole_f_input):
    _pole_e_words = [_t.strip().lower() for _t in pole_e_input.value.split(",") if _t.strip()]
    _pole_f_words = [_t.strip().lower() for _t in pole_f_input.value.split(",") if _t.strip()]

    _pole_e_vecs = [get_vec(_w) for _w in _pole_e_words if get_vec(_w) is not None]
    _pole_f_vecs = [get_vec(_w) for _w in _pole_f_words if get_vec(_w) is not None]

    if len(_pole_e_vecs) == 0 or len(_pole_f_vecs) == 0:
        mo.stop(True, mo.md("❌ Need valid words for axis 3"))

    _centroid_e = np.mean(_pole_e_vecs, axis=0)
    _centroid_f = np.mean(_pole_f_vecs, axis=0)
    axis3_vec = normalize(_centroid_f - _centroid_e)
    pole_e_words = _pole_e_words
    pole_f_words = _pole_f_words

    return axis3_vec, pole_e_words, pole_f_words


@app.cell
def _(mo):
    sample_3d = mo.ui.slider(value=3000, start=500, stop=10000, step=500, label="Sample size")
    sample_3d
    return (sample_3d,)


@app.cell
def _(
    all_vecs_norm,
    all_words,
    axis1_vec,
    axis2_name,
    axis2_vec,
    axis3_name,
    axis3_vec,
    axis_name,
    np,
    plt,
    pole_a_words,
    pole_b_words,
    pole_c_words,
    pole_d_words,
    pole_e_words,
    pole_f_words,
    sample_3d,
):
    _p1 = all_vecs_norm @ axis1_vec
    _p2 = all_vecs_norm @ axis2_vec
    _p3 = all_vecs_norm @ axis3_vec

    _n = min(int(sample_3d.value), len(all_words))
    _rng = np.random.default_rng(42)
    _idx = _rng.choice(len(all_words), size=_n, replace=False)

    _fig = plt.figure(figsize=(12, 10))
    _ax = _fig.add_subplot(111, projection='3d')

    _ax.scatter(_p1[_idx], _p2[_idx], _p3[_idx], s=2, alpha=0.25, c="#4a90d9")

    _anchors = set(pole_a_words + pole_b_words + pole_c_words + pole_d_words + pole_e_words + pole_f_words)
    for _i, _word in enumerate(all_words):
        if _word.lower() in _anchors:
            _ax.scatter(_p1[_i], _p2[_i], _p3[_i], s=60, c="#e74c3c", zorder=10)
            _ax.text(_p1[_i], _p2[_i], _p3[_i], _word, fontsize=8)

    _ax.set_xlabel(axis_name.value)
    _ax.set_ylabel(axis2_name.value)
    _ax.set_zlabel(axis3_name.value)
    _ax.set_title(f"3D Semantic Space: {_n:,} words")

    _fig
    return


if __name__ == "__main__":
    app.run()
