import io
import os
import time

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

CSV_DEFAULT = "tictactoe_games.csv"
CELLS = ["TL", "TM", "TR", "ML", "MM", "MR", "BL", "BM", "BR"]
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
LABEL = {"Kosong": "b", "X": "X", "O": "O"}
KELAS = ["O", "Seri", "X"]
WARNA = {"X": "#dc2626", "O": "#0f766e", "Seri": "#475569"}
NAMA_KOTAK = {"TL": "kiri-atas", "TM": "tengah-atas", "TR": "kanan-atas", "ML": "kiri-tengah", "MM": "tengah",
              "MR": "kanan-tengah", "BL": "kiri-bawah", "BM": "tengah-bawah", "BR": "kanan-bawah"}
CONTOH = {
    "(pilih contoh)": None,
    "X menang diagonal": ["X", "O", "O", "O", "X", "b", "b", "b", "X"],
    "O menang kolom tengah": ["X", "O", "X", "b", "O", "b", "X", "O", "b"],
    "Seri (papan penuh)": ["X", "O", "X", "X", "O", "O", "O", "X", "X"],
    "Kosongkan papan": ["b"] * 9,
}

st.set_page_config(page_title="Tic-Tac-Toe: Decision Tree vs Random Forest", layout="wide")


# ---------------------------------------------------------------- data & model
def onehot(board: pd.DataFrame) -> pd.DataFrame:
    """Papan (kolom TL..BR berisi X/O/b) -> 27 kolom 0/1 (TL_O, TL_X, TL_b, ...), urutan sama dengan pd.get_dummies di notebook."""
    return pd.DataFrame({f"{c}_{v}": (board[c] == v).astype(int) for c in CELLS for v in "OXb"})


@st.cache_data(show_spinner="Membaca dataset...")
def load_data(raw: bytes | None):
    df = pd.read_csv(io.BytesIO(raw) if raw else CSV_DEFAULT)
    cols = [f"Move {i}-{'X' if i % 2 else 'O'} (Row-Col)" for i in range(1, 10)]
    board = np.full((len(df), 9), "b", dtype="<U1")
    for i, col in enumerate(cols):
        s = df[col]
        mask = (s != "---").values
        s2 = s.where(mask, "0-0")
        r = s2.str[0].astype(int).values
        c = s2.str[2].astype(int).values
        idx = np.where(mask)[0]
        board[idx, r[mask] * 3 + c[mask]] = "X" if i % 2 == 0 else "O"
    X = pd.DataFrame(board, columns=CELLS)
    y = df["Winner"].replace({"-": "Seri"})
    return X, y


@st.cache_resource(show_spinner="Melatih Decision Tree dan Random Forest...")
def train(raw: bytes | None):
    X, y = load_data(raw)
    Xe = onehot(X)
    X_tr, X_te, y_tr, y_te = train_test_split(Xe, y, test_size=0.20, random_state=42, stratify=y)

    dt = DecisionTreeClassifier(random_state=42)
    t0 = time.time(); dt.fit(X_tr, y_tr); t_dt = time.time() - t0
    rf = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1)
    t0 = time.time(); rf.fit(X_tr, y_tr); t_rf = time.time() - t0

    rows, rep, cm = [], {}, {}
    for nama, m, t, depth, leaves in [
        ("Decision Tree", dt, t_dt, dt.get_depth(), dt.get_n_leaves()),
        ("Random Forest (20 pohon)", rf, t_rf,
         max(e.get_depth() for e in rf.estimators_), sum(e.get_n_leaves() for e in rf.estimators_)),
    ]:
        p = m.predict(X_te)
        k = "dt" if nama == "Decision Tree" else "rf"
        rep[k] = pd.DataFrame(classification_report(y_te, p, output_dict=True, digits=4)).T.round(4)
        cm[k] = confusion_matrix(y_te, p, labels=KELAS)
        rows.append({
            "Model": nama,
            "Akurasi uji (%)": round(accuracy_score(y_te, p) * 100, 2),
            "F1 macro": round(f1_score(y_te, p, average="macro"), 4),
            "Salah prediksi": int((p != y_te.values).sum()),
            "Waktu latih (detik)": round(t, 2),
            "Kedalaman": depth,
            "Total daun": leaves,
        })
    return {
        "dt": dt, "rf": rf, "cols": list(Xe.columns), "tabel": pd.DataFrame(rows).set_index("Model"),
        "imp_dt": pd.Series(dt.feature_importances_, index=Xe.columns).sort_values(ascending=False),
        "imp_rf": pd.Series(rf.feature_importances_, index=Xe.columns).sort_values(ascending=False),
        "rep": rep, "cm": cm, "X_tr": X_tr, "y_tr": y_tr, "X_te": X_te, "y_te": y_te,
        "n": len(X), "n_unik": X.drop_duplicates().shape[0], "n_uji": len(X_te),
    }


def uji_papan_baru(raw: bytes | None, n_split: int):
    """Akurasi pada papan yang tidak pernah muncul di data latih (satu papan = satu grup)."""
    X, y = load_data(raw)
    Xe = onehot(X)
    grup = X.apply(lambda r: "".join(r), axis=1)
    hasil = []
    for seed in range(n_split):
        tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=seed).split(Xe, y, groups=grup))
        d = DecisionTreeClassifier(random_state=42).fit(Xe.iloc[tr], y.iloc[tr])
        r = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=-1).fit(Xe.iloc[tr], y.iloc[tr])
        hasil.append({"split": seed,
                      "Decision Tree (%)": d.score(Xe.iloc[te], y.iloc[te]) * 100,
                      "Random Forest (%)": r.score(Xe.iloc[te], y.iloc[te]) * 100})
    return pd.DataFrame(hasil).set_index("split")


@st.cache_data(show_spinner=False)
def kurva_kedalaman(raw: bytes | None):
    """Akurasi latih vs akurasi papan baru untuk Decision Tree dengan batas kedalaman 1..16."""
    X, y = load_data(raw)
    Xe = onehot(X)
    grup = X.apply(lambda r: "".join(r), axis=1)
    tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=0).split(Xe, y, groups=grup))
    hasil = []
    for d in range(1, 17):
        m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(Xe.iloc[tr], y.iloc[tr])
        hasil.append({"kedalaman": d, "Akurasi latih (%)": m.score(Xe.iloc[tr], y.iloc[tr]) * 100,
                      "Akurasi papan baru (%)": m.score(Xe.iloc[te], y.iloc[te]) * 100})
    return pd.DataFrame(hasil).set_index("kedalaman")


# --------------------------------------------------------------------- papan
def aturan(papan: list[str]):
    """Hasil menurut aturan permainan: 'X', 'O', 'Seri', atau None (belum selesai)."""
    for p in "XO":
        if any(all(papan[i] == p for i in l) for l in LINES):
            return p
    return "Seri" if "b" not in papan else None


def prediksi(model, cols, papan):
    x = onehot(pd.DataFrame([papan], columns=CELLS)).reindex(columns=cols, fill_value=0)
    return model.predict(x)[0], dict(zip(model.classes_, model.predict_proba(x)[0]))


def vektor(cols, papan):
    return onehot(pd.DataFrame([papan], columns=CELLS)).reindex(columns=cols, fill_value=0)


def jalur_dt(model, cols, papan):
    """Pertanyaan yang dilewati Decision Tree untuk satu papan, dan kelas + jumlah data di daun."""
    x = vektor(cols, papan)
    t = model.tree_
    langkah = []
    for n in model.decision_path(x).indices:
        if t.children_left[n] == -1:
            return langkah, model.classes_[t.value[n][0].argmax()], int(t.n_node_samples[n])
        cell, v = cols[t.feature[n]].split("_")
        isi = {"X": "X", "O": "O", "b": "kosong"}[v]
        langkah.append((NAMA_KOTAK[cell], isi, bool(x.iloc[0, t.feature[n]] == 1)))


def suara_rf(model, cols, papan):
    """Prediksi tiap pohon di Random Forest (voting)."""
    x = vektor(cols, papan).values
    v = pd.Series([model.classes_[int(e.predict(x)[0])] for e in model.estimators_])
    return v.value_counts().reindex(KELAS, fill_value=0)


def kartu(judul, nilai, warna="#0f172a", sub=""):
    return (f"<div class='card'><small>{judul}</small><div class='val' style='color:{warna}'>{nilai}</div>"
            f"<span class='sub'>{sub}</span></div>")


def papan_html(papan):
    sel = "".join(f"<div class='cell {p}'>{'' if p == 'b' else p}</div>" for p in papan)
    return f"<div class='board'>{sel}</div>"


def fig_cm(cm, judul):
    f, a = plt.subplots(figsize=(4, 3.4))
    a.imshow(cm, cmap="Greens")
    a.set_xticks(range(3), KELAS); a.set_yticks(range(3), KELAS)
    a.set_xlabel("Prediksi"); a.set_ylabel("Asli"); a.set_title(judul, fontweight="bold")
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="#0f172a" if cm[i, j] < cm.max() * .6 else "#fff")
    f.tight_layout()
    return f


def muat_contoh():
    papan = CONTOH[st.session_state["contoh"]]
    if papan:
        inv = {v: k for k, v in LABEL.items()}
        for i, v in enumerate(papan):
            st.session_state[f"kotak{i}"] = inv[v]


# ------------------------------------------------------------------------- UI
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1200px; }
.hero { background: linear-gradient(135deg,#0f172a 0%,#0f766e 100%); color:#fff; padding:1.6rem 2rem;
        border-radius:18px; margin-bottom:1.2rem; }
.hero h1 { margin:0; font-size:1.9rem; font-weight:800; color:#fff; padding:0; }
.hero p { margin:.35rem 0 0; opacity:.85; }
.card { border:1px solid #e2e8f0; border-radius:14px; padding:.9rem 1.2rem; background:#fff;
        box-shadow:0 1px 3px rgba(15,23,42,.06); }
.card small { color:#64748b; text-transform:uppercase; letter-spacing:.06em; font-weight:600; font-size:.7rem; }
.card .val { font-size:2.1rem; font-weight:800; line-height:1.2; }
.card .sub { color:#64748b; font-size:.78rem; }
.board { display:grid; grid-template-columns:repeat(3,64px); gap:6px; margin:.4rem 0 .8rem; }
.cell { height:64px; border-radius:12px; display:flex; align-items:center; justify-content:center;
        font-size:1.8rem; font-weight:800; background:#e2e8f0; }
.cell.X { background:#fee2e2; color:#dc2626; } .cell.O { background:#ccfbf1; color:#0f766e; }
.langkah { border-left:3px solid #0f766e; padding:.35rem .8rem; margin:.25rem 0; background:#fff; color:#0f172a;
           border-radius:0 8px 8px 0; font-size:.95rem; }
.langkah b { color:#0f766e; }
/* grafik suara Random Forest: tinggi disamakan dengan daftar pertanyaan di kiri */
.st-key-rfchart { margin-top:.2rem; }
.stTabs [data-baseweb="tab"] { font-weight:600; }
</style>""", unsafe_allow_html=True)

st.markdown("<div class='hero'><h1>Tic-Tac-Toe: Decision Tree vs Random Forest</h1>"
            "<p>Memprediksi pemenang (X, O, atau seri) dari papan akhir permainan, lalu membandingkan dua model.</p></div>",
            unsafe_allow_html=True)

with st.sidebar:
    st.header("Dataset")
    up = st.file_uploader("Upload tictactoe_games.csv", type="csv")
    raw = up.getvalue() if up else None
    if raw is None and not os.path.exists(CSV_DEFAULT):
        st.warning(f"Letakkan `{CSV_DEFAULT}` di folder yang sama dengan app.py, atau upload di sini.")
        st.stop()

M = train(raw)
with st.sidebar:
    st.caption(f"{M['n']:,} game, {M['n_unik']} papan akhir unik, {len(M['cols'])} fitur. "
               f"Split acak 80/20: {len(M['X_tr']):,} latih, {M['n_uji']:,} uji.")
    st.markdown("**Kode warna**  \n:red[X] &nbsp; :green[O] &nbsp; :gray[Seri]")

tab_pred, tab_cara, tab_banding, tab_eks = st.tabs(["Prediksi papan", "Cara kerja", "Perbandingan", "Eksperimen"])

# ------------------------------------------------------------------ PREDIKSI
with tab_pred:
    st.selectbox("Muat contoh papan", list(CONTOH), key="contoh", on_change=muat_contoh)
    kiri, kanan = st.columns([1, 1.5], gap="large")
    papan = []
    with kiri:
        for r in range(3):
            cols = st.columns(3)
            for c in range(3):
                i = r * 3 + c
                papan.append(LABEL[cols[c].selectbox(CELLS[i], list(LABEL), key=f"kotak{i}")])
        st.markdown(papan_html(papan), unsafe_allow_html=True)

    n_x, n_o = papan.count("X"), papan.count("O")
    nyata = aturan(papan)
    hasil_dt, _ = prediksi(M["dt"], M["cols"], papan)
    hasil_rf, prob_rf = prediksi(M["rf"], M["cols"], papan)
    with kanan:
        if not (n_x == n_o or n_x == n_o + 1):
            st.warning(f"Jumlah X ({n_x}) dan O ({n_o}) tidak wajar: X jalan duluan, jadi X = O atau X = O + 1.")
        if all(any(all(papan[i] == p for i in l) for l in LINES) for p in "XO"):
            st.warning("X dan O sama-sama punya tiga sejajar: papan ini tidak mungkin terjadi.")
        if nyata is None:
            st.info("Papan belum selesai. Model dilatih hanya dari papan akhir, jadi hasilnya sekadar tebakan.")
        a, b, c = st.columns(3)
        a.markdown(kartu("Decision Tree", hasil_dt, WARNA[hasil_dt]), unsafe_allow_html=True)
        b.markdown(kartu("Random Forest", hasil_rf, WARNA[hasil_rf]), unsafe_allow_html=True)
        c.markdown(kartu("Menurut aturan", nyata or "-", WARNA.get(nyata, "#94a3b8"), "kebenaran sebenarnya"),
                   unsafe_allow_html=True)
        if nyata and (hasil_dt != nyata or hasil_rf != nyata):
            st.error("Ada model yang berbeda dari aturan permainan pada papan ini.")

    st.subheader("Kenapa hasilnya begitu?")
    k1, k2 = st.columns(2, gap="large")
    with k1:
        st.markdown("**Decision Tree: pertanyaan yang dilewati**")
        langkah, kelas, n_daun = jalur_dt(M["dt"], M["cols"], papan)
        for i, (nama, isi, ya) in enumerate(langkah, 1):
            st.markdown(f"<div class='langkah'>{i}. Kotak <b>{nama}</b> berisi {isi}? &rarr; <b>{'Ya' if ya else 'Tidak'}</b></div>",
                        unsafe_allow_html=True)
        st.caption(f"Berhenti di daun: {kelas} ({n_daun:,} game latih berakhir di sini). {len(langkah)} pertanyaan.")
    with k2:
        st.markdown("**Random Forest: suara 20 pohon**")
        suara = suara_rf(M["rf"], M["cols"], papan)
        with st.container(key="rfchart"):
            df_suara = pd.DataFrame({"Kelas": suara.index, "Pohon": suara.values})
            grafik = (alt.Chart(df_suara)
                      .mark_bar(size=48, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                      .encode(x=alt.X("Kelas:N", sort=KELAS, axis=alt.Axis(labelAngle=0, title=None)),
                              y=alt.Y("Pohon:Q", axis=alt.Axis(title=None, tickMinStep=1), scale=alt.Scale(domain=[0, 20])),
                              color=alt.Color("Kelas:N", legend=None,
                                              scale=alt.Scale(domain=KELAS, range=[WARNA[k] for k in KELAS])),
                              tooltip=["Kelas", "Pohon"])
                      .properties(height=150))
            st.altair_chart(grafik, use_container_width=True)
        st.caption(f"Pemenang suara: {suara.idxmax()} ({suara.max()} dari {suara.sum()} pohon). "
                   "Makin bulat suaranya, makin yakin; suara terpecah berarti papan ini membingungkan model.")

# ---------------------------------------------------------------- CARA KERJA
with tab_cara:
    d1, d2 = st.columns(2, gap="large")
    with d1:
        st.subheader("Decision Tree")
        st.markdown("""
Satu pohon berisi **pertanyaan ya/tidak berurutan**, misalnya "apakah kotak tengah berisi X?". Di setiap node, pohon memilih
pertanyaan yang paling memisahkan kelas (diukur dengan **gini impurity**: 0 = node murni satu kelas), lalu mengulang sampai
tiap daun murni. Prediksi = ikuti jalur pertanyaan dari akar sampai daun.

**Kelebihan:** mudah dibaca dan digambar, cepat dilatih, tidak butuh normalisasi data.
**Kekurangan:** tanpa batas kedalaman ia *menghafal* data latih (overfitting) sehingga rapuh pada papan baru.
**Di proyek ini:** `DecisionTreeClassifier(random_state=42)`, tanpa batas kedalaman, jadi tumbuh sampai kedalaman 15.
""")
    with d2:
        st.subheader("Random Forest")
        st.markdown("""
Kumpulan **banyak pohon** yang dilatih pada **sampel acak data** (bootstrap) dan hanya melihat **subset fitur acak** di tiap
pertanyaan. Prediksi akhirnya adalah **voting** semua pohon. Karena tiap pohon salah di tempat yang berbeda, kesalahannya
saling meredam (teknik *bagging*).

**Kelebihan:** lebih stabil dan biasanya lebih akurat pada data baru, tahan overfitting.
**Kekurangan:** lebih lambat, sulit dibaca (20 pohon sekaligus), hanya bisa dijelaskan lewat feature importance.
**Di proyek ini:** `RandomForestClassifier(n_estimators=20, random_state=42)`.
""")
    st.subheader("Gambar pohon")
    dalam = st.slider("Kedalaman pohon yang digambar", 2, 4, 3)
    ilus = DecisionTreeClassifier(max_depth=dalam, random_state=42).fit(M["X_tr"], M["y_tr"])
    fig, ax = plt.subplots(figsize=(8 + 5 * dalam, 3 + 2.2 * dalam))
    plot_tree(ilus, feature_names=M["cols"], class_names=list(ilus.classes_), filled=True, rounded=True, fontsize=9, ax=ax)
    st.pyplot(fig)
    st.caption(f"Akurasi pohon kedalaman {dalam} pada data uji: {ilus.score(M['X_te'], M['y_te']) * 100:.2f}%. "
               "Cabang kiri = Ya (kotak itu berisi ...), kanan = Tidak. `value` = [O, Seri, X]. "
               "Pohon dangkal ini tidak pernah memprediksi Seri; pohon penuh butuh kedalaman 15.")
    with st.expander("Glosarium singkat"):
        st.markdown("""
- **One-hot encoding:** tiap kotak (X/O/kosong) diubah jadi 3 kolom 0/1, total 27 fitur (`MM_X` = kotak tengah berisi X).
- **Stratified split:** pembagian 80/20 dengan proporsi X/O/Seri yang sama di data latih dan uji.
- **F1 macro:** rata-rata F1 ketiga kelas tanpa memedulikan jumlah datanya; 1,0 = sempurna.
- **Feature importance:** seberapa besar sebuah fitur mengurangi ketidakmurnian di pohon.
- **Overfitting:** model bagus di data latih tapi jelek di data baru karena menghafal.
- **GroupShuffleSplit:** pembagian per kelompok; di sini satu papan akhir = satu grup, jadi papan uji tidak pernah dilihat saat latih.
""")

# ---------------------------------------------------------------- PERBANDINGAN
with tab_banding:
    st.subheader("Split acak 80/20")
    st.dataframe(M["tabel"], use_container_width=True)
    st.caption("Keduanya bisa 100% karena papan di data uji hampir pasti sudah ada di data latih "
               f"(hanya {M['n_unik']} papan akhir unik dari {M['n']:,} game). Lihat tab Eksperimen untuk papan yang benar-benar baru.")
    c1, c2 = st.columns(2)
    c1.pyplot(fig_cm(M["cm"]["dt"], "Decision Tree"))
    c2.pyplot(fig_cm(M["cm"]["rf"], "Random Forest"))
    with st.expander("Classification report per kelas"):
        r1, r2 = st.columns(2)
        r1.markdown("**Decision Tree**"); r1.dataframe(M["rep"]["dt"])
        r2.markdown("**Random Forest**"); r2.dataframe(M["rep"]["rf"])
    st.subheader("Feature importance (10 teratas)")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    M["imp_dt"].head(10).sort_values().plot(kind="barh", ax=ax[0], title="Decision Tree", color="#0f766e")
    M["imp_rf"].head(10).sort_values().plot(kind="barh", ax=ax[1], title="Random Forest", color="#0f766e")
    for a in ax:  # tulis nilai importance di ujung tiap batang
        for wadah in a.containers:
            a.bar_label(wadah, fmt="%.6f", padding=4, fontsize=8)
        a.set_xlim(0, max(M["imp_dt"].max(), M["imp_rf"].max()) * 1.25)
    plt.tight_layout()
    st.pyplot(fig)

# ------------------------------------------------------------------ EKSPERIMEN
with tab_eks:
    st.subheader("Uji papan baru")
    st.write("Satu papan akhir = satu grup, jadi papan di data uji tidak pernah muncul di data latih. "
             "Hasil satu split sangat bergantung pada papan yang kebetulan terpilih, karena itu diulang beberapa kali.")
    n_split = st.slider("Jumlah split", 3, 10, 5)
    if st.button("Jalankan uji papan baru"):
        with st.spinner(f"Melatih {2 * n_split} model..."):
            st.session_state["baru"] = uji_papan_baru(raw, n_split)
    if "baru" in st.session_state:
        d = st.session_state["baru"]
        st.dataframe(d.round(2), use_container_width=True)
        st.dataframe(d.agg(["mean", "std", "min", "max"]).round(2).T, use_container_width=True)
        st.line_chart(d, color=["#dc2626", "#0f766e"])

    st.subheader("Kedalaman pohon vs overfitting")
    st.write("Decision Tree dilatih dengan batas kedalaman 1 sampai 16. Jarak antara garis latih dan garis papan baru "
             "menunjukkan seberapa jauh model menghafal.")
    if st.button("Jalankan kurva kedalaman"):
        with st.spinner("Melatih 16 pohon..."):
            st.session_state["kurva"] = kurva_kedalaman(raw)
    if "kurva" in st.session_state:
        st.line_chart(st.session_state["kurva"], color=["#dc2626", "#0f766e"])
        st.caption("Pada kedalaman kecil, akurasi uji bisa lebih tinggi dari latih karena komposisi kelas di papan uji "
                   "kebetulan berbeda. Yang penting adalah tren di kedalaman besar: akurasi latih naik ke 100% "
                   "sementara akurasi papan baru berhenti naik atau turun.")
