"""
Tes Akhir Semester - Aplikasi Streamlit
Isi: Regresi Linear, Klasifikasi, Clustering,
     Tambah Dataset ke MongoDB + Retraining,
     Komentar Publik (tampil + simpan ke MongoDB).
"""
import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from pymongo import MongoClient
from sklearn.cluster import KMeans
from sklearn.datasets import load_diabetes, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Tes Akhir Semester - Machine Learning", page_icon="📊", layout="wide")

DB_NAME = "tes_akhir_semester"

# Anggota kelompok. Tambahkan anggota baru dengan menyalin satu baris {...} di bawah.
ANGGOTA = [
    {"nama": "Fellisca Novelia", "nim": "672023132", "github": "672023132"},
    {"nama": "Giovani Andy Prima", "nim": "672023100", "github": "672023100-boop"},
]


def anggota_markdown() -> str:
    """Daftar anggota dalam format markdown (dipakai di Beranda dan sidebar)."""
    return "\n".join(
        f"- **{a['nama']}** ({a['nim']}) - [GitHub: {a['github']}](https://github.com/{a['github']})"
        for a in ANGGOTA
    )

# ----------------------------------------------------------------------------
# MongoDB
# ----------------------------------------------------------------------------


def _get_uri():
    try:
        return st.secrets["MONGODB_URI"]
    except Exception:
        return os.getenv("MONGODB_URI")


@st.cache_resource(show_spinner=False)
def _connect(uri: str):
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")  # gagal -> exception (tidak di-cache)
    return client


def get_db():
    """Mengembalikan database MongoDB, atau None bila belum dikonfigurasi / gagal."""
    uri = _get_uri()
    if not uri:
        return None
    try:
        return _connect(uri)[DB_NAME]
    except Exception as e:  # noqa: BLE001
        st.session_state["mongo_error"] = str(e)
        return None


def require_db():
    db = get_db()
    if db is None:
        st.error("MongoDB belum terhubung.")
        err = st.session_state.get("mongo_error")
        if err:
            st.code(err)
        st.info(
            "Isi `MONGODB_URI` pada `.streamlit/secrets.toml` (lokal) atau pada menu "
            "**Secrets** di Streamlit Community Cloud. Contoh:\n\n"
            '```toml\nMONGODB_URI = "mongodb+srv://USER:PASSWORD@cluster0.xxxxx.mongodb.net/"\n```'
        )
    return db


# ----------------------------------------------------------------------------
# Data bawaan sklearn
# ----------------------------------------------------------------------------


@st.cache_data
def load_sk(name: str):
    loaders = {"Diabetes": load_diabetes, "Iris": load_iris, "Wine": load_wine}
    d = loaders[name](as_frame=True)
    names = list(getattr(d, "target_names", [])) if name != "Diabetes" else []
    return d.data.copy(), d.target.copy(), names


def feature_inputs(X: pd.DataFrame, key: str, cols_per_row: int = 3):
    """Form input angka untuk setiap fitur; default = rata-rata."""
    values = {}
    cols = st.columns(cols_per_row)
    for i, c in enumerate(X.columns):
        with cols[i % cols_per_row]:
            values[c] = st.number_input(
                c, value=float(X[c].mean()), format="%.4f", key=f"{key}_{c}"
            )
    return pd.DataFrame([values])


# ----------------------------------------------------------------------------
# Halaman
# ----------------------------------------------------------------------------


def page_home():
    st.title("📊 Tes Akhir Semester")
    st.write(
        "Aplikasi Streamlit untuk Machine Learning: **Regresi Linear**, **Klasifikasi**, "
        "**Clustering**, **penambahan dataset ke MongoDB + retraining**, dan "
        "**komentar publik** yang disimpan di MongoDB."
    )
    st.markdown(
        "- **Regresi Linear** - dataset Diabetes (sklearn)\n"
        "- **Klasifikasi** - dataset Iris / Wine (sklearn)\n"
        "- **Clustering** - K-Means pada Iris / Wine\n"
        "- **Dataset & Retraining** - unggah CSV, simpan ke MongoDB, latih ulang model\n"
        "- **Komentar** - isian publik, ditampilkan dan disimpan ke MongoDB"
    )
    st.subheader("👥 Anggota Kelompok")
    st.markdown(anggota_markdown())
    db = get_db()
    if db is not None:
        st.success("MongoDB terhubung.")
    else:
        st.warning("MongoDB belum terhubung (halaman Dataset & Komentar membutuhkannya).")


def page_regression():
    st.header("Regresi Linear")
    X, y, _ = load_sk("Diabetes")
    st.caption("Dataset: Diabetes (sklearn) - target: progres penyakit satu tahun kemudian.")
    with st.expander("Lihat data"):
        st.dataframe(pd.concat([X, y.rename("target")], axis=1).head(50))

    feats = st.multiselect("Fitur", list(X.columns), default=list(X.columns))
    test_size = st.slider("Proporsi data uji", 0.1, 0.5, 0.2, 0.05, key="reg_ts")
    if not feats:
        st.warning("Pilih minimal satu fitur.")
        return

    X_tr, X_te, y_tr, y_te = train_test_split(X[feats], y, test_size=test_size, random_state=42)
    model = LinearRegression().fit(X_tr, y_tr)
    pred = model.predict(X_te)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{mean_absolute_error(y_te, pred):.2f}")
    c2.metric("RMSE", f"{np.sqrt(mean_squared_error(y_te, pred)):.2f}")
    c3.metric("R²", f"{r2_score(y_te, pred):.3f}")

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots()
        ax.scatter(y_te, pred, alpha=0.7)
        lim = [min(y_te.min(), pred.min()), max(y_te.max(), pred.max())]
        ax.plot(lim, lim, "r--")
        ax.set_xlabel("Aktual")
        ax.set_ylabel("Prediksi")
        ax.set_title("Aktual vs Prediksi")
        st.pyplot(fig)
    with right:
        coef = pd.DataFrame({"fitur": feats, "koefisien": model.coef_}).sort_values("koefisien")
        fig, ax = plt.subplots()
        ax.barh(coef["fitur"], coef["koefisien"])
        ax.set_title(f"Koefisien (intercept = {model.intercept_:.2f})")
        st.pyplot(fig)

    st.subheader("Coba prediksi")
    with st.form("reg_form"):
        inp = feature_inputs(X[feats], "reg")
        if st.form_submit_button("Prediksi"):
            st.success(f"Prediksi target: **{model.predict(inp)[0]:.2f}**")


def page_classification():
    st.header("Klasifikasi")
    ds = st.selectbox("Dataset", ["Iris", "Wine"], key="clf_ds")
    X, y, names = load_sk(ds)
    algo = st.selectbox("Algoritma", ["Logistic Regression", "Random Forest", "K-Nearest Neighbors"])
    test_size = st.slider("Proporsi data uji", 0.1, 0.5, 0.2, 0.05, key="clf_ts")

    if algo == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
    elif algo == "Random Forest":
        n = st.slider("Jumlah pohon", 10, 300, 100, 10)
        model = RandomForestClassifier(n_estimators=n, random_state=42)
    else:
        k = st.slider("K", 1, 15, 5)
        model = KNeighborsClassifier(n_neighbors=k)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X_tr)
    model.fit(scaler.transform(X_tr), y_tr)
    pred = model.predict(scaler.transform(X_te))

    st.metric("Akurasi", f"{accuracy_score(y_te, pred):.3f}")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=names, ax=ax, colorbar=False)
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)
    with right:
        rep = classification_report(y_te, pred, target_names=names, output_dict=True)
        st.dataframe(pd.DataFrame(rep).T.round(3))

    st.subheader("Coba prediksi")
    with st.form("clf_form"):
        inp = feature_inputs(X, "clf")
        if st.form_submit_button("Prediksi kelas"):
            p = model.predict(scaler.transform(inp))[0]
            st.success(f"Kelas prediksi: **{names[int(p)]}**")
            if hasattr(model, "predict_proba"):
                pr = model.predict_proba(scaler.transform(inp))[0]
                st.bar_chart(pd.Series(pr, index=names))


def page_clustering():
    st.header("Clustering (K-Means)")
    ds = st.selectbox("Dataset", ["Iris", "Wine"], key="cl_ds")
    X, y, names = load_sk(ds)
    k = st.slider("Jumlah cluster (k)", 2, 10, 3)
    scale = st.checkbox("Standardisasi fitur", value=True)

    Xs = StandardScaler().fit_transform(X) if scale else X.values
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
    labels = km.labels_

    c1, c2 = st.columns(2)
    c1.metric("Silhouette score", f"{silhouette_score(Xs, labels):.3f}")
    c2.metric("Inertia", f"{km.inertia_:.2f}")

    pcs = PCA(n_components=2, random_state=42).fit_transform(Xs)
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots()
        sc = ax.scatter(pcs[:, 0], pcs[:, 1], c=labels, cmap="viridis", alpha=0.8)
        cent = PCA(n_components=2, random_state=42).fit(Xs).transform(km.cluster_centers_)
        ax.scatter(cent[:, 0], cent[:, 1], c="red", marker="X", s=200, label="Centroid")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title("Hasil clustering (proyeksi PCA)")
        ax.legend()
        fig.colorbar(sc, ax=ax, label="cluster")
        st.pyplot(fig)
    with right:
        ks = range(2, 11)
        inertias = [KMeans(n_clusters=i, n_init=10, random_state=42).fit(Xs).inertia_ for i in ks]
        fig, ax = plt.subplots()
        ax.plot(list(ks), inertias, "o-")
        ax.axvline(k, color="r", ls="--")
        ax.set_xlabel("k")
        ax.set_ylabel("Inertia")
        ax.set_title("Elbow method")
        st.pyplot(fig)

    out = X.copy()
    out["cluster"] = labels
    st.write("Jumlah anggota per cluster:")
    st.bar_chart(out["cluster"].value_counts().sort_index())
    st.dataframe(out.head(50))
    st.download_button("Unduh hasil (CSV)", out.to_csv(index=False), "hasil_clustering.csv", "text/csv")


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().replace(".", "_").replace("$", "_") for c in df.columns]
    return df


def _load_from_mongo(db, name: str) -> pd.DataFrame:
    rows = list(db["dataset_rows"].find({"_dataset": name}, {"_id": 0, "_dataset": 0}))
    return pd.DataFrame(rows)


def _train(df: pd.DataFrame, target: str, task: str):
    num = df.select_dtypes(include=[np.number]).drop(columns=[target], errors="ignore")
    dropped = [c for c in df.columns if c not in num.columns and c != target]
    data = pd.concat([num, df[target]], axis=1).dropna()
    X, y = data[num.columns], data[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    if task == "Regresi":
        model = LinearRegression().fit(X_tr, y_tr)
        p = model.predict(X_te)
        metrics = {
            "MAE": float(mean_absolute_error(y_te, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, p))),
            "R2": float(r2_score(y_te, p)),
        }
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
        metrics = {"Akurasi": float(accuracy_score(y_te, model.predict(X_te)))}
    return model, list(X.columns), metrics, dropped, len(data)


def page_dataset():
    st.header("Tambah Dataset ke MongoDB & Retraining")
    db = require_db()
    if db is None:
        return

    tab_add, tab_train, tab_log = st.tabs(["1. Tambah dataset", "2. Retraining", "3. Riwayat training"])

    # ---- tambah dataset
    with tab_add:
        mode = st.radio("Mode", ["Dataset baru", "Tambah baris ke dataset yang sudah ada"], horizontal=True)
        up = st.file_uploader("Unggah file CSV", type=["csv"])
        if up is not None:
            df = _clean_columns(pd.read_csv(up))
            st.write(f"Pratinjau ({len(df)} baris, {len(df.columns)} kolom):")
            st.dataframe(df.head(20))
            existing = sorted(db["dataset_meta"].distinct("name"))

            if mode == "Dataset baru":
                name = st.text_input("Nama dataset").strip()
                if st.button("Simpan ke MongoDB", type="primary"):
                    if not name:
                        st.error("Nama dataset wajib diisi.")
                    elif name in existing:
                        st.error("Nama sudah dipakai. Gunakan mode tambah baris atau nama lain.")
                    else:
                        recs = df.astype(object).where(pd.notnull(df), None).to_dict("records")
                        for r in recs:
                            r["_dataset"] = name
                        db["dataset_rows"].insert_many(recs)
                        db["dataset_meta"].insert_one(
                            {
                                "name": name,
                                "columns": list(df.columns),
                                "created_at": datetime.now(timezone.utc),
                            }
                        )
                        st.success(f"Dataset '{name}' tersimpan ({len(recs)} baris).")
            else:
                if not existing:
                    st.info("Belum ada dataset di MongoDB.")
                else:
                    name = st.selectbox("Dataset tujuan", existing)
                    meta = db["dataset_meta"].find_one({"name": name})
                    if st.button("Tambahkan baris", type="primary"):
                        if set(df.columns) != set(meta["columns"]):
                            st.error(f"Kolom tidak cocok. Kolom dataset: {meta['columns']}")
                        else:
                            recs = df.astype(object).where(pd.notnull(df), None).to_dict("records")
                            for r in recs:
                                r["_dataset"] = name
                            db["dataset_rows"].insert_many(recs)
                            st.success(f"{len(recs)} baris ditambahkan ke '{name}'. Lanjut ke tab Retraining.")

        st.divider()
        st.subheader("Dataset tersimpan")
        metas = list(db["dataset_meta"].find({}, {"_id": 0}))
        if metas:
            rows = []
            for m in metas:
                rows.append(
                    {
                        "nama": m["name"],
                        "jumlah_baris": db["dataset_rows"].count_documents({"_dataset": m["name"]}),
                        "kolom": ", ".join(m["columns"]),
                    }
                )
            st.dataframe(pd.DataFrame(rows))
        else:
            st.caption("Belum ada dataset.")

    # ---- retraining
    with tab_train:
        names = sorted(db["dataset_meta"].distinct("name"))
        if not names:
            st.info("Tambahkan dataset terlebih dahulu.")
        else:
            name = st.selectbox("Dataset", names, key="rt_ds")
            df = _load_from_mongo(db, name)
            st.write(f"{len(df)} baris dimuat dari MongoDB.")
            st.dataframe(df.head(20))
            target = st.selectbox("Kolom target", list(df.columns))
            task = st.radio("Jenis tugas", ["Regresi", "Klasifikasi"], horizontal=True)
            if st.button("Latih ulang model", type="primary"):
                if task == "Regresi" and not pd.api.types.is_numeric_dtype(df[target]):
                    st.error("Target regresi harus numerik.")
                else:
                    try:
                        model, cols, metrics, dropped, n = _train(df, target, task)
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Training gagal: {e}")
                    else:
                        st.session_state["trained"] = {
                            "model": model, "cols": cols, "df": df, "task": task, "target": target,
                        }
                        db["training_logs"].insert_one(
                            {
                                "dataset": name, "task": task, "target": target, "n_rows": n,
                                "features": cols, "metrics": metrics,
                                "trained_at": datetime.now(timezone.utc),
                            }
                        )
                        st.success(f"Model dilatih ulang pada {n} baris.")
                        for k_, v_ in metrics.items():
                            st.metric(k_, f"{v_:.4f}")
                        if dropped:
                            st.caption(f"Kolom non-numerik diabaikan: {', '.join(dropped)}")

            tr = st.session_state.get("trained")
            if tr and tr["target"] in df.columns:
                st.subheader("Prediksi dengan model terbaru")
                with st.form("rt_form"):
                    inp = feature_inputs(tr["df"][tr["cols"]], "rt")
                    if st.form_submit_button("Prediksi"):
                        p = tr["model"].predict(inp[tr["cols"]])[0]
                        st.success(f"Prediksi {tr['target']}: **{p}**")

    # ---- riwayat
    with tab_log:
        logs = list(db["training_logs"].find({}, {"_id": 0}).sort("trained_at", -1).limit(50))
        if logs:
            flat = pd.json_normalize(logs)
            st.dataframe(flat)
        else:
            st.caption("Belum ada riwayat training.")


def page_comments():
    st.header("Komentar Publik")
    db = require_db()
    if db is None:
        return

    with st.form("comment_form", clear_on_submit=True):
        nama = st.text_input("Nama", max_chars=60)
        isi = st.text_area("Komentar", max_chars=1000)
        sent = st.form_submit_button("Kirim komentar", type="primary")
    if sent:
        if not nama.strip() or not isi.strip():
            st.error("Nama dan komentar wajib diisi.")
        else:
            db["comments"].insert_one(
                {"nama": nama.strip(), "komentar": isi.strip(), "waktu": datetime.now(timezone.utc)}
            )
            st.success("Komentar tersimpan di MongoDB. Terima kasih!")

    st.divider()
    docs = list(db["comments"].find({}, {"_id": 0}).sort("waktu", -1).limit(100))
    st.subheader(f"Daftar komentar ({len(docs)})")
    if not docs:
        st.caption("Belum ada komentar.")
    for d in docs:
        with st.chat_message("user"):
            st.markdown(f"**{d['nama']}** · {d['waktu'].astimezone().strftime('%d %b %Y %H:%M')}")
            st.write(d["komentar"])


# ----------------------------------------------------------------------------
# Navigasi
# ----------------------------------------------------------------------------
PAGES = {
    "🏠 Beranda": page_home,
    "📈 Regresi Linear": page_regression,
    "🏷️ Klasifikasi": page_classification,
    "🧩 Clustering": page_clustering,
    "🗄️ Dataset & Retraining": page_dataset,
    "💬 Komentar": page_comments,
}

choice = st.sidebar.radio("Menu", list(PAGES))
st.sidebar.divider()
st.sidebar.markdown("**👥 Anggota Kelompok**")
st.sidebar.markdown(anggota_markdown())
PAGES[choice]()
