import io
import os
import re
import random
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # pyrefly: ignore[untyped-import]
import requests
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from gensim.models import Word2Vec

# Konfigurasi Halaman
st.set_page_config(
    page_title="Klasifikasi Sentimen Tweet Gempa NTT",
    page_icon="🌋",
    layout="wide",
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
LABELS = ["Negatif", "Netral", "Positif"]

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM_PROMPT = (
    "Anda adalah pengklasifikasi sentimen teks berbahasa Indonesia. "
    "Tentukan sentimen yang diekspresikan penulis terhadap isu atau peristiwa dalam teks. "
    "Gunakan tepat satu label: Positif, Negatif, atau Netral. "
    "Positif berarti ekspresi dukungan/apresiasi/harapan baik; "
    "Negatif berarti kritik, keluhan, kemarahan, kesedihan, atau penilaian buruk; "
    "Netral berarti informatif/deskriptif tanpa sentimen dominan yang jelas. "
    "Jangan menyimpulkan sentimen hanya dari fakta bahwa gempa adalah bencana. "
    "Balas hanya label yang dipilih, tanpa penjelasan."
)


# ==========================================
# FUNGSI PREPROCESSING (SESUAI NOTEBOOK)
# ==========================================
def basic_clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", " ", text)  # kata hashtag tetap dipertahankan
    text = re.sub(r"[^a-zA-ZÀ-ÿ0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare_model_text(df: pd.DataFrame) -> pd.Series:
    raw = df["text"].fillna("").astype(str)
    if "cleaned_text" in df.columns:
        cleaned = df["cleaned_text"].fillna("").astype(str).str.strip()
        fallback = raw.map(basic_clean)
        return cleaned.where(cleaned.ne(""), fallback)
    return raw.map(basic_clean)


def sentence_vector(text: str, w2v_model: Word2Vec, dim: int = 100) -> np.ndarray:
    tokens = text.split()
    vecs = [w2v_model.wv[w] for w in tokens if w in w2v_model.wv]
    return np.mean(vecs, axis=0) if vecs else np.zeros(dim, dtype=np.float32)


# ==========================================
# PEMUATAN DATASET
# ==========================================
@st.cache_data
def load_datasets(train_src, val_src, test_src):
    def _read(src):
        if isinstance(src, (str, Path)):
            return pd.read_csv(src)
        return pd.read_csv(io.BytesIO(src))

    train_df = _read(train_src)
    val_df = _read(val_src)
    test_df = _read(test_src)

    required = {"text", "sentimen"}
    for split_name, df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Kolom wajib {missing} tidak ditemukan pada {split_name}.")
        df["sentimen"] = df["sentimen"].astype(str).str.strip().str.capitalize()
        unknown = set(df["sentimen"].unique()) - set(LABELS)
        if unknown:
            raise ValueError(f"Label tidak dikenal pada {split_name}: {unknown}")
        df["model_text"] = prepare_model_text(df)

    return train_df, val_df, test_df


# ==========================================
# TRAINING MODEL A (TF-IDF) & B (WORD2VEC)
# ==========================================
@st.cache_resource
def train_tfidf_models(X_train, y_train, X_val, y_val):
    models = {
        "A - TFIDF Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED)),
        ]),
        "A - TFIDF Linear SVM": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)),
            ("clf", LinearSVC(class_weight="balanced", random_state=SEED)),
        ]),
        "A - TFIDF MultinomialNB": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)),
            ("clf", MultinomialNB()),
        ]),
    }

    val_scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred_val = model.predict(X_val)
        _, _, f1, _ = precision_recall_fscore_support(
            y_val, pred_val, labels=LABELS, average="macro", zero_division=0
        )
        val_scores[name] = float(f1)

    best_name = max(val_scores, key=lambda k: val_scores[k])
    return models, best_name, val_scores


@st.cache_resource
def train_w2v_models(X_train, y_train, X_val, y_val):
    tokenized_train = [str(text).split() for text in X_train]
    w2v = Word2Vec(
        sentences=tokenized_train,
        vector_size=100,
        window=5,
        min_count=2,
        sg=1,
        workers=4,
        epochs=30,
        seed=SEED,
    )

    X_train_vec = np.vstack([sentence_vector(t, w2v) for t in X_train])
    X_val_vec = np.vstack([sentence_vector(t, w2v) for t in X_val])

    models = {
        "B - Word2Vec Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=SEED
        ),
        "B - Word2Vec Linear SVM": LinearSVC(
            class_weight="balanced", random_state=SEED
        ),
    }

    val_scores = {}
    for name, clf in models.items():
        clf.fit(cast(Any, X_train_vec), y_train)
        pred_val = clf.predict(cast(Any, X_val_vec))
        _, _, f1, _ = precision_recall_fscore_support(
            y_val, pred_val, labels=LABELS, average="macro", zero_division=0
        )
        val_scores[name] = float(f1)

    best_name = max(val_scores, key=lambda k: val_scores[k])
    return w2v, models, best_name, val_scores


# ==========================================
# INDOBERT (EKSPERIMEN C) & OPENROUTER (EKSPERIMEN D)
# ==========================================
@st.cache_resource
def load_indobert_pipeline(model_dir: str):
    from transformers import pipeline as hf_pipeline

    return hf_pipeline("text-classification", model=model_dir, tokenizer=model_dir)


def normalize_bert_label(raw_label: str) -> str:
    label_map = {
        "LABEL_0": "Negatif",
        "LABEL_1": "Netral",
        "LABEL_2": "Positif",
    }
    if raw_label in label_map:
        return label_map[raw_label]
    for lbl in LABELS:
        if lbl.lower() == raw_label.strip().lower():
            return lbl
    return raw_label


def normalize_llm_label(answer: str):
    s = re.sub(r"[^a-z]", " ", answer.strip().lower())
    tokens = s.split()
    for label in LABELS:
        if label.lower() in tokens:
            return label
    return None


def predict_openrouter(text: str, api_key: str, model_name: str):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "UAS Text Mining - Klasifikasi Sentimen Gempa NTT",
    }
    user_prompt = (
        f"Tentukan satu label sentimen untuk teks berikut.\n\n"
        f"TEKS:\n{text}\n\n"
        f"Jawab hanya: Positif, Negatif, atau Netral."
    )
    payload = {
        "model": model_name,
        "temperature": 0,
        "max_tokens": 12,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    raw_ans = data["choices"][0]["message"]["content"].strip()
    parsed = normalize_llm_label(raw_ans)
    return parsed if parsed else f"Tidak dikenali ({raw_ans})"


# ==========================================
# VISUALISASI METRIK & CONFUSION MATRIX
# ==========================================
def render_evaluation(y_true, y_pred, title):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{acc:.4f}")
    c2.metric("Macro Precision", f"{p:.4f}")
    c3.metric("Macro Recall", f"{r:.4f}")
    c4.metric("Macro F1", f"{f1:.4f}")

    col_cm, col_rep = st.columns([1, 1.2])
    with col_cm:
        cm = confusion_matrix(y_true, y_pred, labels=LABELS)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=LABELS,
            yticklabels=LABELS,
            ax=cast(Any, ax),
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Label Asli")
        ax.set_title(f"Confusion Matrix — {title}")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_rep:
        report = classification_report(
            y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
        )
        rep_df = pd.DataFrame(report).transpose()
        st.dataframe(rep_df.style.format("{:.4f}"), width="stretch")


# ==========================================
# ANTARMUKA UTAMA STREAMLIT
# ==========================================
st.title("🌋 Klasifikasi Sentimen Tweet Gempa NTT")
st.markdown(
    "Aplikasi demo & evaluasi interaktif untuk klasifikasi sentimen tweet Gempa NTT "
    "(**Negatif**, **Netral**, **Positif**) menggunakan metode **TF-IDF**, **Word2Vec**, "
    "**IndoBERT**, dan **LLM OpenRouter**."
)

# Sidebar: Konfigurasi Dataset & API
with st.sidebar:
    st.header("⚙️ Konfigurasi Data & Model")
    default_exists = all(
        Path(p).exists()
        for p in ["Gempa_train_70.csv", "Gempa_validation_15.csv", "Gempa_test_15.csv"]
    )

    use_upload = st.checkbox("Unggah file CSV manual", value=not default_exists)
    if use_upload:
        up_train = st.file_uploader("Upload Gempa_train_70.csv", type="csv")
        up_val = st.file_uploader("Upload Gempa_validation_15.csv", type="csv")
        up_test = st.file_uploader("Upload Gempa_test_15.csv", type="csv")
        train_src = up_train.getvalue() if up_train is not None else None
        val_src = up_val.getvalue() if up_val is not None else None
        test_src = up_test.getvalue() if up_test is not None else None
    else:
        train_src = "Gempa_train_70.csv"
        val_src = "Gempa_validation_15.csv"
        test_src = "Gempa_test_15.csv"
        st.success("Menggunakan dataset lokal di folder proyek.")

    st.divider()
    st.subheader("🤖 Model IndoBERT (Eksperimen C)")
    indobert_path = st.text_input(
        "Folder Model IndoBERT Fine-Tuned (opsional)",
        value="./indobert_gempa_ntt",
        help="Isi path folder hasil save_pretrained() dari Colab jika tersedia.",
    )

    st.divider()
    st.subheader("🔑 OpenRouter (Eksperimen D)")
    openrouter_key = st.text_input(
        "OpenRouter API Key (opsional)",
        value=os.getenv("OPENROUTER_API_KEY", ""),
        type="password",
        help="Masukkan API key OpenRouter untuk menjalankan pengujian LLM.",
    )
    openrouter_model = st.text_input(
        "Nama Model OpenRouter",
        value="openai/gpt-4o-mini",
    )

if not (train_src and val_src and test_src):
    st.warning("Silakan pastikan ketiga file CSV (train, validation, test) tersedia atau sudah diunggah di sidebar.")
    st.stop()

try:
    train_df, val_df, test_df = load_datasets(train_src, val_src, test_src)
except Exception as exc:
    st.error(f"Gagal memuat dataset: {exc}")
    st.stop()

# Latih Model A dan B secara otomatis (di-cache)
tfidf_models, best_a_name, a_val_scores = train_tfidf_models(
    train_df["model_text"], train_df["sentimen"], val_df["model_text"], val_df["sentimen"]
)
w2v_model, w2v_models, best_b_name, b_val_scores = train_w2v_models(
    train_df["model_text"], train_df["sentimen"], val_df["model_text"], val_df["sentimen"]
)

# Tab Navigasi
tab_pred, tab_eval, tab_err, tab_data = st.tabs([
    "🧪 Uji Prediksi Tweet Baru",
    "📈 Evaluasi & Perbandingan Model",
    "🔍 Analisis Kesalahan",
    "📊 Ringkasan Dataset",
])

# ------------------------------------------
# TAB 1 (UTAMA): UJI PREDIKSI TWEET BARU
# ------------------------------------------
with tab_pred:
    st.subheader("Prediksi Sentimen Teks / Tweet")
    st.caption(
        "Masukkan teks tweet atau pilih contoh, lalu pilih satu model/metode untuk menampilkan hasil prediksi."
    )

    sample_tweets = [
        "Semoga saudara-saudara kita di NTT selalu diberi ketabahan dan perlindungan pasca gempa.",
        "Penanganan bantuan logistik gempa di beberapa titik masih sangat lambat dan memprihatinkan.",
        "BMKG melaporkan gempa magnitudo 5,2 mengguncang wilayah Nusa Tenggara Timur pagi ini.",
    ]
    chosen_sample = st.selectbox(
        "Pilih contoh tweet atau ketik manual di bawah:",
        ["(Ketik manual)"] + sample_tweets,
    )
    user_input = st.text_area(
        "Masukkan teks tweet:",
        value="" if chosen_sample == "(Ketik manual)" else chosen_sample,
        height=110,
        placeholder="Contoh: Warga terdampak gempa di NTT membutuhkan bantuan tenda dan air bersih.",
    )

    model_options = (
        list(tfidf_models.keys())
        + list(w2v_models.keys())
        + [
            "C - IndoBERT (Fine-Tuned)",
            "D - OpenRouter LLM",
            "Bandingkan Semua Model Aktif",
        ]
    )
    default_idx = model_options.index(best_a_name)
    selected_predictor = st.selectbox(
        "Pilih Model / Metode Prediksi:",
        model_options,
        index=default_idx,
        help=f"Model lokal terbaik pada validation Eksperimen A adalah {best_a_name}; Eksperimen B adalah {best_b_name}.",
    )

    if st.button("Prediksi Sentimen", type="primary"):
        if not user_input.strip():
            st.warning("Teks tweet tidak boleh kosong.")
        else:
            cleaned_input = basic_clean(user_input)
            st.caption(f"**Hasil Preprocessing (untuk Model A & B):** `{cleaned_input}`")

            def _predict_single(choice: str):
                if choice in tfidf_models:
                    return tfidf_models[choice].predict([cleaned_input])[0], None
                if choice in w2v_models:
                    vec_in = sentence_vector(cleaned_input, w2v_model).reshape(1, -1)
                    return w2v_models[choice].predict(cast(Any, vec_in))[0], None
                if choice == "C - IndoBERT (Fine-Tuned)":
                    if not Path(indobert_path).exists():
                        return None, f"Folder model IndoBERT '{indobert_path}' tidak ditemukan."
                    clf_bert = load_indobert_pipeline(indobert_path)
                    res_bert = clf_bert(user_input)[0]
                    return normalize_bert_label(res_bert["label"]), f"Confidence: {res_bert['score']:.2%}"
                if choice == "D - OpenRouter LLM":
                    if not openrouter_key:
                        return None, "OpenRouter API Key belum diisi di sidebar."
                    return predict_openrouter(user_input, openrouter_key, openrouter_model), f"Model: {openrouter_model}"
                return None, "Model tidak dikenali."

            def _render_result_box(title: str, label: str, extra: str | None = None):
                st.markdown(f"**{title}**")
                if label == "Positif":
                    st.success(f"Prediksi: **{label}**")
                elif label == "Negatif":
                    st.error(f"Prediksi: **{label}**")
                else:
                    st.info(f"Prediksi: **{label}**")
                if extra:
                    st.caption(extra)

            if selected_predictor != "Bandingkan Semua Model Aktif":
                try:
                    with st.spinner(f"Memprediksi dengan {selected_predictor}..."):
                        pred_label, note = _predict_single(selected_predictor)
                    if pred_label is None:
                        st.warning(note)
                    else:
                        _render_result_box(selected_predictor, pred_label, note)
                except Exception as exc:
                    st.error(f"Terjadi kesalahan saat prediksi: {exc}")
            else:
                cols = st.columns(4)
                with cols[0]:
                    lbl_a, _ = _predict_single(best_a_name)
                    _render_result_box(f"Eksperimen A ({best_a_name})", str(lbl_a))
                with cols[1]:
                    lbl_b, _ = _predict_single(best_b_name)
                    _render_result_box(f"Eksperimen B ({best_b_name})", str(lbl_b))
                with cols[2]:
                    try:
                        lbl_c, note_c = _predict_single("C - IndoBERT (Fine-Tuned)")
                        if lbl_c:
                            _render_result_box("Eksperimen C (IndoBERT)", lbl_c, note_c)
                        else:
                            st.markdown("**Eksperimen C (IndoBERT)**")
                            st.caption(note_c)
                    except Exception as exc:
                        st.error(f"Error IndoBERT: {exc}")
                with cols[3]:
                    try:
                        lbl_d, note_d = _predict_single("D - OpenRouter LLM")
                        if lbl_d:
                            _render_result_box("Eksperimen D (OpenRouter)", lbl_d, note_d)
                        else:
                            st.markdown("**Eksperimen D (OpenRouter)**")
                            st.caption(note_d)
                    except Exception as exc:
                        st.error(f"Error OpenRouter: {exc}")

# ------------------------------------------
# TAB 2: EVALUASI & PERBANDINGAN MODEL
# ------------------------------------------
with tab_eval:
    st.subheader("Perbandingan Performa Model Lokal (Eksperimen A & B)")

    eval_split = st.radio("Pilih Split Evaluasi:", ["Testing", "Validation"], horizontal=True)
    target_df = test_df if eval_split == "Testing" else val_df

    preds_dict = {}
    for m_name, m_obj in tfidf_models.items():
        preds_dict[m_name] = m_obj.predict(target_df["model_text"])

    X_target_vec = np.vstack([sentence_vector(t, w2v_model) for t in target_df["model_text"]])
    for m_name, clf_obj in w2v_models.items():
        preds_dict[m_name] = clf_obj.predict(cast(Any, X_target_vec))

    summary_rows = []
    for m_name, y_pred in preds_dict.items():
        acc = accuracy_score(target_df["sentimen"], y_pred)
        p, r, f1, _ = precision_recall_fscore_support(
            target_df["sentimen"], y_pred, labels=LABELS, average="macro", zero_division=0
        )
        summary_rows.append({
            "Model": m_name,
            "Accuracy": acc,
            "Macro Precision": p,
            "Macro Recall": r,
            "Macro F1": f1,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(by="Macro F1", ascending=False)
    st.dataframe(
        summary_df.style.format({
            "Accuracy": "{:.4f}",
            "Macro Precision": "{:.4f}",
            "Macro Recall": "{:.4f}",
            "Macro F1": "{:.4f}",
        }),
        width="stretch",
    )

    st.divider()
    selected_model_view = st.selectbox(
        "Lihat Detail Classification Report & Confusion Matrix:",
        list(preds_dict.keys()),
        index=list(preds_dict.keys()).index(best_a_name),
    )
    render_evaluation(
        target_df["sentimen"],
        preds_dict[selected_model_view],
        f"{selected_model_view} ({eval_split})",
    )

    st.divider()
    st.subheader("Referensi Perbandingan Eksperimen A–D (Subset Testing n=50 pada Notebook)")
    notebook_ref_df = pd.DataFrame([
        {"Eksperimen": "A - TF-IDF (Linear SVM)", "Jumlah Data": 50, "Accuracy": 0.7000, "Macro Precision": 0.6862, "Macro Recall": 0.7110, "Macro F1": 0.6948},
        {"Eksperimen": "B - Word2Vec (Linear SVM)", "Jumlah Data": 50, "Accuracy": 0.6600, "Macro Precision": 0.6699, "Macro Recall": 0.6872, "Macro F1": 0.6667},
        {"Eksperimen": "C - IndoBERT (indobert-base-p1)", "Jumlah Data": 50, "Accuracy": 0.7600, "Macro Precision": 0.7694, "Macro Recall": 0.7284, "Macro F1": 0.7419},
        {"Eksperimen": "D - OpenRouter (openai/gpt-4o-mini)", "Jumlah Data": 50, "Accuracy": 0.6400, "Macro Precision": 0.6542, "Macro Recall": 0.7121, "Macro F1": 0.6382},
    ])
    st.dataframe(
        notebook_ref_df.style.format({
            "Accuracy": "{:.4f}",
            "Macro Precision": "{:.4f}",
            "Macro Recall": "{:.4f}",
            "Macro F1": "{:.4f}",
        }),
        width="stretch",
    )

# ------------------------------------------
# TAB 3: ANALISIS KESALAHAN
# ------------------------------------------
with tab_err:
    st.subheader("Inspeksi Kesalahan Prediksi (Error Analysis)")
    err_model = st.selectbox(
        "Pilih Model untuk Analisis Kesalahan:",
        list(preds_dict.keys()),
        key="err_model_select",
    )
    y_pred_err = preds_dict[err_model]
    err_df = pd.DataFrame({
        "Tweet Asli": target_df["text"].values,
        "Teks Bersih": target_df["model_text"].values,
        "Label Asli": target_df["sentimen"].values,
        "Prediksi Model": y_pred_err,
    })
    misclassified = err_df[err_df["Label Asli"] != err_df["Prediksi Model"]]

    st.info(
        f"Total kesalahan pada **{eval_split}**: **{len(misclassified)}** dari **{len(target_df)}** tweet "
        f"({len(misclassified) / len(target_df) * 100:.1f}%)."
    )
    filter_true = st.multiselect("Filter berdasarkan Label Asli:", LABELS, default=LABELS)
    st.dataframe(
        misclassified[misclassified["Label Asli"].isin(filter_true)],
        width="stretch",
    )

# ------------------------------------------
# TAB 4: RINGKASAN DATASET
# ------------------------------------------
with tab_data:
    st.subheader("Statistik Pembagian Data (70% / 15% / 15%)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Data", len(train_df) + len(val_df) + len(test_df))
    c2.metric("Training (70%)", len(train_df))
    c3.metric("Validation (15%)", len(val_df))
    c4.metric("Testing (15%)", len(test_df))

    splits = {"Training": train_df, "Validation": val_df, "Testing": test_df}
    dist_df = pd.DataFrame({
        name: df["sentimen"].value_counts() for name, df in splits.items()
    }).reindex(LABELS).fillna(0).astype(int)

    col_chart, col_tbl = st.columns([1.4, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        dist_df.plot(kind="bar", ax=cast(Any, ax))
        ax.set_title("Distribusi Label per Pembagian Data")
        ax.set_xlabel("Sentimen")
        ax.set_ylabel("Jumlah Tweet")
        plt.xticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_tbl:
        st.write("**Tabel Jumlah Label:**")
        st.dataframe(dist_df, width="stretch")

    st.subheader("Sampel Data & Hasil Preprocessing")
    st.dataframe(
        train_df[["text", "model_text", "sentimen"]].head(10),
        width="stretch",
    )
