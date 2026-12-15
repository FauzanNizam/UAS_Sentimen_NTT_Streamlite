# Aplikasi Demo Streamlit — Klasifikasi Sentimen Tweet Gempa NTT

Aplikasi demo berbasis **Streamlit** untuk klasifikasi sentimen tweet berbahasa Indonesia mengenai peristiwa gempa NTT ke dalam tiga kelas: **Negatif**, **Netral**, dan **Positif**.

## File IndoBert
## https://drive.google.com/file/d/1O3EHfJm40nDxm5S3PVx9uqtyqpGzDajB/view?usp=sharing

## Fitur Utama
- **Uji Prediksi Tweet Baru**: Menerima input teks (atau contoh tweet) dan menampilkan prediksi dari satu model/metode terpilih (`A - TFIDF Linear SVM`, `A - TFIDF Logistic Regression`, `A - TFIDF MultinomialNB`, `B - Word2Vec Linear SVM`, `B - Word2Vec Logistic Regression`, `C - IndoBERT`, `D - OpenRouter LLM`, atau perbandingan semua model aktif).
- **Evaluasi & Perbandingan Model**: Menampilkan Accuracy, Macro Precision, Macro Recall, Macro F1, Confusion Matrix, dan Classification Report pada split Validation/Testing, beserta tabel referensi perbandingan Eksperimen A–D dari notebook.
- **Analisis Kesalahan**: Inspeksi tweet yang salah diprediksi dengan filter label asli.
- **Ringkasan Dataset**: Statistik pembagian data (Training 70%, Validation 15%, Testing 15%) dan distribusi label.

## Struktur Berkas
- `app.py` — Kode utama aplikasi Streamlit.
- `requirements.txt` — Daftar dependensi Python.
- `Gempa_train_70.csv`, `Gempa_validation_15.csv`, `Gempa_test_15.csv` — Dataset hasil split 70% / 15% / 15%.

## Petunjuk Menjalankan (Lokal)

1. **Siapkan Python (disarankan Python 3.10+)** dan masuk ke folder proyek:
   ```bash
   cd "UAS_Sentimen_NTT"
   ```

2. **Install dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan aplikasi Streamlit**:
   ```bash
   streamlit run app.py
   ```

4. **Akses di browser**:
   Streamlit akan otomatis membuka browser di alamat lokal, biasanya `http://localhost:8501`.

## Catatan Penggunaan Model C (IndoBERT) & D (OpenRouter) — Opsional
- **Model A (TF-IDF)** dan **Model B (Word2Vec)** dilatih langsung secara lokal saat aplikasi dijalankan dan di-cache otomatis, sehingga siap digunakan tanpa konfigurasi tambahan.
- **Model C (IndoBERT)**: Jika memiliki folder model hasil `save_pretrained()` dari Google Colab, arahkan path folder pada kolom *Folder Model IndoBERT Fine-Tuned* di sidebar (default: `./indobert_gempa_ntt`).
- **Model D (OpenRouter LLM)**: Masukkan API key OpenRouter pada kolom di sidebar (atau set environment variable `OPENROUTER_API_KEY`) dan pilih nama model (default: `openai/gpt-4o-mini`).
