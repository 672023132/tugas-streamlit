# Tes Akhir Semester - Streamlit ML + MongoDB

## Fitur
1. Regresi Linear (dataset Diabetes, sklearn)
2. Klasifikasi (Iris / Wine; Logistic Regression, Random Forest, KNN)
3. Clustering (K-Means + PCA + elbow)
4. Tambah dataset (CSV) ke MongoDB dan retraining model
5. Komentar publik: form, tampil, dan simpan ke MongoDB

## Menjalankan lokal
```bash
pip install -r requirements.txt
mkdir -p .streamlit
echo 'MONGODB_URI = "mongodb+srv://USER:PASSWORD@cluster0.xxxxx.mongodb.net/"' > .streamlit/secrets.toml
streamlit run app.py
```

## MongoDB Atlas (gratis)
1. Buat cluster M0 di https://cloud.mongodb.com
2. Database Access -> buat user + password
3. Network Access -> izinkan `0.0.0.0/0` (agar Streamlit Cloud bisa konek)
4. Connect -> Drivers -> salin connection string ke `MONGODB_URI`

Koleksi yang dibuat otomatis di database `tes_akhir_semester`:
`dataset_meta`, `dataset_rows`, `training_logs`, `comments`.

## Deploy ke Streamlit Community Cloud
1. Push `app.py` dan `requirements.txt` ke GitHub (JANGAN push `secrets.toml`)
2. https://share.streamlit.io -> New app -> pilih repo dan `app.py`
3. Advanced settings -> Secrets -> isi `MONGODB_URI = "..."`
4. Daftarkan URL aplikasi di https://mdsfsmuksw.my.id/materi-belajar/streamlit


## Anggota Kelompok
- Fellisca Novelia (672023132)
- Giovani Andy Prima (672023100) - [klasifikasi dan clustering]
