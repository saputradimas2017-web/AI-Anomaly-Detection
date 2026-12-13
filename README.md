# Smart Air Quality Monitoring — Deteksi Anomali Sensor

## Overview

Modul ini mendeteksi pembacaan sensor yang perlu diperiksa dalam proyek *Smart Air Quality Monitoring*. Sistem menggabungkan deteksi berbasis aturan (*rule-based detection*) dan algoritma Isolation Forest untuk menghasilkan satu keputusan Hybrid AI per pembacaan sensor.

Setiap pembacaan mendapat status `Normal` atau `Kandidat anomali`. Setiap baris hasil akhir memuat ID pembacaan, waktu pencatatan, sesi pengukuran, status Hybrid AI, dan keterangan deteksi. [Hasil akhir Hybrid AI](outputs/final/hasil_hybrid.csv)

## Dataset

Berkas `dataset/DATA SENSOR.csv` memuat **38.531 pembacaan** dengan delapan kolom. Dua kolom mencatat ID dan waktu pengukuran. Enam kolom lainnya mencatat suhu, kelembapan, PM10, PM2.5, tekanan barometrik, dan TVOC.

Data diurutkan berdasarkan waktu pencatatan. Jeda lebih dari satu jam antara dua pembacaan menandai awal sesi baru. Dari 52 sesi yang terbentuk, sesi awal digunakan untuk melatih model dan sesi berikutnya digunakan untuk menguji model pada periode yang lebih baru.

| Kelompok data | Sesi pengukuran | Jumlah pembacaan |
|---|---|---:|
| Pelatihan | 1–41 | 27.116 |
| Pengujian | 42–52 | 11.415 |
| **Total** | **1–52** | **38.531** |

## Detection Pipeline

1. **Preprocessing.** Data sensor diurutkan berdasarkan waktu dan dikelompokkan ke dalam sesi pengukuran.
2. **Feature engineering.** Sistem menghitung perubahan nilai antarpembacaan, durasi suatu nilai bertahan, dan jeda waktu antarcatatan.
3. **Rule-based detection.** Aturan memeriksa lonjakan mendadak (*spike*), nilai yang bertahan terlalu lama (*stuck value*), dan nilai di luar rentang statistik (*unusual value*). Notebook 03 menghitung batas rentang antarkuartil (IQR) dari sesi pelatihan dan menyimpannya di `models/batas_iqr.json` untuk digunakan juga oleh API.
4. **Isolation Forest.** Model mempelajari pola dari 16 fitur pada sesi pelatihan, kemudian menandai pembacaan yang menyimpang pada sesi pengujian. Fitur tersebut terdiri dari lima parameter sensor selain TVOC dan sebelas fitur temporal.
5. **Keputusan Hybrid AI.** Jika salah satu atau kedua metode menandai pembacaan, status akhirnya adalah `Kandidat anomali`. Jika keduanya meloloskan pembacaan, status akhirnya adalah `Normal`.

## Tech Stack

| Teknologi | Penggunaan dalam proyek |
|---|---|
| Python 3 | Bahasa pemrograman untuk pengolahan data, deteksi anomali, dashboard, dan API. |
| Jupyter Notebook | Menjalankan tahapan analisis, mulai dari pemeriksaan dataset hingga evaluasi hasil deteksi. |
| pandas dan NumPy | Membaca data sensor, mengolah deret waktu, dan menghitung fitur numerik. |
| scikit-learn | Melatih model `IsolationForest` dan menghasilkan prediksi. |
| joblib | Menyimpan dan memuat model terlatih. |
| Matplotlib dan seaborn | Memvisualisasikan distribusi nilai sensor dan hasil deteksi di notebook. |
| Streamlit | Menampilkan riwayat pengukuran, hasil deteksi, dan ringkasan tingkat keparahan per sesi. |
| Flask | Menyediakan API untuk menerima pembacaan sensor dan mengembalikan hasil deteksi Hybrid AI. |
| SQLite | Menyimpan riwayat pembacaan yang diterima API. Aplikasi mengakses basis data melalui modul bawaan Python `sqlite3`. |

## Prerequisites

- Python 3 dengan pip. Lingkungan pengembangan lokal menggunakan CPython 3.12.10.
- Git jika repositori diunduh menggunakan git clone.

## Installation

Unduh repositori dan buka direktori utama proyek:

```bash
git clone https://github.com/saputradimas2017-web/AI-Anomaly-Detection.git
cd AI-Anomaly-Detection
```
Buka terminal di direktori utama `AI-Anomaly-Detection`, lalu buat lingkungan virtual.

```bash
python -m venv .venv
```

Jika Python 3 tersedia melalui perintah `python3`, gunakan `python3 -m venv .venv`.

Aktifkan lingkungan virtual sesuai terminal yang digunakan.

| Terminal | Perintah |
|---|---|
| PowerShell di Windows | `.\.venv\Scripts\Activate.ps1` |
| Bash atau Zsh di Linux dan macOS | `source .venv/bin/activate` |

Pasang dependensi untuk komponen yang ingin dijalankan.

| Komponen | Perintah instalasi |
|---|---|
| Dashboard | `python -m pip install -r requirements.txt` |
| Notebook analisis | `python -m pip install jupyter ipykernel pandas numpy matplotlib seaborn joblib scikit-learn==1.9.1` |
| API Hybrid | `python -m pip install -r api/requirements.txt scikit-learn==1.9.1` |

## Usage

Jalankan perintah berikut dari direktori utama proyek dengan lingkungan virtual yang sudah aktif.

### Dashboard

```bash
python -m streamlit run app.py
```

Dashboard membaca `outputs/data_dashboard.csv` untuk menampilkan hasil deteksi dan `outputs/rekap_severity_per_sesi.csv` untuk menampilkan ringkasan tingkat keparahan. Kedua berkas sudah tersedia di repositori sehingga dashboard dapat dijalankan secara mandiri.

### Analysis Notebooks

```bash
python -m notebook
```

Buka direktori `notebooks/` melalui Jupyter. Jalankan **Run All** pada setiap notebook secara berurutan dari `01_analisis_dataset.ipynb` hingga `05_evaluasi_model.ipynb`. Tunggu setiap notebook selesai sebelum membuka notebook berikutnya.

Notebook 05 memvalidasi keputusan Hybrid AI, memperbarui data dashboard, dan menyimpan satu berkas akhir di `outputs/final/hasil_hybrid.csv`. Berkas di luar folder `final/` digunakan untuk analisis, evaluasi, dan dashboard.

### Hybrid API

```bash
python api/app_hybrid.py
```

Buka `http://127.0.0.1:5000/` untuk memeriksa status layanan. Endpoint `POST /predict` menerima lima parameter sensor, yaitu `suhu`, `kelembaban`, `pm10`, `pm25`, dan `barometer`. API menyimpan riwayat pembacaan di SQLite dan mengembalikan keputusan gabungan melalui `hybrid_anomaly` beserta keterangannya. Setelah melatih ulang model, mulai ulang API agar memuat model dan batas IQR terbaru.

## Evaluation Results

Pada **11.415 pembacaan uji**, Hybrid AI menandai **3.511 pembacaan sebagai kandidat anomali (30,76%)** dan mengklasifikasikan **7.904 pembacaan sebagai normal**. Tabel berikut menunjukkan kontribusi setiap metode terhadap keputusan akhir. Setiap pembacaan dihitung satu kali.

| Metode yang menandai pembacaan | Jumlah pembacaan | Status akhir |
|---|---:|---|
| Rule-based saja | 1.979 | Kandidat anomali |
| Isolation Forest saja | 737 | Kandidat anomali |
| Kedua metode | 795 | Kandidat anomali |
| Tidak ada | 7.904 | Normal |
| **Total** | **11.415** | |

Rincian tiap metode dapat ditelusuri melalui [hasil deteksi terperinci](outputs/hasil_hybrid_ai_detail.csv).

## Key Findings

Sebanyak **2.774 pembacaan** memenuhi setidaknya satu aturan deteksi. Isolation Forest menandai **737 pembacaan tambahan** yang lolos dari seluruh aturan. Kelompok tambahan ini mencakup **21,0% dari semua kandidat Hybrid AI** dan dapat ditinjau untuk mengetahui pola sensor yang belum tercakup oleh aturan.

Angka **30,76%** menunjukkan proporsi data uji yang ditandai untuk diperiksa. Pengukuran akurasi memerlukan perbandingan antara keputusan Hybrid AI dan label acuan yang telah divalidasi.

## Project Structure

| Lokasi | Isi |
|---|---|
| `dataset/` | Dataset mentah pembacaan sensor. |
| `notebooks/` | Lima notebook untuk persiapan data, pembentukan fitur, deteksi, dan evaluasi. |
| `notebooks/outputs/` | Berkas hasil pengolahan notebook, termasuk perhitungan tingkat keparahan. |
| `models/` | Model Isolation Forest dalam format `.joblib` dan batas IQR hasil pelatihan. |
| `outputs/` | Hasil deteksi terperinci, data dashboard, dan rekap per sesi. |
| `outputs/final/hasil_hybrid.csv` | Keluaran utama dengan satu keputusan Hybrid AI per pembacaan uji. |
| `api/` | Aplikasi Flask beserta logika deteksi dan penyimpanan riwayat sensor. |
| `app.py` | Aplikasi dashboard Streamlit. |
| `gabungkan_data_dashboard.py` | Skrip untuk menyiapkan data dashboard dari hasil deteksi dan tingkat keparahan. |
