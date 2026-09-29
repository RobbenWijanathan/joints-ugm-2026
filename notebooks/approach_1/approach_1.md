# Prediksi Total Tiket D4-D10 per (Bioskop, Film)

Dokumen ini menjelaskan apa yang dikerjakan oleh `ticket_forecast_pipeline.py` (atau versi notebook-nya `.ipynb`).

## 1. Tujuan

Memprediksi `total_ticket` untuk **7 hari berikutnya** (D4-D10, isi `test.csv`) di setiap pasangan **(bioskop, film)**,
berdasarkan history awal 1-3 hari (D1-D3, isi `test_history.csv`).

- **Metrik evaluasi:** MASE (Mean Absolute Scaled Error). Makin kecil makin baik.
- **Model utama:** LightGBM, dibandingkan dan di-blend dengan CatBoost.

## 2. Data yang dipakai

| File | Isi | Peran |
|---|---|---|
| `train.csv` | Data harian bioskop-film (Apr-Sep 2025) | Bahan belajar model |
| `test_history.csv` | 1-3 hari pertama tiap (bioskop, film) yang diprediksi | Input saat prediksi |
| `test.csv` | Baris yang harus diprediksi (tanpa `total_ticket`) | Target prediksi |
| `movies.csv` | Metadata film: genre, sutradara, pemeran, dst. | Fitur film |
| `holidays.csv` | Tipe hari (weekday/friday/weekend) dan hari libur | Fitur kalender |
| `ticket_prices.csv` | Harga tiket per kota dan tipe hari | Fitur harga |
| `sample_submission.csv` | Format file submission | Acuan format |

## 3. Temuan penting dari data

- **Film di test hampir semuanya film baru.** Hanya 10 dari 160 film test yang ada di train. Karena itu **nama film tidak dipakai sebagai fitur**; film diwakili oleh atributnya (genre, pemeran, dst.).
- **History tidak selalu 3 hari.** Sebagian combo hanya punya 1 atau 2 hari. Test selalu 7 hari tepat setelah hari history terakhir, jadi `horizon` = hari ke-1 sampai ke-7 setelah cutoff.
- **Awal train terpotong.** Film yang sudah tayang sebelum 1 April tidak punya D1 yang asli, jadi dibuang dari data latih.
- **Target sangat miring** (median 161, maksimum 32.845), sehingga model memakai target yang dinormalisasi.

## 4. Alur di dalam file (langkah demi langkah)

Setiap langkah di notebook diberi deskripsi dan `head()` supaya hasilnya bisa dilihat.

| Langkah | Yang dilakukan |
|---|---|
| **0. Import & konfigurasi** | Import library, atur `DATA_DIR` dan `SEED`, definisikan helper `peek()` untuk menampilkan `head()`. |
| **1. Read file** | Membaca 7 CSV dan menampilkan `head` masing-masing. |
| **2a. Normalisasi** | Judul film di-uppercase dan dirapikan spasinya; tanggal diubah ke datetime. |
| **2b. Missing value** | `holiday_name` kosong = hari biasa (dibiarkan). `age_rating` kosong (3 baris) diisi `UNK`. |
| **2c. Duplikat** | Cek dan buang duplikat pada kunci (tanggal, bioskop, film). Hasilnya tidak ada duplikat. |
| **2d. Merge** | Menambah `day_tipe`, `is_holiday`, `ticket_price`, dan `dow` (hari dalam minggu) ke data harian. |
| **3. EDA** | Distribusi tiket, tren harian, kurva umur film, pola per hari, top genre, dan cek kemiripan film/bioskop test terhadap train. |
| **4a. Metadata film** | Genre di-multi-hot; sutradara/pemeran/produser/penulis diubah ke TF-IDF lalu SVD 8 dimensi; `age_rating` jadi kategori. |
| **4b. Fitur window D1-D3** | Membuat ringkasan history (rata-rata, maks, terakhir, tren, jumlah show, occupancy, tiket per show, popularitas film, ukuran bioskop). Di train, disimulasikan dengan mengambil 1/2/3 hari pertama sebagai history dan 7 hari sesudahnya sebagai target. |
| **4c. Encoding** | `cinema_ids`, `city_name`, `age_rating`, `day_tipe` dijadikan tipe kategori untuk LightGBM. |
| **4d. Skala MASE & target** | Menghitung skala MASE per seri dan menyiapkan dua target (A dan B, lihat bagian 5). |
| **5. Training + CV** | 5-fold GroupKFold per film, membandingkan model A dan B. |
| **6. Evaluasi CV** | Menghitung MASE dan RMSLE out-of-fold, membandingkan dengan baseline, dan menampilkan MASE per horizon. |
| **7. Final fit & submission awal** | Melatih ulang di seluruh data latih, menampilkan feature importance, menulis `submission_v1.csv`. |
| **8. Tuning Optuna** | Mencari hyperparameter LightGBM model B dengan objective CV MASE. |
| **9. LightGBM tuned + seed** | Melatih LightGBM dengan parameter hasil tuning (seed saat ini: 2026). |
| **10. CatBoost (MAE)** | Melatih CatBoost dengan loss MAE pada target yang sama dengan model B. |
| **11. Blend** | Mencari bobot blend optimal dari MASE out-of-fold, lalu menampilkan tabel perbandingan semua model. |
| **12. Final fit semua model** | Melatih ulang semua model, memprediksi test, dan menulis `submission.csv`. |
| **13. Ide lanjutan** | Saran pengembangan berikutnya. |

## 5. Konsep kunci

**Window D1-D3 sebagai pengganti rolling window.** Untuk tiap (bioskop, film), history awal diringkas menjadi fitur
(`h_mean`, `h_trend`, `h_last`, dst.). Satu model dipakai untuk semua horizon, dengan `horizon` sebagai fitur.

**Metadata film menggantikan nama film.** Karena film test umumnya baru, film diwakili oleh atributnya.
Film dengan pemeran/kru mirip akan punya vektor SVD yang mirip. Film yang tidak ada di `movies.csv` ditandai `has_meta = 0`.

**MASE dan skalanya.** MASE = rata-rata `|y − ŷ| / skala`, dengan skala = rata-rata selisih absolut antar hari
berurutan pada history D1-D3 seri itu (naive one-step). Untuk seri dengan 1 hari history, skala diisi dari rasio median
seri lain × rata-rata history (lantai 1 tiket). *Ini asumsi kita; ganti `mase_scale` di langkah 4d jika panitia memakai definisi lain.*

**Dua jenis target:**
- **A (log-L2):** `log1p(y) − log1p(h_mean)` dengan loss kuadrat. Bagus untuk RMSLE.
- **B (L1 skala MASE):** `(y − h_mean) / skala` dengan loss L1. Ini persis mengoptimalkan MASE, dan menjadi model terbaik di CV.

**Validasi meniru kondisi test.** GroupKFold dikelompokkan per film, jadi film di fold validasi tidak pernah muncul
di fold latih (sama seperti film baru di test). Prediksi diberi lantai 1 tiket karena di train tiket minimal 1.

## 6. Hasil CV (pipeline langkah 1-7)

| Model | MASE | RMSLE |
|---|---|---|
| Baseline: ulangi rata-rata D1-D3 | 3.739 | 0.966 |
| A) LightGBM log-L2 | 3.523 | 0.735 |
| **B) LightGBM L1 (dioptimalkan untuk MASE)** | **3.104** | 0.839 |

Error naik dari horizon 1 (MASE ≈ 2.2) ke horizon 7 (≈ 4.4), sesuai harapan. Angka MASE di atas 3 bukan berarti model
jelek: skala dari 2-3 hari history kecil dan berisik. Yang penting adalah perbandingannya dengan baseline.

Hasil langkah 8-12 (Optuna, CatBoost, blend) akan muncul saat notebook dijalankan penuh.

## 7. Output

| File | Isi |
|---|---|
| `submission_v1.csv` | Prediksi dari model terbaik langkah 7 (LightGBM). |
| `submission.csv` | Prediksi akhir. Berisi hasil blend jika CV MASE-nya lebih baik dari v1, jika tidak sama dengan v1. |

## 8. Cara menjalankan

1. Taruh 7 CSV dalam satu folder dan atur `DATA_DIR` di cell konfigurasi.
2. Install library: `pip install pandas numpy matplotlib scikit-learn lightgbm catboost optuna scipy`.
3. Jalankan notebook `.ipynb` secara berurutan (atau `.py` cell per cell di VS Code).
4. Atur `N_TRIALS` dan `TUNE_TIMEOUT` di langkah 8 sesuai kekuatan mesin (±1 menit per trial pada 1 core).

## 9. Catatan dan keterbatasan

- Early stopping memakai fold validasi yang sama dengan yang dinilai, jadi skor CV sedikit optimistis. Hasilnya tetap valid untuk membandingkan model, tetapi bukan angka absolut untuk leaderboard.
- Karena `SEEDS = [2026]` hanya satu seed, tidak ada seed averaging; `SEED` global masih 42.
- Langkah 10-12 (CatBoost, blend, final fit) belum diuji end-to-end pada data.