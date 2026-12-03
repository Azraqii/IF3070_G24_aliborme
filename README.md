# IF3070_G24_aliborme

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027: Supervised Learning.
Kelompok 24 (aliborme)

Ada 2 task di tugas ini:

1. **Klasifikasi** situs phishing dari fitur URL, teks, dan konten halaman (Kaggle: *Tugas Besar 2 IF3070: Klasifikasi Phishing*, metrik ROC AUC).
2. **Regresi** rating pemain sepak bola dari fitur profil, atribut teknis, dan atribut kiper (Kaggle: *Tugas Besar 2 IF3070: Prediksi Bola*, metrik RMSE).

Model yang dibuat from scratch (cuma pakai NumPy buat perhitungan):

| Task | Model | File |
|---|---|---|
| Klasifikasi | Decision Tree Learning C4.5 | `src/models/dtl_c45.py` |
| Klasifikasi | Logistic Regression (L1, L2, Elastic Net) | `src/models/logistic_regression.py` |
| Klasifikasi | Naive Bayes | `src/models/naive_bayes.py` |
| Regresi | Linear Regression (gradient descent, L1, L2, normal equation) | `src/models/linear_regression.py` |

Semua model dibandingkan dengan versi scikit-learn di notebook. Model submission final Kaggle:

| Task | Model submission final | File |
|---|---|---|
| Klasifikasi | Logistic Regression Elastic Net tunggal (C=0,1, l1_ratio=0,5) | `src/models/logistic_regression.py` |
| Regresi | Linear Regression per posisi + model tanpa kolom untuk nilai kosong (`SegmentedLinearRegression`) | `src/models/segmented_regression.py` |

Spesifikasi hanya membolehkan KNN, DTL, Logistic Regression, dan Naive Bayes from scratch **tanpa ensemble** untuk leaderboard. Eksperimen 0,8 × Bagging 60 pohon C4.5 (`src/models/bagging.py`) + 0,2 × Logistic Regression mencapai CV 0,9906 dan public 0,98947, tetapi karena termasuk ensemble, eksperimen itu tidak dipilih sebagai submission final.

## Hasil Kaggle

| Task | Revisi final | CV 5-fold | Public leaderboard |
|---|---|---|---|
| Klasifikasi (ROC-AUC) | rev1, `submission_klasifikasi_logreg.csv` (= `submission_klasifikasi_rev1_logreg_elasticnet.csv`) | 0,9823 | 0,98210 |
| Regresi (RMSE) | rev3, `submission_regresi_rev3_per_posisi_nan_klausul.csv` | 0,4256 | 0,41337 |

Riwayat semua revisi ada di bagian Kaggle Submission kedua notebook dan di `output/README.md`.

## Struktur repo

```
src/
├── config.py                   # SEED, path data/output, set_seed()
├── models/                     # model from scratch (lihat tabel di atas)
│   └── base.py                 # BaseModel / BaseClassifier / BaseRegressor, termasuk save/load
├── preprocessing/              # cleaning, encoding, scaling, imbalance, feature selection, PCA
├── evaluation/
│   ├── metrics.py              # metrics klasifikasi & regresi (NumPy, sudah dites == sklearn)
│   ├── validation.py           # split, KFold, StratifiedKFold, cross_validate tanpa leakage
│   └── compare.py              # tabel & grafik banding scratch vs sklearn
├── notebook_klasifikasi.ipynb  # notebook pengerjaan task klasifikasi
└── notebook_regresi.ipynb      # notebook pengerjaan task regresi
data/                           # CSV Kaggle (tidak di-commit, lihat data/README.md)
docs/                           # laporan PDF
output/                         # hasil run: gambar, model tersimpan, file submission (lihat output/README.md)
tests/                          # unit test harness, preprocessing, dan model
```

## Setup

Dibutuhkan Python 3.10 atau lebih baru (dikembangkan dengan Python 3.13).

```bash
git clone https://github.com/Azraqii/IF3070_G24_aliborme.git
cd IF3070_G24_aliborme

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Dataset tidak ikut di-commit. Download dari halaman *Data* kedua kompetisi Kaggle, lalu taruh di `data/` dengan struktur berikut (detail di `data/README.md`):

```
data/
├── classification/   # train.csv, test.csv, sample_submission.csv
└── regression/       # train.csv, test.csv, sample_submission.csv
```

Cek dulu semua test jalan:

```bash
python -m pytest -q              # semua test harus passed
```

## Cara menjalankan

1. Jalankan Jupyter dari folder root repository:
   ```bash
   jupyter notebook
   ```
2. Buka `src/notebook_klasifikasi.ipynb` atau `src/notebook_regresi.ipynb`.
3. Jalankan semua cell (**Restart & Run All**).

Hasil run disimpan ke `output/`:

- `output/figures/`: semua grafik (EDA, perbandingan model, plot evaluasi)
- `output/models/`: model from scratch yang sudah di-train (`.pkl`)
- `output/submissions/`: file submission Kaggle (`id`, `target`)

Seed dikunci di `src/config.py` (`SEED = 42`), jadi hasil run ulang sama dengan submission Kaggle.

Video bonus Logistic Regression (`output/logreg_logloss_training.mp4`) dibuat dengan skrip terpisah dari folder root:

```bash
python -m src.evaluation.logreg_loss_video
```

## Pembagian tugas

| NIM | Nama | Tugas |
|---|---|---|
| 18224010 | Gregory William Sutjipto | Naive Bayes (from scratch, save dan load, perbandingan sklearn), bonus cost-sensitive classification, bonus optimasi hyperparameter (random search), laporan, notebook |
| 18224067 | Bryant Azraqi Mohammad | Setup repository, data understanding dan preprocessing (cleaning sampai PCA), Kaggle submission, notebook final, training dan peningkatan model untuk Kaggle (Bagging C4.5 dan Linear Regression per posisi) |
| 18224068 | Tiffany Viriya Chu | Linear Regression (gradient descent, L1, L2, normal equation, perbandingan sklearn), folder output, README |
| 18224092 | Zahrah Nur Azizah | Logistic Regression (L1, L2, Elastic Net), form penggunaan Generative AI, training dan peningkatan model untuk Kaggle klasifikasi, bonus video Logistic Regression, laporan |
| 18224117 | Stephanie Mae | Decision Tree Learning C4.5, release |

## Catatan

Kontrak model (wajib untuk semua implementasi from scratch):

- Hyperparameter = argumen `__init__`, disimpan dengan nama yang sama.
- Atribut hasil training pakai akhiran underscore: `coef_`, `tree_`, `classes_`.
- `fit(X, y)` return `self`; `predict(X)` return `np.ndarray` 1D.
- Classifier meng-override `predict_proba(X)` -> `(n_samples, n_classes)` urut `classes_`.
- Save/load sudah ada di base class: `model.save(path)` dan `NamaKelas.load(path)`.
- Di dalam implementasi from scratch hanya boleh pakai library hitungan (NumPy, dsb.).
- Kalau mengadaptasi dari internet, cantumkan sumbernya sebagai komentar di kode.

Evaluasi dengan cross-validation:

```python
from src.config import set_seed
from src.evaluation import StratifiedKFold, cross_validate, CLASSIFICATION_METRICS

set_seed()
res = cross_validate(model, X_train, y_train,
                     cv=StratifiedKFold(5),
                     metrics=CLASSIFICATION_METRICS,
                     preprocessor=pipeline)   # di-fit ulang per fold, cuma di train fold
res.summary()
```
