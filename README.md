# IF3070_GXX_NamaKelompok

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027: Supervised Learning.

1. **Klasifikasi** situs phishing (fitur URL, teks, konten halaman)
2. **Regresi** rating pemain sepak bola (fitur profil, atribut teknis, atribut kiper)

> README ini masih kerangka dari scaffold (S-01). Versi final ditulis Orang 5.

## Struktur repo

```
src/
├── config.py               # SEED, path data/output, set_seed()
├── models/
│   ├── base.py             # BaseModel / BaseClassifier / BaseRegressor (kontrak semua model)
│   ├── dtl_c45.py          # Orang 2
│   ├── logistic_regression.py  # Orang 3
│   ├── naive_bayes.py      # Orang 4
│   └── linear_regression.py    # Orang 5
├── preprocessing/          # Orang 1 (cleaning, encoding, scaling, imbalance, feature selection, PCA)
└── evaluation/
    ├── metrics.py          # metrics klasifikasi & regresi (NumPy, sudah dites == sklearn)
    ├── validation.py       # split, KFold, StratifiedKFold, cross_validate tanpa leakage
    └── compare.py          # tabel & grafik banding scratch vs sklearn
docs/                       # laporan PDF
output/                     # model tersimpan, submission, figure
data/                       # CSV Kaggle (tidak di-commit, lihat data/README.md)
tests/                      # sanity test harness
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                      # harus 20 passed
```

## Kontrak model (wajib untuk semua implementasi from scratch)

- Hyperparameter = argumen `__init__`, disimpan dengan nama yang sama.
- Atribut hasil training pakai akhiran underscore: `coef_`, `tree_`, `classes_`.
- `fit(X, y)` return `self`; `predict(X)` return `np.ndarray` 1D.
- Classifier meng-override `predict_proba(X)` -> `(n_samples, n_classes)` urut `classes_`.
- Save/load sudah ada di base class: `model.save(path)` dan `NamaKelas.load(path)`.
- Di dalam implementasi from scratch hanya boleh pakai library hitungan (NumPy, dsb.).
- Kalau mengadaptasi dari internet, cantumkan sumbernya sebagai komentar di kode.

## Cara evaluasi model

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

## Pembagian tugas

| Orang | Bagian |
|---|---|
| 1 | Setup, data (EDA s.d. PCA), Kaggle, notebook final |
| 2 | Decision Tree C4.5, release & pengumpulan |
| 3 | Logistic Regression, form Generative AI |
| 4 | Naive Bayes, cost-sensitive, rakit laporan |
| 5 | Linear Regression, folder output, README |
