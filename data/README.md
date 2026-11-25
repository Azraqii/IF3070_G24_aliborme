# data/

Folder ini di-ignore Git, jadi file CSV Kaggle **tidak** ikut ke-commit. Download sendiri lalu taruh di sini dengan struktur berikut:

```
data/
├── classification/   # https://www.kaggle.com/competitions/t2-if3070-c-2026-2027
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
└── regression/       # https://www.kaggle.com/competitions/t2-if3070-r-2026-2027
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

Nama file menyesuaikan yang ada di Kaggle. Kalau beda, ubah di `src/config.py`.
