"""Preprocessing (PIC: Orang 1, task D-02 s.d. D-05).

Diisi setelah data Kaggle di-EDA. Semua transformer di sini wajib punya
`fit(X, y=None)`, `transform(X)`, dan `fit_transform(X, y=None)`, dan
statistiknya (mean, modus, kategori, komponen PCA, dll.) HANYA dihitung
dari data train, sesuai spek: preprocessing train dan test terpisah.
Dengan kontrak ini, pipeline bisa langsung dipasang ke
`src.evaluation.validation.cross_validate(preprocessor=...)`.
"""
