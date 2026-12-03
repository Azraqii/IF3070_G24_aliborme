# output/

Semua file di folder ini dihasilkan otomatis waktu notebook dijalankan (Run All). Kalau ada yang hilang, cukup jalankan ulang notebook yang bersangkutan.

| Lokasi | Isi | Dihasilkan oleh |
|---|---|---|
| `figures/klasifikasi_*.png` | grafik task klasifikasi | `src/notebook_klasifikasi.ipynb` |
| `figures/regresi_*.png` | grafik task regresi | `src/notebook_regresi.ipynb` |
| `models/*.pkl` | model from scratch yang sudah di-train, load dengan `NamaKelas.load(path)` | kedua notebook |
| `submissions/*.csv` | file submission Kaggle (`id`, `target`) | bagian Kaggle Submission di kedua notebook |
| `ablation_*.csv` | hasil ablation keputusan preprocessing (CV 5-fold) | bagian Preparation Pipeline di kedua notebook |
| `dtl_cv_results.csv` | hasil cross-validation hyperparameter C4.5 | `src/notebook_klasifikasi.ipynb` |

## Klasifikasi (phishing)

**Data understanding dan preprocessing**

| File | Isi |
|---|---|
| `figures/klasifikasi_distribusi_target.png` | distribusi kelas target |
| `figures/klasifikasi_missing_values.png` | jumlah missing value per kolom |
| `figures/klasifikasi_korelasi_top15_target.png` | 15 feature dengan korelasi terbesar terhadap target |
| `figures/klasifikasi_heatmap_korelasi_fitur_top12.png` | heatmap korelasi antar feature |
| `figures/klasifikasi_histogram_fitur_skewed.png` | histogram feature yang sangat miring |
| `figures/klasifikasi_log1p_winsorize_sebelum_sesudah.png` | sebelum vs sesudah log1p dan winsorize |
| `figures/klasifikasi_pca_explained_variance.png` | explained variance PCA |
| `figures/klasifikasi_ablation_roc_auc.png` | ablation preprocessing (ROC AUC) |

**Decision Tree C4.5**

| File | Isi |
|---|---|
| `figures/klasifikasi_dtl_c45_top3.png`, `figures/klasifikasi_dtl_c45_top5.png` | gambar percabangan tree (top-3 dan top-5) |
| `figures/klasifikasi_dtl_vs_sklearn.png` | perbandingan C4.5 scratch vs sklearn |
| `models/dtl_c45.pkl` | model C4.5 |
| `submissions/submission_klasifikasi_c45.csv` | rev0: submission Kaggle klasifikasi C4.5 (CV AUC 0,9682, Kaggle 0,97026) |
| `submissions/submission_klasifikasi_rev1_logreg_elasticnet.csv` | rev1, **submission final klasifikasi**: LogReg Elastic Net C=0,1 (CV AUC 0,9823, Kaggle 0,98210). Notebook menghasilkan isi yang sama sebagai `submission_klasifikasi_logreg.csv` |
| `submissions/submission_klasifikasi_rev3_bagging_c45_logreg.csv` | rev3, eksperimen (ensemble, tidak dipilih sebagai final): 0,8 Bagging C4.5 + 0,2 LogReg (CV AUC 0,9906, Kaggle 0,98947) |
| `models/bagged_c45.pkl` | model Bagging C4.5 (60 pohon), eksperimen rev3 |

**Logistic Regression**

| File | Isi |
|---|---|
| `logreg_cv_results.csv`, `logreg_search_log.csv` | hasil CV dan jejak hill climbing 20 konfigurasi |
| `logreg_holdout_results.csv`, `logreg_vs_sklearn.csv` | evaluasi `val_set` dan perbandingan dengan sklearn |
| `logreg_fine_tuning_cv.csv`, `logreg_followup*_cv.csv`, `logreg_nested_cv.csv` | eksperimen fine-tuning setelah submission pertama (tidak mengubah model akhir) |
| `figures/klasifikasi_logreg_cv.png`, `figures/klasifikasi_logreg_loss.png`, `figures/klasifikasi_logreg_confusion_matrix.png` | CV, kurva objective, confusion matrix |
| `models/logreg.pkl` + `models/logreg_preprocessor.pkl` | model `train_set` dan pipeline-nya |
| `models/logreg_full_train.pkl` + `models/logreg_full_train_preprocessor.pkl` | model `train.csv` penuh untuk submission |
| `logreg_logloss_training.mp4` | bonus video lintasan training, dibuat dengan `python -m src.evaluation.logreg_loss_video` |
| `submissions/submission_klasifikasi_logreg*.csv` (5 file) | submission eksperimen LogReg (baseline, L1, fine-tuned). Yang dipakai di riwayat revisi adalah `rev1` di atas |

**Naive Bayes**

| File | Isi |
|---|---|
| `nb_cv_results.csv`, `figures/klasifikasi_nb_vs_sklearn.png` | varian NB dan perbandingan dengan sklearn |
| `figures/klasifikasi_nb_graf.png` | bonus graf fitur dan kelas |
| `nb_cost_sensitive.csv`, `nb_cost_sensitive_final.csv`, `figures/klasifikasi_nb_cost_sensitive.png` | bonus cost-sensitive (model awal dan model akhir `var_smoothing=1e-7`) |
| `nb_optimizer_perbandingan.csv`, `figures/klasifikasi_nb_optimizer.png` | bonus random search vs grid search |
| `models/naive_bayes.pkl` | model akhir (`var_smoothing=1e-7`, `alpha=0.1`) |

**Evaluasi semua model dan error analysis**

| File | Isi |
|---|---|
| `klasifikasi_model_evaluation.csv`, `figures/klasifikasi_model_evaluation_roc.png` | CV dan `val_set` semua model, termasuk ensemble rev3 (eksperimen) |
| `figures/klasifikasi_error_analysis.png` | sebaran peluang dan kesalahan rev3 di `val_set` |

## Regresi (rating pemain)

**Data understanding dan preprocessing**

| File | Isi |
|---|---|
| `figures/regresi_distribusi_target.png` | distribusi rating |
| `figures/regresi_missing_values.png` | jumlah missing value per kolom |
| `figures/regresi_histogram_kolom_uang_asli_vs_log1p.png` | kolom uang sebelum vs sesudah log1p |
| `figures/regresi_atribut_kiper_bimodal.png` | atribut kiper: kiper vs non-kiper |
| `figures/regresi_korelasi_top15_target.png` | 15 feature dengan korelasi terbesar terhadap rating |
| `figures/regresi_target_per_kategori.png` | rating per kategori (posisi, tipe badan) |
| `figures/regresi_pca_explained_variance.png` | explained variance PCA |
| `figures/regresi_ablation_rmse.png` | ablation preprocessing (RMSE) |

**Linear Regression**

| File | Isi |
|---|---|
| `figures/regresi_linreg_learning_rate.png` | kurva loss untuk learning rate 0.01 dan 0.05 |
| `figures/regresi_linreg_loss_varian.png` | kurva loss varian GD, GD + L2, GD + L1 |
| `figures/regresi_linreg_cv_varian.png` | perbandingan varian dengan CV 5-fold |
| `figures/regresi_linreg_tuning_alpha.png` | pengaruh alpha L1/L2 terhadap RMSE |
| `figures/regresi_linreg_vs_sklearn.png` | scratch vs LinearRegression, Ridge, Lasso |
| `figures/regresi_linreg_pred_vs_actual.png` | predicted vs actual (scratch dan sklearn) |
| `figures/regresi_linreg_residual.png` | residual plot (scratch dan sklearn) |
| `models/linreg_gd.pkl` | model Linear Regression (gradient descent) |
| `submissions/submission_regresi_linreg_gd.csv` | rev0: Linear Regression GD global (CV RMSE 1,3359, Kaggle 1,36730) |
| `submissions/submission_regresi_rev1_linreg_per_posisi.csv` | rev1: Linear Regression per posisi (CV RMSE 0,4480, Kaggle 0,42733) |
| `submissions/submission_regresi_rev2_per_posisi_reduced_nan.csv` | rev2: rev1 + model tanpa kolom untuk atribut skill kosong (CV RMSE 0,4326, Kaggle 0,41444) |
| `submissions/submission_regresi_rev3_per_posisi_nan_klausul.csv` | rev3: rev2 + `klausul_pelepasan` kosong (CV RMSE 0,4256, Kaggle 0,41337) |
| `models/linreg_per_posisi.pkl` | model `SegmentedLinearRegression` rev3, load dengan `SegmentedLinearRegression.load(path)` |
| `figures/regresi_error_analysis.png` | residual out-of-fold rev3 dan RMSE per posisi |
