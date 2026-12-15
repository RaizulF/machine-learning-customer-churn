# Laporan Proyek Machine Learning - Raizul Furkon

## Domain Proyek
Industri telekomunikasi termasuk salah satu sektor yang memiliki tingkat kompetisi yang tinggi. Pada sektor ini, pengeluaran biaya yang dikeluarkan untuk mendapatkan pelanggan baru  tercatat jauh lebih mahal daripada biaya untuk mempertahankan pelanggan lama. Menurut Ahmad et al. [1], biaya untuk mempertahankan pelanggan lama bisa sampai enam kali lipat. Kondisi tersebut mendorong perusahaan untuk lebih memprioritaskan upaya untuk mempertahankan pelanggan lama daripada menambah pelanggan baru. Salah satu tantangan utama yang dihadapi oleh perusahaan adalah mencegah pelanggan lama beralih atau berhenti menggunakan layanan. Kondisi ini umum dikenal dengan istilah customer churn.
Perusahaan yang tidak mampu untuk mengenali tanda-tanda pelanggan yang berpotensi “churn” sejak dini dapat berdampak pada menurunnya laba perusahaan dalam jumlah cukup besar. Penelitian oleh Ullah et al. [2] menunjukkan bahwa algoritma machine learning berbasis ensemble seperti Random Forest dapat mengklasifikasikan pelanggan yang berpotensi churn dengan akurasi yang baik. Dalam penelitian ini juga faktor-faktor dominan yang mendorong pelanggan berhenti berlangganan dapat diidentifikasi melalui aturan yang dihasilkan oleh Attribute Selected Classifier. Hasil penelitian tersebut sejalan dengan kajian komparatif yang dilakukan oleh Vafeiadis et al. [3] pada data pelanggan telekomunikasi yang menunjukkan bahwa penerapan boosting menghasilkan kinerja klasifikasi dan nilai F-measure yang lebih tinggi jika dibandingkan dengan mode tunggal konvensional.
Berdasarkan uraian di atas, pendekatan machine learning dengan model klasifikasi dapat dimanfaatkan oleh perusahaan untuk memprediksi pelanggan yang berpeluang berhenti berlangganan berdasarkan pola penggunaan layanan di masa lampau. Hasil prediksi ini kemudian dapat dijadikan sebagai dasar bagi tim pemasaran dalam merancang strategi untuk mempertahankan pelanggan.

[1]	A. K. Ahmad, A. Jafar, dan K. Aljoumaa, “Customer churn prediction in telecom using machine learning in big data platform,” Journal of Big Data, vol. 6, no. 28, 2019, doi: 10.1186/s40537-019-0191-6.
[2]	I. Ullah, B. Raza, A. K. Malik, S. U. L. Islam, S. W. O. N. Kim, dan M. Imran, “A Churn Prediction Model Using Random Forest : Analysis of Machine Learning Techniques for Churn Prediction and Factor Identification in Telecom Sector,” IEEE Access, vol. 7, hal. 60134–60149, 2019, doi: 10.1109/ACCESS.2019.2914999.
[3]	T. Vafeiadis, K. I. Diamantaras, G. Sarigiannidis, dan K. C. Chatzisavvas, “A comparison of machine learning techniques for customer churn prediction,” Simulation Modelling Practice and Theory, vol. 55, hal. 1–9, 2015, doi: https://doi.org/10.1016/j.simpat.2015.03.003.

## Business Understanding

### Problem Statements
Berdasarkan latar belakang yang telah dipaparkan di atas, rumusan masalah (problem statements) pada proyek ini adalah sebagai berikut:
1. Fitur apa saja yang paling berpengaruh terhadap keputusan pelanggan komunikasi untuk melakukan _churn_ (berhenti berlangganan)?
2. Bagaimana membangun model _machine learning_ yang mampu memprediksi pelanggan yang berpotensi _churn_ (berhenti berlangganan) dengan akurat pada data yang tidak seimbang?

### Goals
Tujuan dari proyek ini adalah:
1. Mengidentifikasi faktor-faktor utama yang memiliki korelasi kuat terhadap terjadinya _customer churn_.
2. Membangun model klasifikasi terbaik yang mampu mendeteksi adanya risiko _customer churn_ dengan nilai _F1-Score_ dan _Recall_ yang baik. 

### Solution statements
1. Membangun dan membandingkan 3 algoritma klasifikasi berbeda yaitu _Logistic Regression_, _Random Forest CLassifier_, dan _XGBoost Classifier_.
2. Menggunakan algoritma **SMOTE** (_Synthetic Minority Over-sampling Technique_) untuk menangani ketidakseimbangan kelas pada data latih (_train data_).
3. Melakukan optimasi model terbaik menggunakan **hyperparameter tuning** (GridSearchCV) untuk meningkatkan performa metrik evaluasi.

## Data Understanding
Dataset yang digunakan pada proyek ini adalah **Telecom Churn**. Dataset ini terdiri dari **3.333 baris** dan **11 kolom**. Dataset ini berisi mengenai laporan layanan telekomunikasi.
Sumber Dataset berasal dari Kaggle: [Customer Churn](https://www.kaggle.com/datasets/barun2104/telecom-churn)

### Variabel-variabel pada Telecom Customer Churn dataset adalah sebagai berikut:
- `Churn`: Variabel target (1 = pelanggan berhenti berlangganan, 0 = pelanggan bertahan).
- `AccountWeeks`: Lama pelanggan berlangganan dalam satuan minggu.
- `ContractRenewal`: Status pembaruan kontrak terbaru (1 = memperbarui kontrak, 0 = tidak).
- `DataPlan`: Kepemilikan paket data (1 = memiliki paket data, 0 = tidak).
- `DataUsage`: Rata-rata penggunaan data bulanan (dalam GB).
- `CustServCalls`: Jumlah panggilan yang dilakukan pelanggan ke layanan *customer service*.
- `DayMins`: Rata-rata durasi panggilan siang hari per bulan (dalam menit).
- `DayCalls`: Rata-rata jumlah panggilan siang hari per bulan.
- `MonthlyCharge`: Rata-rata tagihan bulanan pelanggan.
- `OverageFee`: Biaya tambahan terbesar dalam 12 bulan terakhir.
- `RoamMins`: Rata-rata durasi panggilan *roaming* (dalam menit).

## Exploratory Data Analysis (EDA)
Berdasarkan hasil eksplorasi data, didapatkan hal berikut:
1. Kondisi dataset bersih dari missing value dan data duplikat.
2. Dataset bertipe numerik (int dan float).
3. Dataset memiliki kelas target yang tidak seimbang (85,51% (2.850 sampel) berlabel 0 (tidak churn) dan hanya 14,49% (483 sampel) berlabel 1 (churn).
4. Berdasarkan pengecekan *outlier* menggunakan metode IQR dan visualisasi *boxplot*, ditemukan sejumlah nilai ekstrem pada beberapa fitur (terbanyak pada `CustServCalls` sebesar 8,01% dan `RoamMins` sebesar 1,38%). Seluruh *outlier* tersebut tetap dipertahankan dan tidak dihapus pada tahap *data preparation*, karena nilai ekstrem bisa menjadi sinyal kuat perilaku pelanggan yang berisiko *churn*.

## Data Preparation
1. Pemisahan Fitur dan Target: dataset dipisahkan menjadi variabel prediktor (`X`) dan variabel target (`y`) menggunakan `X = df.drop(columns=['Churn'])` (10 fitur prediktor) dan `y = df['Churn']` (1 variabel target). Tahap ini diperlukan agar algoritma dapat membedakan dengan jelas atribut masukan yang dipelajari dari label keluaran yang harus diprediksi.
2. Pembagian dataset: dataset dibagi menjadi 80% data train (2.666 sampel: 2.280 tidak churn, 386 churn) dan 20% data test (667 sampel: 570 tidak churn, 97 churn).
3. Standarisasi Fitur dan Penanganan data: data dilakukan proses Standarisasi menggunakan StandardScaler dan proses menaikkan data yang sedikit (oversampling) data menggunakan SMOTE yang dibungkus ke dalam ImbPipeline sehingga hanya berjalan di data latih (data latih menjadi 2.280 sampel per kelas, total 4.560 sampel).

## Modeling
Tahap ini mendeklarasikan tiga algoritma yang akan dibandingkan performanya.
1. Logistic Regression:
    - Cara Kerja: Memodelkan probabilitas kelas biner menggunakan fungsi sigmoid terhadap kombinasi linear fitur-fitur input.
    - Parameter: max_iter=1000, random_state=42.
    - Kelebihan: Cepat dilatih, ringan, dan mudah diinterpretasikan koefisiennya.
    - Kekurangan: Kurang optimal jika hubungan antara fitur dan target bersifat non-linear serta sensitif terhadap multikolinearitas.

2. Random Forest Classifier
    - Cara Kerja: Metode ensemble bagging yang membangun banyak decision tree secara paralel menggunakan sampel acak, lalu menentukan kelas akhir berdasarkan majority voting.
    - Parameter: n_estimators=100, random_state=42.
    - Kelebihan: Tahan terhadap overfitting, mampu menangkap pola non-linear, dan menyediakan skor feature importance.
    - Kekurangan: Membutuhkan komputasi lebih besar dibanding model linear.

3. XGBoost Classifier
    - Cara Kerja: Metode ensemble boosting yang membangun pohon keputusan secara sekuensial, di mana setiap pohon baru berfokus memperbaiki kesalahan prediksi dari pohon sebelumnya.
    - Parameter Baseline: n_estimators=100, learning_rate=0.1, max_depth=5, eval_metric='logloss', random_state=42.
    - Kelebihan: Performa sangat tinggi pada data tabular dan memiliki parameter regularisasi bawaan.
    - Kekurangan: Memiliki banyak hyperparameter sehingga sensitif terhadap konfigurasi jika tidak diuji secara hati-hati.
## hyperparameter tuning
Karena XGBoost Classifier memberikan performa baseline terbaik, dilakukan eksperimen hyperparameter tuning menggunakan `GridSearchCV` dengan `StratifiedKFold`(n_splits=5, shuffle=True, random_state=42) dan metrik optimasi f1 di dalam ImbPipeline. Ruang pencarian (param_grid) yang diuji mencakup:
    - n_estimators: [100, 200]
    - max_depth: [3, 5, 7]
    - learning_rate: [0.05, 0.1]
    - subsample: [0.8, 1.0]
    - colsample_bytree: [0.8, 1.0]-
    - min_child_weight: [1, 3]

Kombinasi parameter terbaik pada cross-validation yang diperoleh adalah colsample_bytree=1.0, learning_rate=0.05, max_depth=7, min_child_weight=3, n_estimators=100, dan subsample=0.8 dengan skor rata-rata Stratified 5-Fold CV F1-Score sebesar 0,7414.
## Evaluation
### Metrik Evaluation
Karena dataset bersifat imbalanced, penggunaan Accuracy saja akan menyesatkan. Oleh karena itu, evaluasi difokuskan pada metrik berikut:

1. Precision: Proporsi prediksi churn yang benar-benar churn, dihitung dengan TP / (TP + FP).

2. Recall: Proporsi pelanggan yang benar-benar churn yang berhasil dideteksi oleh model, dihitung dengan TP / (TP + FN). Metrik ini penting agar perusahaan tidak melewatkan pelanggan berisiko.

3. F1-Score: Rata-rata harmonik dari Precision dan Recall, dihitung dengan 2 x (Precision x Recall)/(Precision + Recall).

4. ROC-AUC: Mengukur kemampuan model dalam membedakan antara kelas positif dan negatif di berbagai ambang keputusan (threshold).

### Hasil evaluasi model
![Hasil evaluasi akhir](https://drive.google.com/thumbnail?id=1rmFDgz8ZHOFPtFWlWSb0BNJ1Hh9bWuV3&sz=w1000)
Berdasarkan gambar di atas, **XGBoost (Baseline)** dipilih sebagai model akhir karena memberikan keseimbangan performa terbaik pada data uji dengan F1-Score tertinggi (**0,6633**), Precision tertinggi (**0,6566**), Accuracy tertinggi (**0,9010**), serta Recall sebesar **0,6701**, meskipun versi *tuned* sedikit unggul pada ROC-AUC (**0,8605**).
Pada eksperimen tuning, XGBoost (Tuned) memang mencatat ROC-AUC tertinggi (0,8605), tetapi memperoleh F1-Score sedikit lebih rendah (0,6465) dibandingkan versi baseline (0,6633). Secara absolut, selisih tersebut hanya berasal dari perbedaan 1 True Positive (64 vs 65 dari 97 pelanggan churn) dan 3 False Positive (37 vs 34). Oleh karena itu, XGBoost (Baseline) dipilih secara objektif sebagai model akhir.

**---Ini adalah bagian akhir laporan---**
