# 📊 Analisis Pola Pembelian Produk Menggunakan Algoritma Apriori
### Studi Kasus: Warung Es Durian Nanda

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-Unit%20Tested-0A9EDC?logo=pytest&logoColor=white)

Proyek penambangan data (*Data Mining*) untuk mengidentifikasi pola kombinasi pembelian menu pelanggan (*Market Basket Analysis*) pada **Warung Es Durian Nanda** menggunakan **Algoritma Apriori** dan **Association Rule Mining** yang diimplementasikan **dari nol (*from scratch*)** dengan Python murni dan Pandas tanpa pustaka instan (*black-box* seperti `mlxtend`).

Proyek ini disusun mengikuti metodologi **CRISP-DM** (*Business Understanding, Data Understanding, Data Preparation, Modeling, Evaluation,* hingga *Deployment*) pada mata kuliah **INF11121 Penambangan Data** — Program Studi Teknik Informatika, Fakultas Teknik dan Teknologi Kemaritiman, Universitas Maritim Raja Ali Haji.

---

## 👥 Tim Penyusun

| NIM | Nama Anggota | Peran |
| :---: | :--- | :---: |
| **2401020108** | **M. Adriansyah** | Ketua Tim |
| **2401020128** | **Velano Esbi Parsaoran Gultom** | Anggota |
| **2401020106** | **Arif Himawan Aulady** | Anggota |
| **2401020118** | **Grantly M.P.M Nainggolan** | Anggota |
| **2401020127** | **Fares Ibra Rinaldi Kaban** | Anggota |

---

## 🖥️ Tampilan Aplikasi (Streamlit)

### 1. Dashboard Eksekutif & Ringkasan Hasil Apriori
![Dashboard Aplikasi](docs/screenshots_final/app_01_dashboard.png)

### 2. Simulasi Keranjang Pesanan & Rekomendasi Kasir (*Cross-Selling*)
![Simulasi Rekomendasi Kasir](docs/screenshots_final/app_02_simulasi_kasir.png)

---

## ✨ Fitur Utama

- **Implementasi Algoritma Apriori *From Scratch***: Proses pembentukan kandidat (*Join*), pemangkasan subset (*Prune*), perhitungan *Frequent Itemset* ($L_1, L_2, \dots, L_k$), dan *Association Rules* dibangun secara transparan beserta rincian perhitungan matematis *step-by-step*.
- **Metrik Evaluasi Lengkap**: Mengukur setiap aturan asosiasi $X \rightarrow Y$ menggunakan **Support**, **Confidence**, **Lift**, **Leverage**, dan **Conviction**.
- **Validasi Stabilitas *Hold-out* Kronologis (70% : 30%)**: Menguji konsistensi aturan yang ditemukan pada data latih terhadap transaksi periode berikutnya (data uji).
- **Dashboard Interaktif Berbasis CRISP-DM**: Dilengkapi pengaturan parameter dinamis (*Minimum Support*, *Minimum Confidence*, *Minimum Lift*, ukuran maksimum itemset, dan opsi *preprocessing*), visualisasi interaktif Plotly, serta dukungan unggah dataset baru (`.csv` / `.xlsx`).
- **Simulasi Rekomendasi Kasir**: Memungkinkan kasir memilih menu pesanan pelanggan dan langsung memperoleh rekomendasi menu tambahan (*upselling* / *bundling*) berbasis aturan asosiasi dan peluang historis.
- **Ekspor Laporan Multi-Sheet**: Menghasilkan buku kerja Excel (`Hasil_Analisis_Apriori.xlsx`) yang merangkum seluruh tahapan mulai dari kualitas data, EDA, kandidat & *frequent itemset*, aturan asosiasi, hingga evaluasi *hold-out*.

---

## 📈 Ringkasan Dataset & Hasil Analisis

- **Periode Transaksi**: 31 Agustus 2026 – 8 November 2026 (70 hari berturut-turut)
- **Total Nota Awal**: `1.469` nota fisik (`8.973` porsi terjual dari `35` jenis menu)
- **Transaksi Valid Dianalisis ($\ge 2$ jenis menu)**: `1.295` transaksi
- **Parameter Default**: *Min. Support* = `5%`, *Min. Confidence* = `50%`, *Min. Lift* = `1,00`
- **Hasil Pemodelan Itemset**: `391` kandidat diperiksa $\rightarrow$ **`67` Frequent Itemset** lolos ($L_1 = 26$, $L_2 = 39$, $L_3 = 2$)
- **Hasil Aturan Asosiasi**: Dari `90` kandidat aturan, diperoleh **`12` aturan asosiasi valid** (dengan `62,5%` aturan latih terbukti stabil pada pengujian *hold-out* 70:30)

### Contoh Aturan Asosiasi Terkuat

| No | Antecedent ($X$) | Consequent ($Y$) | Support | Confidence | Lift |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Laksa Kuah | Es Teler Durian | 8,65% | 68,71% | 1,11 |
| 2 | Pisang Coklat Keju | Es Teler Durian | 7,95% | 67,76% | 1,09 |
| 3 | Ayam Bakar+Nasi | Es Teler Durian | 7,10% | 64,34% | 1,03 |
| 4 | Bakwan | Es Teler Durian | 14,36% | 63,92% | 1,03 |
| 5 | Kentang Goreng | Es Teler Durian | 7,57% | 63,64% | 1,02 |
| 6 | Es Teler Durian + Ayam Cabe Hijau+Nasi | Air Putih/Es Kosong | 5,25% | 53,97% | 1,93 |
| 7 | Kentang Goreng | Es Durian | 6,41% | 53,90% | 1,20 |
| 8 | Laksa Kuah | Es Durian | 6,56% | 52,15% | 1,16 |

> **Insight Bisnis Utama:** Pelanggan yang memesan hidangan berkuah hangat (*Laksa Kuah*, *Tekwan*), menu nasi, maupun camilan (*Bakwan*, *Kentang Goreng*, *Pisang Coklat Keju*) memiliki kecenderungan kuat (**50% – 68,71%**) memesan **Es Teler Durian** atau **Es Durian** sebagai hidangan penutup, sehingga sangat potensial dijadikan paket *bundling* hemat.

---

## 📂 Struktur Direktori

```text
project_apriori_es_durian_nanda/
├── app.py                      # Aplikasi web interaktif berbasis Streamlit
├── config.py                   # Konfigurasi parameter Apriori, path, & identitas proyek
├── run_pipeline.py             # Skrip CLI untuk menjalankan pipeline & ekspor Excel
├── penjelasan_algoritma.py     # Skrip demonstrasi cara kerja algoritma step-by-step
├── requirements.txt            # Daftar dependensi pustaka Python
├── pytest.ini                  # Konfigurasi pengujian unit (Pytest)
├── data/
│   ├── Rekap_Nota_Mentah.csv   # Dataset rekapitulasi 1.469 nota transaksi mentah (CSV)
│   ├── Data_Siap_Mining.csv    # Dataset transaksi biner siap mining (CSV)
│   ├── Mentah_2401020108.xlsx  # Dataset nota transaksi mentah (Excel)
│   ├── SiapMining_2401020108.xlsx # Dataset transaksi siap mining (Excel)
│   └── output/                 # Hasil ekspor laporan Excel (Hasil_Analisis_Apriori.xlsx)
├── src/
│   ├── data_loader.py          # Pembacaan dataset CSV dan Excel (.xlsx/.xlsm)
│   ├── preprocessing.py        # Validasi kualitas data, seleksi >= 2 produk, & binerisasi
│   ├── eda.py                  # Statistik deskriptif & distribusi transaksi harian
│   ├── apriori.py              # Implementasi Join, Prune, & pencarian Frequent Itemset
│   ├── association_rules.py    # Pembentukan aturan asosiasi, metrik, & interpretasi bisnis
│   ├── evaluation.py           # Evaluasi stabilitas aturan dengan skema hold-out
│   ├── visualization.py        # Grafik interaktif berbasis Plotly
│   ├── export_results.py       # Pembuatan laporan multi-sheet Excel & CSV
│   └── pipeline.py             # Orkestrasi end-to-end seluruh tahapan analisis
├── tests/                      # Unit tests untuk menguji akurasi algoritma & pipeline
└── docs/                       # Dokumentasi teknis & screenshot aplikasi
```

---

## 🚀 Instalasi & Cara Menjalankan

### 1. Clone Repositori & Masuk ke Folder Proyek
```bash
git clone https://github.com/Adriansyah36/ANALISIS-POLA-PEMBELIAN-PRODUK-PADA-WARUNG-ES-DURIAN-NANDA-MENGGUNAKAN-ALGORITMA-APRIORI.git
cd ANALISIS-POLA-PEMBELIAN-PRODUK-PADA-WARUNG-ES-DURIAN-NANDA-MENGGUNAKAN-ALGORITMA-APRIORI
```

### 2. Buat Virtual Environment (Opsional namun Disarankan)
```bash
python -m venv .venv
# Aktivasi di Windows:
.venv\Scripts\activate
# Aktivasi di macOS / Linux:
source .venv/bin/activate
```

### 3. Instal Dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi Web Streamlit
```bash
streamlit run app.py
```
Aplikasi akan terbuka otomatis di peramban pada alamat `http://localhost:8501`.

### 5. Perintah Tambahan (CLI & Pengujian)
- **Menjalankan pipeline analisis & ekspor langsung ke Excel** (`data/output/Hasil_Analisis_Apriori.xlsx`):
  ```bash
  python run_pipeline.py
  ```
- **Menampilkan penjelasan tahapan algoritma di terminal**:
  ```bash
  python penjelasan_algoritma.py
  ```
- **Menjalankan pengujian unit (*unit tests*)**:
  ```bash
  pytest
  ```

---

## 📜 Lisensi & Kredit

Dikembangkan untuk keperluan akademik dan solusi mitra UMKM pada mata kuliah **INF11121 Penambangan Data (Semester Ganjil 2026/2027)** — Program Studi Teknik Informatika, Universitas Maritim Raja Ali Haji.
