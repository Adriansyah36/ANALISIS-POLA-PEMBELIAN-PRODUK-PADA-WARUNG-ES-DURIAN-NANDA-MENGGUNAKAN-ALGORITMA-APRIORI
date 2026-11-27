# DRAF LAPORAN AKHIR PROJECT PENAMBANGAN DATA (`FinPD_2401020108.pdf`)

> **Petunjuk Penggunaan:** Dokumen ini disusun persis mengikuti struktur **FORMAT LAPORAN AKHIR** pada RTM `INF11121 Penambangan Data Ganjil 2026/2027` (Halaman 4–6). Salin ke Microsoft Word, lengkapi foto dokumentasi lapangan & *screenshot* aplikasi pada bagian Lampiran, lalu ekspor ke PDF dengan nama **`FinPD_2401020108.pdf`**.

---

## HALAMAN JUDUL

**LAPORAN AKHIR PROJECT PENAMBANGAN DATA**  
**Analisis Pola Pembelian Produk pada Warung Es Durian Nanda Menggunakan Algoritma Apriori**

- **Ketua :** 2401020108 – M. Adriansyah
- 2401020128 – Velano Esbi Parsaoran Gultom
- 2401020127 – Farez Ibra Rinaldi Kaban
- 2401020118 – Grantly M.P.M Nainggolan
- 2401020106 – Arif Himawan Aulady

**Teknik Informatika**  
**Fakultas Teknik dan Teknologi Kemaritiman**  
**Universitas Maritim Raja Ali Haji**  
**2026**

---

## BAB I BUSINESS UNDERSTANDING

### I.1 Latar Belakang
Warung Es Durian Nanda merupakan usaha kuliner masyarakat yang menyajikan 35 jenis menu makanan dan minuman, meliputi hidangan penutup berbahan dasar durian (*Es Durian*, *Es Teler Durian*, *Sop Durian*), aneka minuman, makanan berat (*Ayam Cabe Hijau+Nasi*, *Ayam Goreng Kari+Nasi*, *Ayam Bakar+Nasi*, *Laksa Kuah*, *Tekwan*, *Soto Ayam*), serta camilan (*Bakwan*, *Kentang Goreng*, *Pisang Coklat Keju*). Berdasarkan keterangan narasumber mitra (**Ibu/Bapak Nanda**, selaku **Pemilik/Pengelola Warung Es Durian Nanda**), pencatatan penjualan harian telah terdokumentasi melalui nota fisik pemesanan pelanggan. Selama periode 31 Agustus 2026 hingga 8 November 2026 terkumpul sebanyak **1.469 nota transaksi**, namun arsip tersebut belum diolah untuk menggali informasi kebiasaan belanja pelanggan.

### I.2 Permasalahan
Permasalahan utama yang dihadapi mitra pemilik data adalah belum diketahuinya kombinasi menu produk yang sering dibeli bersamaan dalam satu transaksi oleh pelanggan. Akibatnya, pemilik warung belum memiliki dasar kuantitatif yang terukur dalam menyusun paket menu hemat (*bundling*), menentukan strategi promosi silang (*cross-selling* / rekomendasi kasir), serta memperkirakan kebutuhan stok menu pendamping harian.

### I.3 Tujuan Penambangan Data
Tujuan proyek penambangan data ini adalah:
1. Mengidentifikasi produk dan kombinasi produk (*frequent itemset*) yang paling sering dibeli pelanggan pada Warung Es Durian Nanda menggunakan **Algoritma Apriori**.
2. Membentuk aturan asosiasi (*association rules*) $X \rightarrow Y$ yang memenuhi batas minimum *Support*, *Confidence*, dan *Lift* serta mengukurnya dengan *Leverage* dan *Conviction*.
3. Menguji tingkat kestabilan aturan yang ditemukan menggunakan validasi *hold-out* kronologis (70% data latih : 30% data uji).
4. Mengembangkan produk aplikasi interaktif berbasis Python dan Streamlit yang memudahkan pemilik usaha meninjau pola pembelian serta menganalisis data nota periode berikutnya.

### I.4 Lini Waktu Pelaksanaan (Gantt Chart & PIC)

| No | Item Kegiatan Utama | Minggu Pelaksanaan | PIC (Penanggung Jawab Penuh) |
| :--- | :--- | :--- | :--- |
| 1 | Survei mitra, wawancara narasumber, & perumusan masalah (*Proposal*) | Minggu 2 – 4 (Sep 2026) | M. Adriansyah (2401020108) |
| 2 | Pengumpulan & digitasi 1.469 nota fisik ke tabel rekapitulasi | Minggu 5 – 9 (Sep – Nov 2026) | Velano Esbi P. Gultom (2401020128) |
| 3 | *Exploratory Data Analysis* (EDA) & *Preprocessing* data transaksi | Minggu 10 – 11 (Nov 2026) | Farez Ibra Rinaldi Kaban (2401020127) |
| 4 | Pemodelan Algoritma Apriori & perhitungan buku kerja Excel | Minggu 11 – 12 (Nov 2026) | Grantly M.P.M Nainggolan (2401020118) |
| 5 | Pengembangan aplikasi Streamlit, pengujian unit, & evaluasi *hold-out* | Minggu 12 – 13 (Nov 2026) | Arif Himawan Aulady (2401020106) |
| 6 | Penyusunan laporan akhir (`FinPD_2401020108.pdf`) & persiapan presentasi | Minggu 13 – 14 (Nov 2026) | M. Adriansyah (2401020108) |

---

## BAB II DATA UNDERSTANDING

### II.1 Teknik Pengumpulan Data
Data dikumpulkan secara langsung dari arsip nota penjualan harian milik mitra Warung Es Durian Nanda mulai tanggal **31 Agustus 2026 s.d. 8 November 2026** (70 hari kalender berturut-turut tanpa tanggal terlewat). Setiap lembar nota fisik direkap ke dalam tabel matriks transaksi (`REKAP NOTA`), di mana satu baris merepresentasikan satu nomor nota (`N001` s.d. `N1469`) dan 35 kolom produk berisi jumlah porsi yang dipesan.

### II.2 Jenis Data
1. **`Tanggal`**: Data temporal (*date*), mencatat tanggal transaksi (`2026-08-31` s.d. `2026-11-08`).
2. **`Hari`**: Data kategorikal berskala nominal (*Senin* s.d. *Minggu*).
3. **`Kode Nota`**: Data kategorikal pengenal unik (*identifier*, `N001`–`N1469`).
4. **35 Atribut Menu Produk**: Pada data mentah bertipe **numerik diskrit (skala rasio)** berupa kuantitas porsi pesanan (`0` s.d. `22`). Pada tahap pemodelan asosiasi ditransformasikan menjadi **atribut biner asimetris** (`1` = dibeli, `0` = tidak dibeli), karena kemunculan produk (`1`) jauh lebih bermakna dibanding ketidakmunculan (`0`).

### II.3 Exploratory Data Analysis (EDA)
Berdasarkan seluruh **1.469 nota awal**:
- **Total Kuantitas Terjual:** `8.973` porsi dari `35` jenis menu.
- **Statistik Jumlah Jenis Produk per Nota:** Rata-rata = `3,90` jenis menu; Median = `3,00`; Modus = `3`; Standar Deviasi = `2,28`; Minimum = `1`; Kuartil 1 ($Q_1$) = `2`; Kuartil 3 ($Q_3$) = `5`; Maksimum = `16` jenis menu.
- **Statistik Total Kuantitas Porsi per Nota:** Rata-rata = `6,11` porsi; Median = `5,00`; Modus = `4`; Standar Deviasi = `4,59`; Minimum = `1`; Maksimum = `39` porsi (`N426`).
- **5 Produk Paling Sering Dibeli (dari 1.469 nota):**
  1. *Es Teler Durian* — `898` nota (`61,13%`), total `1.909` porsi.
  2. *Es Durian* — `621` nota (`42,27%`), total `1.011` porsi.
  3. *Air Putih/Es Kosong* — `362` nota (`24,64%`), total `695` porsi.
  4. *Bakwan* — `291` nota (`19,81%`), total `518` porsi.
  5. *Air Mineral* — `272` nota (`18,52%`), total `422` porsi.
- **Sebaran Jenis Produk per Nota:** Terdapat `174` nota (`11,84%`) yang hanya membeli 1 jenis menu, sedangkan mayoritas pelanggan membeli 2–5 jenis menu per transaksi (`2` menu = `262` nota; `3` menu = `313` nota; `4` menu = `244` nota; `5` menu = `170` nota).

---

## BAB III PREPROCESS

Sesuai urutan pemrosesan nyata pada data:

### III.1 Pemeriksaan Missing Value dan Validitas Nilai
Seluruh $1.469 \times 35 = 51.415$ sel produk diperiksa tipe datanya. Tidak ditemukan sel kosong (*missing value* = `0`), tidak ditemukan kuantitas negatif, dan kesesuaian nama hari terhadap tanggal transaksi bernilai valid 100% (`0` salah cocok).

### III.2 Pemeriksaan Duplikasi Identitas & Isi Nota Identik
- Pemeriksaan pada atribut `Kode Nota` menunjukkan `0` duplikasi ID (`N001`–`N1469` seluruhnya unik).
- Pemeriksaan lanjutan terhadap vektor kuantitas pesanan pada tanggal yang sama mendeteksi **17 nota (9 nota berlebih)** yang memiliki komposisi dan jumlah porsi identik pada tanggal yang sama dengan minimal 3 jenis produk (seperti `N033`–`N034`, `N184`–`N186`, `N349`–`N350`, `N904` & `N926`). Pada aplikasi disediakan fitur pengujian sensitivitas penghapusan nota identik tersebut: apabila ke-9 nota berlebih dikeluarkan (`1.286` transaksi valid), 11 dari 12 aturan utama tetap lolos (hanya aturan berbatas tepat 50% yaitu *Pisang Coklat Keju $\rightarrow$ Es Durian* yang turun tipis di bawah ambang).

### III.3 Data Selection (Seleksi Atribut & Transaksi)
1. **Seleksi Atribut:** Atribut `Tanggal` dan `Hari` tidak digunakan dalam perhitungan matriks Apriori sehingga hanya disisakan `Kode Nota` dan 35 kolom produk.
2. **Seleksi Transaksi ($\ge 2$ Jenis Produk):** Karena aturan asosiasi $X \rightarrow Y$ membutuhkan minimal dua produk berbeda dalam satu keranjang belanja, sebanyak **174 nota** yang hanya memuat 1 jenis produk dikeluarkan. Jumlah transaksi valid yang masuk ke pemodelan adalah **$1.469 - 174 = 1.295$ transaksi**.

### III.4 Data Transformation (Binerisasi Matriks Transaksi)
Nilai kuantitas porsi $q_{ij}$ pada transaksi ke-$i$ dan produk ke-$j$ ditransformasikan menjadi biner:
$$b_{ij} = \begin{cases} 1, & \text{jika } q_{ij} > 0 \\ 0, & \text{jika } q_{ij} = 0 \end{cases}$$

---

## BAB IV MODEL

### IV.1 Parameter Pemodelan Apriori
- Jumlah transaksi dianalisis ($N$) = **1.295 transaksi**
- *Minimum Support* = **5,00%** ($\ge 64,75 \Rightarrow$ minimal **65 transaksi**)
- *Minimum Confidence* = **50,00%**
- *Minimum Lift* = **1,00**

### IV.2 Perhitungan Bertahap Itemset ($C_k \rightarrow L_k$)
1. **Tahap 1 ($C_1 \rightarrow L_1$):**
   - Dari **35 kandidat 1-itemset ($C_1$)**, sebanyak **26 produk lolos** sebagai *Frequent 1-Itemset ($L_1$)* (contoh tertinggi: *Es Teler Durian* = $805 / 1295 = 62,16\%$; *Es Durian* = $583 / 1295 = 45,02\%$), sedangkan **9 produk tidak lolos** karena frekuensinya $< 65$ transaksi (mis. *Milo Dingin/Panas* = $59 / 1295 = 4,56\%$, *Sirup Oren* = $54 / 1295 = 4,17\%$).
2. **Tahap 2 ($C_2 \rightarrow L_2$):**
   - Hasil *join* 26 produk $L_1$ membentuk $\binom{26}{2} = \mathbf{325}$ **kandidat 2-itemset ($C_2$)**.
   - Setelah dihitung frekuensinya terhadap 1.295 transaksi, sebanyak **39 pasangan lolos** sebagai *Frequent 2-Itemset ($L_2$)* (tertinggi: *Es Durian + Es Teler Durian* = $304 / 1295 = 23,47\%$; *Es Teler Durian + Air Putih/Es Kosong* = $216 / 1295 = 16,68\%$; *Es Teler Durian + Bakwan* = $186 / 1295 = 14,36\%$).
3. **Tahap 3 ($C_3 \rightarrow L_3$):**
   - Menggunakan prinsip *Apriori Join & Prune* (kandidat 3-itemset hanya dipertahankan apabila ketiga subset ukuran 2-nya seluruhnya berada di $L_2$), jumlah kandidat terpangkas drastis dari $\binom{26}{3} = 2.600$ menjadi hanya **31 kandidat ($C_3$)**.
   - Sebanyak **2 kombinasi lolos** sebagai *Frequent 3-Itemset ($L_3$)*:
     - $\{\text{Es Durian}, \text{Es Teler Durian}, \text{Bakwan}\}$ = $67 / 1295 = \mathbf{5,17\%}$
     - $\{\text{Es Teler Durian}, \text{Air Putih/Es Kosong}, \text{Ayam Cabe Hijau+Nasi}\}$ = $68 / 1295 = \mathbf{5,25\%}$
4. **Penghentian Algoritma ($C_4 = \emptyset$):** Kedua itemset pada $L_3$ tidak memiliki awalan 2-item yang sama, sehingga tidak ada kandidat 4-itemset yang dapat dibentuk dan algoritma berhenti pada $L_3$ (total **391 kandidat**, **67 frequent itemset**).

### IV.3 Pembentukan Association Rules & Contoh Perhitungan Manual
- Dari 39 itemset $L_2$ terbentuk $39 \times 2 = 78$ aturan, dan dari 2 itemset $L_3$ terbentuk $2 \times (2^3 - 2) = 12$ aturan, sehingga total terdapat **90 aturan asosiasi**.
- Contoh perhitungan manual untuk aturan **`Laksa Kuah -> Es Teler Durian`**:
  - Frekuensi $\{\text{Laksa Kuah}\}$ = $163$ $\Rightarrow \text{Support}(X) = 163 / 1295 = 0,1259$ ($12,59\%$)
  - Frekuensi $\{\text{Es Teler Durian}\}$ = $805$ $\Rightarrow \text{Support}(Y) = 805 / 1295 = 0,6216$ ($62,16\%$)
  - Frekuensi gabungan $\{X \cup Y\}$ = $112$ $\Rightarrow \text{Support}(X \cup Y) = 112 / 1295 = \mathbf{0,0865}$ ($\mathbf{8,65\%}$)
  - $\text{Confidence}(X \rightarrow Y) = \frac{112}{163} = \mathbf{0,6871}$ ($\mathbf{68,71\%} \ge 50\%$)
  - $\text{Lift}(X \rightarrow Y) = \frac{0,687117}{0,621622} = \mathbf{1,11}$ ($> 1$, berkorelasi positif)
  - $\text{Leverage}(X \rightarrow Y) = 0,0865 - (0,1259 \times 0,6216) = \mathbf{+0,0082}$
  - $\text{Conviction}(X \rightarrow Y) = \frac{1 - 0,6216}{1 - 0,6871} = \mathbf{1,21}$

---

## BAB V EVALUASI

### V.1 Evaluasi Metrik Aturan Asosiasi (12 Aturan Lolos)
Dari 90 aturan kandidat, **12 aturan memenuhi syarat** ($\text{Confidence} \ge 50\%$ dan $\text{Lift} \ge 1,00$), sedangkan **78 aturan tidak lolos**:

| No | Antecedent ($X$) | Consequent ($Y$) | Support | Confidence | Lift | Leverage | Conviction |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Laksa Kuah | Es Teler Durian | 8,65% | 68,71% | 1,11 | 0,0082 | 1,21 |
| 2 | Pisang Coklat Keju | Es Teler Durian | 7,95% | 67,76% | 1,09 | 0,0066 | 1,17 |
| 3 | Ayam Bakar+Nasi | Es Teler Durian | 7,10% | 64,34% | 1,03 | 0,0024 | 1,06 |
| 4 | Bakwan | Es Teler Durian | 14,36% | 63,92% | 1,03 | 0,0039 | 1,05 |
| 5 | Kentang Goreng | Es Teler Durian | 7,57% | 63,64% | 1,02 | 0,0018 | 1,04 |
| 6 | Es Teler Durian + Ayam Cabe Hijau+Nasi | Air Putih/Es Kosong | 5,25% | 53,97% | 1,93 | 0,0253 | 1,57 |
| 7 | Kentang Goreng | Es Durian | 6,41% | 53,90% | 1,20 | 0,0106 | 1,19 |
| 8 | Laksa Kuah | Es Durian | 6,56% | 52,15% | 1,16 | 0,0090 | 1,15 |
| 9 | Nasi Putih | Air Putih/Es Kosong | 7,26% | 51,37% | 1,84 | 0,0331 | 1,48 |
| 10 | Tekwan | Es Durian | 6,41% | 51,23% | 1,14 | 0,0078 | 1,13 |
| 11 | Ayam Goreng Kari+Nasi | Air Putih/Es Kosong | 7,10% | 50,00% | 1,79 | 0,0313 | 1,44 |
| 12 | Pisang Coklat Keju | Es Durian | 5,87% | 50,00% | 1,11 | 0,0058 | 1,10 |

### V.2 Pengujian Stabilitas Model (Validasi Hold-out Kronologis 70% : 30%)
Untuk menguji apakah pola yang ditemukan bertahan pada transaksi masa depan, 1.295 transaksi diurutkan secara kronologis lalu dibagi menjadi **Data Latih (70% awal = 906 transaksi)** dan **Data Uji (30% akhir = 389 transaksi)**:
- Pada Data Latih ditemukan **8 aturan lolos**, dan ketika diuji ulang pada Data Uji, sebanyak **5 aturan (62,50%) terbukti tetap stabil** memenuhi ambang $\text{Confidence} \ge 50\%$ dan $\text{Lift} \ge 1,00$, yaitu:
  1. `Laksa Kuah -> Es Teler Durian` (Confidence Uji `65,38%`, Lift Uji `1,06`)
  2. `Pisang Coklat Keju -> Es Teler Durian` (Confidence Uji `65,85%`, Lift Uji `1,07`)
  3. `Bakwan -> Es Teler Durian` (Confidence Uji `62,37%`, Lift Uji `1,01`)
  4. `Kentang Goreng -> Es Durian` (Confidence Uji `61,36%`, Lift Uji `1,26`)
  5. `Laksa Kuah -> Es Durian` (Confidence Uji `55,77%`, Lift Uji `1,15`)

---

## BAB VI PENERAPAN

### VI.1 Desain Implementasi
Model diimplementasikan menjadi aplikasi web interaktif berbasis **Python & Streamlit** (`app.py`) dengan arsitektur modular:
- `src/preprocessing.py`: Pembacaan CSV/XLSX mentah maupun biner, deteksi kualitas data & nota identik, seleksi $\ge 2$ produk, dan binerisasi otomatis.
- `src/eda.py`: Perhitungan statistik deskriptif lengkap dan distribusi transaksi.
- `src/apriori.py` & `src/association_rules.py`: Mesin perhitungan *Candidate* $C_k$, *Frequent* $L_k$, aturan asosiasi, metrik *Support, Confidence, Lift, Leverage, Conviction*, serta penjelas hitungan *step-by-step*.
- `src/evaluation.py`: Pengujian validasi *hold-out* kronologis.
- `src/visualization.py` & `src/export_results.py`: Visualisasi grafik interaktif Plotly dan ekspor laporan multi-*sheet* Excel/CSV.

### VI.2 Kesimpulan dan Rekomendasi Solusi Bisnis
1. **9 Aturan Kandidat Paket Menu (*Bundling* Utama):** Pelanggan yang memesan makanan berkuah hangat (*Laksa Kuah*, *Tekwan*), nasi (*Ayam Bakar+Nasi*), maupun camilan gurih/manis (*Bakwan*, *Kentang Goreng*, *Pisang Coklat Keju*) memiliki kecenderungan kuat (`50,00%`–`68,71%`) memesan **Es Teler Durian** atau **Es Durian** sebagai pencuci mulut. Lima di antaranya terbukti sangat konsisten pada pengujian *hold-out*, sehingga direkomendasikan menjadi paket hemat utama (mis. *"Paket Laksa Durian"*, *"Paket Camilan Durian"*).
2. **3 Aturan Produk Pendamping (*Air Putih/Es Kosong*):** Meskipun memiliki *Lift* tertinggi (`1,79`–`1,93`), *Air Putih/Es Kosong* merupakan minuman pendamping makan nasi pedas/kari (*Ayam Goreng Kari+Nasi*, *Ayam Cabe Hijau+Nasi*, *Nasi Putih*). Pola ini secara logis sebaiknya tidak dijadikan paket diskon promosi utama, melainkan digunakan untuk manajemen kesiapan air minum/es kosong pada jam makan siang/malam.

---

## DAFTAR KELENGKAPAN LAMPIRAN (WAJIB DISERTAKAN SEBELUM EKSPOR PDF)
- [ ] Cuplikan data mentah nota fisik & tabel `REKAP NOTA`
- [ ] Foto kegiatan wawancara/pengambilan data bersama pemilik Warung Es Durian Nanda
- [ ] Foto lokasi usaha Warung Es Durian Nanda
- [ ] *Screenshot* antarmuka aplikasi Streamlit (Tab 1 s.d. Tab 6)
