# Penjelasan Lengkap Kodingan Algoritma Proyek Apriori Warung Es Durian Nanda

Dokumen ini membedah secara menyeluruh seluruh **kode program bagian algoritma** pada proyek [project_apriori_es_durian_nanda](file:///d:/DATA_MINING/project_apriori_es_durian_nanda).

> [!IMPORTANT]
> Seluruh algoritma inti pada proyek ini **dibangun dari nol (*from scratch*)** menggunakan Python standar (`itertools`), NumPy, dan Pandas—**tanpa menggunakan pustaka instan seperti `mlxtend`**. Pendekatan ini membuat setiap tahapan matematis Apriori (*Join*, *Prune*, perhitungan *Support*, *Confidence*, *Lift*, *Leverage*, *Conviction*, hingga validasi *Hold-out*) dapat ditelusuri baris demi baris.

---

## Arsitektur Alur Eksekusi Algoritma

```mermaid
flowchart TD
    CFG["config.py<br/>Parameter & Konstanta Dasar"] --> PIPE["src/pipeline.py<br/>run_analysis()"]
    RAW["data/Rekap_Nota_Mentah.csv<br/>1.469 Nota x 35 Produk"] --> PREP["1. src/preprocessing.py<br/>prepare_dataset()"]
    PREP -->|"Matriks Biner Valid<br/>1.295 Transaksi x 35 Produk"| APR["2. src/apriori.py<br/>generate_candidates() & run_apriori()"]
    APR -->|"391 Kandidat -> 67 Frequent Itemset<br/>(L1=26, L2=39, L3=2)"| AR["3. src/association_rules.py<br/>generate_association_rules()"]
    AR -->|"90 Kandidat Aturan -> 12 Aturan Lolos"| INTERP["interpret_rule() & explain_calculation()"]
    PREP -->|"Urutan Kronologis 70% : 30%<br/>(906 Latih : 389 Uji)"| EVAL["4. src/evaluation.py<br/>holdout_evaluation()"]
    AR --> KASIR["5. app.py<br/>Simulasi Rekomendasi Kasir"]
    PIPE --> PREP
    PIPE --> APR
    PIPE --> AR
    PIPE --> EVAL
```

---

## 1. Pusat Parameter Algoritma — [config.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/config.py#L54-L89)

Sebelum algoritma berjalan, semua ambang batas (*threshold*) didefinisikan pada satu tempat di [config.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/config.py#L57-L89):

```python
MIN_SUPPORT = 0.05              # Ambang minimum Support = 5%
MIN_CONFIDENCE = 0.50           # Ambang minimum Confidence = 50%
MIN_LIFT = 1.0                  # Ambang minimum Lift = 1,0 (korelasi positif)
MAX_ITEMSET_SIZE = 5            # Batas maksimum kombinasi k-itemset
MIN_TRANSACTION_ITEMS = 2       # Syarat seleksi: minimal 2 jenis produk per nota
SUSPECT_MIN_ITEMS = 3           # Ambang deteksi nota identik di tanggal sama
HOLDOUT_TRAIN_FRACTION = 0.70   # Proporsi 70% data latih & 30% data uji
COMPANION_ITEMS = ("Air Putih/Es Kosong", "Nasi Putih")
```

**Fungsi tiap konstanta dalam algoritma:**
- `MIN_SUPPORT = 0.05`: Dengan $N = 1.295$ transaksi valid, suatu kombinasi produk harus muncul minimal pada $\lceil 0{,}05 \times 1.295 \rceil = 65$ nota agar lolos menjadi *Frequent Itemset*.
- `MIN_TRANSACTION_ITEMS = 2`: Aturan asosiasi berbentuk $X \rightarrow Y$ mensyaratkan minimal 1 produk di ruas kiri dan 1 produk berbeda di ruas kanan, sehingga nota dengan 1 jenis menu wajib disaring terlebih dahulu.
- `COMPANION_ITEMS`: Daftar menu pendamping makan yang diberi catatan khusus saat interpretasi agar pemilik warung membedakan kandidat **paket promo/bundling** dengan **kesiapan stok pelayanan meja**.

---

## 2. Algoritma Seleksi & Transformasi Biner — [preprocessing.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/preprocessing.py)

Modul ini mengubah tabel rekap nota mentah (berisi jumlah porsi) menjadi matriks biner siap *mining*.

### 2.1 Pemisahan Kolom Produk & Kolom Bantu — [preprocessing.py#L91-L138](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/preprocessing.py#L91-L138)
```python
id_column = ID_COLUMN if ID_COLUMN in data.columns else data.columns[0]
columns = list(data.columns)
start = columns.index(id_column) + 1

product_columns = []
for column in columns[start:]:
    if column in HELPER_COLUMNS:
        break
    product_columns.append(column)
```
- **Cara kerja:** Fungsi `read_receipts()` mencari posisi kolom `Kode Nota`, lalu mengambil seluruh kolom produk sesudahnya (`35` menu). Jika bertemu kolom rumus/rekap bawaan Excel yang terdaftar di `HELPER_COLUMNS` (seperti `"Jumlah Jenis Produk"`), pembacaan kolom produk langsung dihentikan (`break`) agar kolom rekap tidak salah dianggap sebagai nama menu.

### 2.2 Deteksi Nota Isi Identik — [preprocessing.py#L145-L170](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/preprocessing.py#L145-L170)
```python
items = (quantity > 0).sum(axis=1)
keys = quantity.astype(float).round(6).apply(tuple, axis=1)

if dates is not None:
    groups = pd.Series(
        list(zip(dates.dt.strftime("%Y-%m-%d").fillna(""), keys)),
        index=quantity.index,
    )
    group_id = groups.map({k: i for i, k in enumerate(groups.unique())})
...
flagged = (group_size >= 2) & (items >= suspect_min_items)
duplicate_order = group_id.groupby(group_id).cumcount()
to_drop = flagged & (duplicate_order >= 1)
```
- **Cara kerja:** Setiap baris nota diubah menjadi *fingerprint* berupa pasangan `(Tanggal, tuple_kuantitas_35_produk)`. Apabila pada tanggal yang sama terdapat $\ge 2$ nota dengan komposisi menu dan jumlah porsi yang 100% sama persis untuk $\ge 3$ jenis menu (`suspect_min_items`), kode menandainya di `flagged` (terdeteksi **17 nota**). Nota pertama (`cumcount == 0`) dipertahankan, sedangkan salinan berikutnya (`duplicate_order >= 1`) ditandai sebagai kandidat duplikat (`to_drop`) yang bisa diuji penghapusannya melalui *checkbox* aplikasi.

### 2.3 Transformasi Kuantitas ke Biner & Seleksi Transaksi — [preprocessing.py#L332-L345](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/preprocessing.py#L332-L345)
```python
binary_all = (quantity_kept > 0).astype(int)
item_counts = binary_all.sum(axis=1)
valid_mask = item_counts >= minimum_items

binary_valid = binary_all[valid_mask].reset_index(drop=True)
excluded_ids = ids_kept[~valid_mask].tolist()
```
- **Baris 332 (`Transformasi Biner`):** Operasi vektor `(quantity_kept > 0).astype(int)` mengubah seluruh angka porsi positif (`1, 2, 3, ...`) menjadi `1` (dibeli) dan `0` tetap `0` (tidak dibeli).
- **Baris 333 (`Hitung Jenis Menu per Nota`):** `.sum(axis=1)` menjumlahkan angka `1` secara mendatar per baris untuk mengetahui berapa variasi menu berbeda dalam satu nota.
- **Baris 334–344 (`Data Selection`):** Menyaring hanya baris yang memenuhi `item_counts >= 2`. Dari **1.469 nota**, sebanyak **174 nota** dikeluarkan (`excluded_ids`) dan **1.295 nota** disimpan ke `binary_valid` sebagai input murni algoritma Apriori.

---

## 3. Inti Algoritma Apriori — [apriori.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py)

File [apriori.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py) adalah jantung penelitian ini dan terbagi menjadi tiga fungsi utama.

### 3.1 Pembentukan Kandidat: Prinsip *Join* & *Prune* — [apriori.py#L11-L65](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py#L11-L65)

```python
def generate_candidates(previous_frequents, itemset_size):
    previous_frequents = sorted(previous_frequents)
    previous_set = set(previous_frequents)

    candidates = set()

    for i in range(len(previous_frequents)):
        for j in range(i + 1, len(previous_frequents)):

            left = previous_frequents[i]
            right = previous_frequents[j]

            # Join: prefix kedua itemset harus sama
            if left[:-1] != right[:-1]:
                continue

            candidate = left + (right[-1],)

            # Pastikan tidak ada produk yang berulang
            if len(set(candidate)) != itemset_size:
                continue

            # Prune: seluruh subset k-1 harus frequent
            all_subsets_frequent = all(
                tuple(subset) in previous_set
                for subset in combinations(
                    candidate,
                    itemset_size - 1
                )
            )

            if all_subsets_frequent:
                candidates.add(candidate)

    return sorted(candidates)
```

**Penjelasan detail baris demi baris:**
1. **Representasi Indeks Integer:** Itemset direpresentasikan sebagai *tuple* indeks kolom terurut, misalnya `(0, 4)` untuk produk ke-0 dan ke-4. Pengurutan `sorted(previous_frequents)` menjamin urutan leksikografis yang konsisten, sementara `previous_set = set(previous_frequents)` memungkinkan pengecekan keanggotaan dalam waktu konstan `O(1)`.
2. **Tahap *Self-Join* (`left[:-1] == right[:-1]`):**
   - Dua itemset berukuran $k-1$ hanya digabung apabila **$k-2$ elemen pertamanya (*prefix*) sama persis**.
   - Untuk $k=2$ ($L_1 \rightarrow C_2$): `left` berukuran 1, sehingga `left[:-1]` adalah tuple kosong `()`. Artinya semua pasangan $L_1$ berhak digabung: dari 26 item di $L_1$, terbentuk $\binom{26}{2} = \frac{26 \times 25}{2} = 325$ kandidat $C_2$.
   - Untuk $k=3$ ($L_2 \rightarrow C_3$): Misalkan `left = (0, 1)` dan `right = (0, 2)`. Karena `left[:-1]` yaitu `(0,)` sama dengan `right[:-1]` yaitu `(0,)`, keduanya digabung menjadi `candidate = (0, 1, 2)`.
3. **Tahap *Prune* / Pemangkasan Apriori (`all_subsets_frequent`):**
   - Berdasarkan **Sifat Anti-Monoton Apriori**: *"Jika suatu itemset bersifat frequent, maka seluruh subset-nya pasti frequent. Sebaliknya, jika ada satu saja subset berukuran $k-1$ yang tidak frequent, kandidat tersebut mustahil frequent."*
   - `combinations(candidate, itemset_size - 1)` membangkitkan semua subset berukuran $k-1$.
   - Contoh nyata: Kandidat `(1, 2, 3)` memiliki subset `(1, 2)`, `(1, 3)`, dan `(2, 3)`. Bila `(2, 3)` tidak ada di `previous_set` ($L_2$), maka `all(...)` bernilai `False` dan `(1, 2, 3)` langsung **dibuang sebelum menghitung frekuensi ke matriks transaksi**. Pada data penelitian ini, dari ratusan kemungkinan kombinasi 3-itemset, langkah *Join + Prune* berhasil memangkas kandidat $C_3$ hingga tersisa **hanya 31 kandidat** yang perlu dihitung ke matriks!

---

### 3.2 Validasi Pertahanan & Optimasi Matriks NumPy — [apriori.py#L147-L204](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py#L147-L204)

```python
if not 0 < minimum_support <= 1:
    raise ValueError("Minimum support harus lebih dari 0 dan maksimal 1.")
if not binary_data.isin([0, 1]).all().all():
    raise ValueError("Matriks transaksi harus hanya berisi nilai 0 dan 1.")
...
matrix = binary_data.to_numpy(dtype=int)
```
- Sebelum perhitungan dimulai, fungsi `run_apriori()` melakukan validasi ketat (tipe DataFrame, data tidak kosong, tidak ada kolom ganda, dan seluruh sel wajib bernilai `0` atau `1`).
- Baris `matrix = binary_data.to_numpy(dtype=int)` mengonversi DataFrame Pandas berukuran $1.295 \times 35$ menjadi *contiguous array* NumPy bertipe integer. Ini mempercepat operasi penjumlahan kolom dan logika *bitwise/boolean* puluhan kali lipat.

---

### 3.3 Iterasi Pertama ($C_1 \rightarrow L_1$) — [apriori.py#L209-L253](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py#L209-L253)

```python
previous_frequents = []

for product_index, product_name in enumerate(product_names):
    itemset = (product_index,)
    frequency = int(matrix[:, product_index].sum())
    support = frequency / total_transactions
    status = "Lolos" if support >= minimum_support else "Tidak Lolos"
    ...
    if status == "Lolos":
        previous_frequents.append(itemset)
        support_lookup[(product_name,)] = support
        frequency_lookup[(product_name,)] = frequency
```
- **Cara kerja:** Mengiterasi ke-35 kolom produk satu per satu (`C1 = 35`).
- `matrix[:, product_index].sum()` menjumlahkan seluruh nilai `1` pada kolom produk tersebut untuk mendapatkan frekuensi kemunculan produk $f(X)$.
- `support = frequency / total_transactions` menghitung rumus:
  $$\text{Support}(X) = \frac{f(X)}{N} = \frac{f(X)}{1.295}$$
- Bila `support >= 0.05`, indeks produk dimasukkan ke `previous_frequents` (terkumpul **26 produk di $L_1$**), sedangkan nilai *support* dan frekuensinya disimpan ke kamus (*hash map*) `support_lookup` dan `frequency_lookup` agar nanti dapat diakses seketika saat menghitung *Association Rules*.

---

### 3.4 Iterasi Bertingkat ($C_2 \rightarrow L_2$, $C_3 \rightarrow L_3$, dst.) & *Early Stopping* — [apriori.py#L258-L337](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py#L258-L337)

```python
for itemset_size in range(2, maximum_itemset_size + 1):
    candidates = generate_candidates(previous_frequents, itemset_size)

    # Kondisi berhenti 1: tidak ada kandidat baru yang terbentuk
    if not candidates:
        break

    current_frequents = []

    for candidate_indices in candidates:
        candidate_names = tuple(product_names[index] for index in candidate_indices)

        # Menghitung jumlah transaksi yang memuat SELURUH produk kandidat
        frequency = int(matrix[:, list(candidate_indices)].all(axis=1).sum())
        support = frequency / total_transactions
        status = "Lolos" if support >= minimum_support else "Tidak Lolos"
        ...
        if status == "Lolos":
            current_frequents.append(candidate_indices)
            support_lookup[candidate_names] = support
            frequency_lookup[candidate_names] = frequency

    # Kondisi berhenti 2: tidak ada kandidat yang memenuhi minimum support
    if not current_frequents:
        break

    previous_frequents = current_frequents
```

> [!TIP]
> **Kunci Perhitungan Kemunculan Bersama (Baris 284–287):**
> Ekspresi `matrix[:, list(candidate_indices)].all(axis=1).sum()` mengambil sub-matriks kolom produk kandidat, lalu `.all(axis=1)` mengecek per baris apakah **semua kolom bernilai bukan nol (`1`) secara bersamaan** (ekuivalen operasi logika `AND` antar produk dalam satu nota), kemudian `.sum()` menghitung berapa baris `True` yang ditemukan.

**Alur nyata pada dataset Warung Es Durian Nanda:**
- **Saat `itemset_size = 2`:** `generate_candidates` menghasilkan **325 kandidat ($C_2$)** $\rightarrow$ dihitung ke matriks $\rightarrow$ **39 lolos ($L_2$)**.
- **Saat `itemset_size = 3`:** `generate_candidates` menghasilkan **31 kandidat ($C_3$)** $\rightarrow$ dihitung ke matriks $\rightarrow$ **2 lolos ($L_3$)**, yaitu kombinasi 3 menu.
- **Saat `itemset_size = 4`:** Dari 2 anggota $L_3$, `generate_candidates` menghasilkan list kosong `[]` karena syarat *Join + Prune* 4-itemset membutuhkan minimal 4 subset 3-itemset yang *frequent*. Baris `if not candidates: break` menghentikan perulangan secara otomatis tanpa membuang komputasi hingga `k=5`.

---

## 4. Algoritma Pembentukan *Association Rules* — [association_rules.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/association_rules.py)

Setelah seluruh `support_lookup` dan `frequency_lookup` terkumpul dari Apriori, modul ini membangkitkan aturan jika-maka ($X \rightarrow Y$) beserta kelima metrik evaluasinya.

### 4.1 Penanganan Nama Produk Berkarakter `+` — [association_rules.py#L7-L12](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/association_rules.py#L7-L12)
```python
ITEM_SEPARATOR = " + "

def split_itemset(text):
    """Memecah teks 'A + B' menjadi tuple produk (nama produk boleh memuat '+')."""
    return tuple(part.strip() for part in str(text).split(ITEM_SEPARATOR))
```
- **Detail rekayasa penting:** Beberapa nama menu asli di nota Warung Es Durian Nanda menggunakan tanda `+` tanpa spasi (contoh: `"Ayam Bakar+Nasi"`, `"Ayam Goreng Kari+Nasi"`). Dengan menetapkan `ITEM_SEPARATOR = " + "` (mengandung spasi di kiri-kanan), pemecahan string itemset seperti `"Es Teler Durian + Ayam Cabe Hijau+Nasi"` tetap utuh menjadi `("Es Teler Durian", "Ayam Cabe Hijau+Nasi")` tanpa merusak nama menu aslinya.

### 4.2 Pembangkitan Kombinasi $X \rightarrow Y$ & Perhitungan 5 Metrik — [association_rules.py#L110-L165](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/association_rules.py#L110-L165)

```python
for itemset, itemset_support in support_lookup.items():
    if len(itemset) < 2:
        continue

    for antecedent_size in range(1, len(itemset)):
        for antecedent in combinations(itemset, antecedent_size):
            consequent = tuple(item for item in itemset if item not in antecedent)

            support_x = support_lookup[antecedent]
            support_y = support_lookup[consequent]

            confidence = itemset_support / support_x
            lift = confidence / support_y
            leverage = itemset_support - support_x * support_y
            conviction = (
                (1 - support_y) / (1 - confidence)
                if confidence < 1
                else math.inf
            )

            status = (
                "Lolos"
                if (confidence >= minimum_confidence and lift >= minimum_lift)
                else "Tidak Lolos"
            )
```

**Penjelasan lengkap cara kerjanya:**
1. **Melewati 1-Itemset (`if len(itemset) < 2: continue`):** 26 item di $L_1$ dilewati karena 1 produk tunggal tidak bisa membentuk aturan $X \rightarrow Y$.
2. **Pembangkitan Subset Tak-Kosong (`antecedent` & `consequent`):**
   - Setiap itemset berukuran $k$ dipecah menjadi semua kemungkinan *antecedent* $X$ berukuran $1$ sampai $k-1$, dan sisanya otomatis menjadi *consequent* $Y = I \setminus X$ (memenuhi syarat disjoin $X \cap Y = \emptyset$).
   - **Pembuktian jumlah aturan pada proyek ini:**
     - Dari $L_2$ (**39** itemset ukuran 2): masing-masing membentuk $2^2 - 2 = 2$ aturan ($A \rightarrow B$ dan $B \rightarrow A$) $\Rightarrow 39 \times 2 = 78$ aturan.
     - Dari $L_3$ (**2** itemset ukuran 3): masing-masing membentuk $2^3 - 2 = 6$ aturan (3 aturan ukuran $1 \rightarrow 2$ dan 3 aturan ukuran $2 \rightarrow 1$) $\Rightarrow 2 \times 6 = 12$ aturan.
     - **Total kandidat aturan** $= 78 + 12 = \mathbf{90\text{ aturan}}$.
3. **Tanpa Hitung Ulang ke Matriks (`O(1) Lookup`):** Karena sifat Apriori menjamin setiap subset dari *frequent itemset* pasti juga *frequent*, nilai `support_x` dan `support_y` pasti sudah tersedia di `support_lookup`! Program tinggal mengambil nilainya tanpa perlu membaca ulang 1.295 baris transaksi.
4. **Implementasi Rumus 5 Metrik Evaluasi:**
   - **Support:** `itemset_support` $= \text{Support}(X \cup Y) = \frac{f(X \cup Y)}{N}$
   - **Confidence:** `itemset_support / support_x` $= \frac{\text{Support}(X \cup Y)}{\text{Support}(X)} = \frac{f(X \cup Y)}{f(X)}$ (peluang bersyarat $P(Y \mid X)$).
   - **Lift:** `confidence / support_y` $= \frac{\text{Confidence}(X \rightarrow Y)}{\text{Support}(Y)}$ (`> 1` korelasi positif/saling mengangkat, `= 1` independen, `< 1` korelasi negatif).
   - **Leverage:** `itemset_support - support_x * support_y` $= P(X \cap Y) - P(X)P(Y)$ (selisih proporsi kemunculan bersama aktual dibanding jika keduanya independen).
   - **Conviction:** `(1 - support_y) / (1 - confidence)` $= \frac{1 - P(Y)}{1 - P(Y \mid X)}$ (mengukur tingkat ketergantungan implikasi arah $X \rightarrow Y$). Kode menangani kasus `confidence == 1.0` dengan aman menggunakan `math.inf` agar tidak terjadi *ZeroDivisionError*.
5. **Penyaringan & Pengurutan ([association_rules.py#L144-L179](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/association_rules.py#L144-L179)):**
   - Hanya aturan dengan `confidence >= 0.50` **DAN** `lift >= 1.0` yang diberi status `"Lolos"` (**12 aturan lolos**, **78 tidak lolos**).
   - Hasil akhir diurutkan menurun berdasarkan prioritas `Confidence` tertinggi lalu `Lift` tertinggi (`sort_values(by=["Confidence", "Lift"], ascending=False)`).

---

## 5. Algoritma Evaluasi Stabilitas Hold-out — [evaluation.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/evaluation.py)

Untuk membuktikan bahwa aturan yang ditemukan bukan kebetulan sesaat, modul [evaluation.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/evaluation.py) menguji konsistensi aturan lintas waktu.

### 5.1 Pembagian Kronologis 70% Latih : 30% Uji — [evaluation.py#L63-L78](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/evaluation.py#L63-L78)
```python
cut = int(len(binary_data) * train_fraction)
train = binary_data.iloc[:cut].reset_index(drop=True)
test = binary_data.iloc[cut:].reset_index(drop=True)

_, _, support_lookup, frequency_lookup = run_apriori(
    train, minimum_support, maximum_itemset_size
)
rules = generate_association_rules(
    support_lookup, frequency_lookup, len(train),
    minimum_confidence, minimum_lift,
)
passed = rules[rules["Status"] == "Lolos"].reset_index(drop=True)
```
- **Mengapa tanpa *random shuffle*?** Transaksi kasir berurutan menurut waktu. Memotong `iloc[:906]` (70% periode awal) sebagai `train` dan `iloc[906:]` (389 nota periode akhir) sebagai `test` mensimulasikan kondisi dunia nyata: **aturan ditemukan dari data masa lalu, lalu diuji pada transaksi masa depan**.

### 5.2 Pengujian Ulang Aturan di Data Uji — [evaluation.py#L17-L41](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/evaluation.py#L17-L41) & [#L81-L91](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/evaluation.py#L81-L91)
```python
def rule_metrics(binary_data, antecedent, consequent):
    n = len(binary_data)
    has_x = binary_data[list(antecedent)].eq(1).all(axis=1)
    has_y = binary_data[list(consequent)].eq(1).all(axis=1)

    freq_x = int(has_x.sum())
    freq_y = int(has_y.sum())
    freq_xy = int((has_x & has_y).sum())
    ...
```
```python
stable = (
    m["Confidence"] >= minimum_confidence
    and m["Lift"] >= minimum_lift
    and m["Frekuensi X dan Y"] > 0
)
```
- Untuk setiap aturan yang lolos di data latih (`8` aturan), fungsi `rule_metrics()` mengevaluasi vektor boolean `has_x` dan `has_y` langsung pada `test` (`389` transaksi), menghitung irisan `(has_x & has_y).sum()`, lalu memeriksa apakah di data uji aturan tersebut masih memenuhi `Confidence >= 50%` dan `Lift >= 1,0`. Hasilnya: **5 dari 8 aturan (62,50%) terbukti tetap stabil**.

---

## 6. Orkestrasi Pipeline & Algoritma Simulasi Kasir

### 6.1 Penyatuan Alur — [pipeline.py#L47-L123](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/pipeline.py#L47-L123)
Fungsi `run_analysis()` menjadi jembatan tunggal (*single source of truth*) yang memanggil `prepare_dataset()` $\rightarrow$ `run_apriori()` $\rightarrow$ `generate_association_rules()` $\rightarrow$ `build_interpretation()` $\rightarrow$ `holdout_evaluation()` $\rightarrow$ `eda`. Karena aplikasi Streamlit ([app.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/app.py)) dan pemroses *batch* ([run_pipeline.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/run_pipeline.py)) memanggil fungsi `run_analysis()` yang sama persis, **angka di layar aplikasi dan angka di ekspor Excel dijamin 100% identik**.

### 6.2 Algoritma Pencocokan Keranjang Kasir — [app.py#L412-L486](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/app.py#L412-L486)
```python
selected_set = set(selected_items)

# 1. Pencocokan berbasis Aturan Asosiasi Apriori
matched_rules = []
for _, row in rules_df.iterrows():
    ant_items = set(split_itemset(row["Produk X"]))
    con_items = set(split_itemset(row["Produk Y"]))
    if ant_items.issubset(selected_set) and not con_items.issubset(selected_set):
        matched_rules.append(row)
```
```python
# 2. Perhitungan peluang pendamping langsung dari matriks biner historis
mask_basket = prepared.binary_valid[selected_items].eq(1).all(axis=1)
basket_count = int(mask_basket.sum())
remaining_cols = [c for c in all_products if c not in selected_set]
co_counts = prepared.binary_valid.loc[mask_basket, remaining_cols].sum()
```
Simulasi rekomendasi kasir bekerja dengan **dua lapis algoritma sekaligus**:
1. **Lapis 1 — *Subset Rule Matching*:** Memeriksa seluruh aturan $X \rightarrow Y$ apakah himpunan syarat $X$ sudah seluruhnya berada di dalam keranjang pesanan pelanggan ($X \subseteq S$, dengan `ant_items.issubset(selected_set)`) **dan** menu rekomendasi $Y$ belum dipesan pelanggan ($Y \nsubseteq S$, agar kasir tidak menawarkan menu yang sudah dipesan). Daftar yang cocok diurutkan mendahulukan status `"Lolos"`, `Confidence` tertinggi, lalu `Lift` tertinggi.
2. **Lapis 2 — *Historical Co-occurrence Fallback*:** Menyaring seluruh nota historis yang memuat isi keranjang saat ini (`mask_basket`), lalu menghitung jumlah kemunculan bersama (`co_counts`) untuk menu-menu lain yang belum dipilih dan membaginya dengan `basket_count` untuk memperoleh peluang empiris $P(\text{Menu Tambahan} \mid \text{Keranjang})$. Dengan demikian, walaupun pelanggan memilih menu langka yang belum melampaui ambang `Support 5%`, kasir tetap mendapatkan saran menu tambahan berdasarkan histori transaksi nyata.

---

## Ringkasan Peta File & Fungsi Utama untuk Tanya-Jawab Sidang

| Pertanyaan Penguji | File & Baris Rujukan | Jawaban Singkat Inti Kodingan |
|---|---|---|
| *"Apakah pakai library `mlxtend`?"* | [apriori.py](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py#L1-L5) | **Tidak.** Dibuat *from scratch* dengan `itertools.combinations`, NumPy array, dan Pandas. |
| *"Di mana proses Join dan Prune?"* | [apriori.py#L11-L65](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py#L11-L65) | Di `generate_candidates()`: *Join* mengecek `left[:-1] == right[:-1]`, *Prune* mengecek semua `combinations(candidate, k-1)` wajib ada di `previous_set`. |
| *"Bagaimana cara hitung Support di kode?"* | [apriori.py#L283-L291](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/apriori.py#L283-L291) | Menggunakan `matrix[:, list(candidate_indices)].all(axis=1).sum() / total_transactions` dengan $N = 1.295$. |
| *"Kenapa jumlah aturan yang dievaluasi pas 90?"* | [association_rules.py#L115-L121](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/association_rules.py#L115-L121) | Karena $L_2$ punya 39 itemset ($\times 2 = 78$ aturan) dan $L_3$ punya 2 itemset ($\times 6 = 12$ aturan), total $78 + 12 = 90$ aturan. |
| *"Bagaimana cara kerja evaluasi modelnya?"* | [evaluation.py#L63-L101](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/src/evaluation.py#L63-L101) | Validasi *hold-out* berurutan waktu 70% latih (`906` nota) dan 30% uji (`389` nota) tanpa pengacakan agar sesuai urutan kronologis transaksi. |
| *"Bagaimana logika simulasi kasir?"* | [app.py#L417-L421](file:///d:/DATA_MINING/project_apriori_es_durian_nanda/app.py#L417-L421) | Mengecek `ant_items.issubset(selected_set)` dan `not con_items.issubset(selected_set)`, lalu mengurutkan dari *Confidence* dan *Lift* tertinggi. |
