
from itertools import combinations

import pandas as pd


# =========================================================
# 1. MEMBENTUK KANDIDAT ITEMSET (JOIN DAN PRUNE)
# =========================================================

def generate_candidates(previous_frequents, itemset_size):
    """
    Membentuk kandidat itemset baru menggunakan prinsip Apriori.

    Kandidat dibentuk dengan menggabungkan dua frequent itemset
    sebelumnya yang memiliki prefix sama.

    Kandidat hanya dipertahankan jika seluruh subset berukuran
    k-1 juga termasuk frequent itemset sebelumnya.

    Args:
        previous_frequents:
            Daftar frequent itemset sebelumnya.
        itemset_size:
            Ukuran kandidat yang akan dibentuk.

    Returns:
        List kandidat itemset.
    """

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


# =========================================================
# 2. MENGHITUNG FREKUENSI ITEMSET
# =========================================================

def count_itemset_frequency(binary_data, itemset):
    """
    Menghitung jumlah transaksi yang mengandung seluruh produk
    dalam satu itemset.

    Nilai 1 berarti produk dibeli.
    Nilai 0 berarti produk tidak dibeli.

    Args:
        binary_data:
            DataFrame matriks transaksi biner.
        itemset:
            Tuple berisi nama produk.

    Returns:
        Jumlah transaksi yang mengandung seluruh produk.
    """

    if not itemset:
        return 0

    selected_data = binary_data[list(itemset)]

    frequency = selected_data.eq(1).all(axis=1).sum()

    return int(frequency)


# =========================================================
# 3. MENJALANKAN ALGORITMA APRIORI
# =========================================================

def run_apriori(
    binary_data,
    minimum_support=0.05,
    maximum_itemset_size=None
):
    """
    Menjalankan algoritma Apriori dari L1 sampai itemset terakhir
    yang masih memenuhi minimum support.

    CATATAN:
    binary_data yang diberikan harus sudah berisi transaksi
    yang memang akan dianalisis.

    Apabila aturan penelitian mensyaratkan minimal dua jenis
    produk per transaksi, penyaringan tersebut dilakukan
    sebelum fungsi ini dipanggil.

    Args:
        binary_data:
            DataFrame transaksi dengan nilai 0 dan 1.
        minimum_support:
            Batas minimum support dalam bentuk desimal.
        maximum_itemset_size:
            Ukuran maksimum itemset. None berarti menggunakan
            seluruh ukuran produk yang tersedia.

    Returns:
        candidate_df:
            Seluruh kandidat yang diperiksa.

        frequent_df:
            Itemset yang memenuhi minimum support.

        support_lookup:
            Nilai support setiap frequent itemset.

        frequency_lookup:
            Frekuensi setiap frequent itemset.
    """

    # -----------------------------------------------------
    # Validasi input
    # -----------------------------------------------------

    if not isinstance(binary_data, pd.DataFrame):
        raise TypeError(
            "binary_data harus berupa pandas DataFrame."
        )

    if binary_data.empty:
        raise ValueError(
            "Dataset kosong dan tidak dapat diproses."
        )

    if not 0 < minimum_support <= 1:
        raise ValueError(
            "Minimum support harus lebih dari 0 dan maksimal 1."
        )

    if binary_data.columns.duplicated().any():
        raise ValueError(
            "Terdapat nama produk yang duplikat."
        )

    if not binary_data.isin([0, 1]).all().all():
        raise ValueError(
            "Matriks transaksi harus hanya berisi nilai 0 dan 1."
        )

    product_names = list(binary_data.columns)

    total_products = len(product_names)
    total_transactions = len(binary_data)

    if total_products == 0:
        raise ValueError(
            "Tidak terdapat kolom produk."
        )

    if maximum_itemset_size is None:
        maximum_itemset_size = total_products

    if maximum_itemset_size < 1:
        raise ValueError(
            "Ukuran maksimum itemset minimal 1."
        )

    maximum_itemset_size = min(
        maximum_itemset_size,
        total_products
    )

    # Mengubah matriks menjadi array untuk perhitungan
    matrix = binary_data.to_numpy(dtype=int)

    # Menyimpan seluruh hasil
    candidate_records = []
    frequent_records = []

    support_lookup = {}
    frequency_lookup = {}

    # =====================================================
    # PROSES L1
    # =====================================================

    previous_frequents = []

    for product_index, product_name in enumerate(product_names):

        itemset = (product_index,)

        frequency = int(
            matrix[:, product_index].sum()
        )

        support = frequency / total_transactions

        status = (
            "Lolos"
            if support >= minimum_support
            else "Tidak Lolos"
        )

        candidate_records.append({
            "Ukuran Itemset": 1,
            "Itemset": product_name,
            "Frekuensi Transaksi": frequency,
            "Support": support,
            "Status": status
        })

        if status == "Lolos":

            previous_frequents.append(itemset)

            support_lookup[
                (product_name,)
            ] = support

            frequency_lookup[
                (product_name,)
            ] = frequency

            frequent_records.append({
                "Ukuran Itemset": 1,
                "Itemset": product_name,
                "Frekuensi Transaksi": frequency,
                "Support": support
            })

    # =====================================================
    # PROSES C2/L2, C3/L3, DAN SETERUSNYA
    # =====================================================

    for itemset_size in range(
        2,
        maximum_itemset_size + 1
    ):

        candidates = generate_candidates(
            previous_frequents,
            itemset_size
        )

        # Tidak ada kandidat baru: proses berhenti
        if not candidates:
            break

        current_frequents = []

        for candidate_indices in candidates:

            # Mengubah indeks menjadi nama produk
            candidate_names = tuple(
                product_names[index]
                for index in candidate_indices
            )

            # Menghitung jumlah transaksi
            frequency = int(
                matrix[
                    :,
                    list(candidate_indices)
                ].all(axis=1).sum()
            )

            # Menghitung support
            support = frequency / total_transactions

            # Memeriksa minimum support
            status = (
                "Lolos"
                if support >= minimum_support
                else "Tidak Lolos"
            )

            itemset_name = " + ".join(candidate_names)

            candidate_records.append({
                "Ukuran Itemset": itemset_size,
                "Itemset": itemset_name,
                "Frekuensi Transaksi": frequency,
                "Support": support,
                "Status": status
            })

            if status == "Lolos":

                current_frequents.append(
                    candidate_indices
                )

                support_lookup[
                    candidate_names
                ] = support

                frequency_lookup[
                    candidate_names
                ] = frequency

                frequent_records.append({
                    "Ukuran Itemset": itemset_size,
                    "Itemset": itemset_name,
                    "Frekuensi Transaksi": frequency,
                    "Support": support
                })

        # Tidak ada frequent itemset pada tahap ini.
        # Sesuai prinsip Apriori, ukuran berikutnya tidak perlu dibuat.
        if not current_frequents:
            break

        previous_frequents = current_frequents

    # =====================================================
    # 4. MENGUBAH HASIL MENJADI DATAFRAME
    # =====================================================

    candidate_df = pd.DataFrame(
        candidate_records,
        columns=[
            "Ukuran Itemset",
            "Itemset",
            "Frekuensi Transaksi",
            "Support",
            "Status"
        ]
    )

    frequent_df = pd.DataFrame(
        frequent_records,
        columns=[
            "Ukuran Itemset",
            "Itemset",
            "Frekuensi Transaksi",
            "Support"
        ]
    )

    return (
        candidate_df,
        frequent_df,
        support_lookup,
        frequency_lookup
    )
