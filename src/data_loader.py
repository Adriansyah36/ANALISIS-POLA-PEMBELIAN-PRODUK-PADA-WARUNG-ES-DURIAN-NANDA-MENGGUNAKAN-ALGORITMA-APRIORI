
from pathlib import Path

import pandas as pd

import config
from src.preprocessing import HELPER_COLUMNS


def load_dataset(file_path):
    """
    Membaca dataset transaksi dari file CSV.

    Kolom pertama dianggap sebagai ID transaksi.
    Kolom berikutnya dianggap sebagai produk dengan nilai 0 atau 1.

    Returns:
        transaction_ids : Series ID transaksi
        product_matrix  : DataFrame matriks biner
        quality_report  : Ringkasan pemeriksaan kualitas data
    """

    file_path = Path(file_path)

    # 1. Memastikan file tersedia
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {file_path}"
        )

    if file_path.suffix.lower() != ".csv":
        raise ValueError(
            "Format dataset harus CSV."
        )

    # 2. Membaca CSV
    try:
        data = pd.read_csv(
            file_path,
            sep=None,
            engine="python",
            encoding=config.EXPORT_ENCODING
        )
    except Exception as error:
        raise ValueError(
            f"File CSV tidak dapat dibaca: {error}"
        )

    # 3. Membersihkan judul kolom
    data.columns = [
        str(column).replace("\ufeff", "").strip()
        for column in data.columns
    ]

    # 4. Menghapus kolom tambahan dari ekspor Excel
    unnamed_columns = [
        column
        for column in data.columns
        if column.lower().startswith("unnamed:") or column in HELPER_COLUMNS
    ]

    if unnamed_columns:
        data = data.drop(columns=unnamed_columns)

    # 5. Menghapus baris yang seluruhnya kosong
    data = data.dropna(how="all").reset_index(drop=True)

    # 6. Memastikan jumlah kolom mencukupi
    if data.shape[1] < 2:
        raise ValueError(
            "Dataset harus memiliki minimal "
            "1 kolom ID transaksi dan 1 kolom produk."
        )

    if data.empty:
        raise ValueError(
            "Dataset tidak memiliki transaksi."
        )

    # 7. Memisahkan kolom transaksi dan produk
    transaction_column = data.columns[0]
    product_columns = list(data.columns[1:])

    # 8. Memeriksa nama produk duplikat
    if pd.Index(product_columns).duplicated().any():
        raise ValueError(
            "Terdapat nama produk yang duplikat."
        )

    # 9. Memeriksa ID transaksi
    transaction_ids = (
        data[transaction_column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if (transaction_ids == "").any():
        raise ValueError(
            "Ada ID transaksi yang kosong."
        )

    # 10. Memeriksa nilai matriks produk
    product_matrix = data[product_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if product_matrix.isna().any().any():
        raise ValueError(
            "Ada sel produk yang kosong atau bukan angka. "
            "Periksa kembali dataset CSV."
        )

    # 11. Memastikan nilai hanya 0 atau 1
    invalid_values = ~product_matrix.isin([0, 1])

    if invalid_values.any().any():
        invalid_columns = (
            invalid_values.columns[
                invalid_values.any()
            ].tolist()
        )

        raise ValueError(
            "Ditemukan nilai selain 0 dan 1 pada kolom: "
            + ", ".join(invalid_columns)
        )

    product_matrix = product_matrix.astype(int)

    # 12. Menghitung jumlah produk setiap transaksi
    item_counts = product_matrix.sum(axis=1)

    # 13. Membuat laporan pemeriksaan kualitas data
    quality_report = {
        "transaction_column": transaction_column,
        "total_transactions": len(data),
        "total_products": len(product_columns),
        "duplicate_transaction_ids": int(
            transaction_ids.duplicated().sum()
        ),
        "transactions_with_zero_products": int(
            (item_counts == 0).sum()
        ),
        "transactions_with_one_product": int(
            (item_counts == 1).sum()
        ),
        "transactions_with_minimum_two_products": int(
            (item_counts >= 2).sum()
        ),
    }

    return transaction_ids, product_matrix, quality_report
