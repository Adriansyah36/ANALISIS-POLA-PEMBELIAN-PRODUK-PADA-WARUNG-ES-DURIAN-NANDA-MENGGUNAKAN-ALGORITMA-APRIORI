"""
Bab III (Preprocess) sesuai RTM.

Alur:
1. Membaca data mentah (satu baris = satu nota, kolom produk = kuantitas).
2. Memeriksa kualitas data (missing value, nilai tidak valid, ID ganda,
   nota kosong, ketidaksesuaian hari-tanggal, isi nota identik).
3. Seleksi data   : hanya nota dengan minimal N jenis produk.
4. Transformasi   : kuantitas -> biner (1 = produk dibeli, 0 = tidak).
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


DATE_COLUMN = "Tanggal"
DAY_COLUMN = "Hari"
ID_COLUMN = "Kode Nota"

# Kolom bantu pada sheet Excel yang bukan produk.
HELPER_COLUMNS = (
    "Jumlah Jenis Produk",
    "Pemeriksaan Kombinasi",
    "Kunci Kombinasi",
    "Frekuensi Kombinasi",
    "Jumlah Sel Numerik",
    "Frekuensi Kode Transaksi",
    "Total Kuantitas per Transaksi",
    "Jumlah Transaksi Kosong",
    "Jumlah Pembelian Tertinggi",
)

DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


@dataclass
class PreparedData:
    """Seluruh keluaran tahap preprocessing."""

    id_column: str
    product_columns: list
    ids: pd.Series                 # ID semua nota (setelah opsi hapus duplikat)
    dates: object                  # Series tanggal atau None
    quantity: pd.DataFrame         # kuantitas semua nota
    binary_all: pd.DataFrame       # biner semua nota
    valid_mask: pd.Series          # nota yang lolos seleksi
    quantity_valid: pd.DataFrame
    binary_valid: pd.DataFrame     # data siap mining
    valid_ids: pd.Series
    valid_dates: object
    excluded_ids: list
    quality: pd.DataFrame          # tabel pemeriksaan kualitas data
    suspects: pd.DataFrame         # nota isi identik yang dicurigai
    steps: pd.DataFrame            # ringkasan langkah preprocessing
    removed_duplicate_ids: list


# =========================================================
# 1. MEMBACA DATA MENTAH
# =========================================================

def _read_table(source, sheet_name):
    name = getattr(source, "name", str(source))
    suffix = Path(name).suffix.lower()

    if suffix in (".xlsx", ".xlsm"):
        excel = pd.ExcelFile(source)
        sheet = (
            sheet_name
            if sheet_name in excel.sheet_names
            else excel.sheet_names[0]
        )
        return pd.read_excel(excel, sheet_name=sheet)

    if suffix == ".csv":
        if hasattr(source, "seek"):
            source.seek(0)
        try:
            data = pd.read_csv(
                source, sep=None, engine="python", encoding="utf-8-sig"
            )
        except Exception as error:
            raise ValueError(f"File CSV tidak dapat dibaca: {error}")
        return data

    raise ValueError("Format dataset harus CSV atau XLSX.")


def read_receipts(source, sheet_name="REKAP NOTA"):
    """
    Membaca data nota dan memisahkan kolom ID, tanggal, hari, serta produk.

    Returns:
        (DataFrame, id_column, product_columns, date_column, day_column)
    """

    if isinstance(source, (str, Path)) and not Path(source).exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {source}")

    data = _read_table(source, sheet_name)

    data.columns = [
        str(column).replace("\ufeff", "").strip() for column in data.columns
    ]

    data = data.loc[
        :, [c for c in data.columns if not c.lower().startswith("unnamed")]
    ]
    data = data.dropna(how="all").reset_index(drop=True)

    if data.shape[1] < 2 or data.empty:
        raise ValueError(
            "Dataset harus memiliki kolom ID nota dan minimal satu produk."
        )
#1
    id_column = ID_COLUMN if ID_COLUMN in data.columns else data.columns[0]

    columns = list(data.columns)
    start = columns.index(id_column) + 1

    product_columns = []
    for column in columns[start:]:
        if column in HELPER_COLUMNS:
            break
        product_columns.append(column)

    if not product_columns:
        raise ValueError("Tidak ditemukan kolom produk setelah kolom ID nota.")

    if pd.Index(product_columns).duplicated().any():
        raise ValueError("Terdapat nama produk yang duplikat.")

    date_column = DATE_COLUMN if DATE_COLUMN in data.columns else None
    day_column = DAY_COLUMN if DAY_COLUMN in data.columns else None

    return data, id_column, product_columns, date_column, day_column


# =========================================================
# 2. PEMERIKSAAN KUALITAS DATA
# =========================================================

def _detect_suspects(quantity, dates, suspect_min_items):
    """
    Nota dicurigai input ganda: isi (jenis dan jumlah produk) identik
    dengan nota lain pada tanggal yang sama (atau berurutan bila tanpa
    tanggal), dengan minimal `suspect_min_items` jenis produk.
    """
#2
    items = (quantity > 0).sum(axis=1)
    keys = quantity.astype(float).round(6).apply(tuple, axis=1)

    if dates is not None:
        groups = pd.Series(
            list(zip(dates.dt.strftime("%Y-%m-%d").fillna(""), keys)),
            index=quantity.index,
        )
        group_id = groups.map({k: i for i, k in enumerate(groups.unique())})
    else:
        group_id = (keys != keys.shift()).cumsum()

    group_size = group_id.map(group_id.value_counts())
    flagged = (group_size >= 2) & (items >= suspect_min_items)

    duplicate_order = group_id.groupby(group_id).cumcount()
    to_drop = flagged & (duplicate_order >= 1)

    return flagged, to_drop, group_id, items


def build_quality_report(
    ids,
    quantity,
    dates,
    days,
    n_missing,
    n_decimal,
    minimum_items,
    suspect_min_items,
):
    items = (quantity > 0).sum(axis=1)
    rows = []

    def add(check, result, action):
        rows.append(
            {"Pemeriksaan": check, "Hasil": str(result), "Tindakan": action}
        )

    add("Total nota", int(len(quantity)), "-")
    add("Jumlah produk", int(quantity.shape[1]), "-")
    add(
        "Sel kosong / bukan angka",
        int(n_missing),
        "Diisi 0 (produk dianggap tidak dipesan)",
    )
    add(
        "Kuantitas desimal",
        int(n_decimal),
        "Tetap dihitung sebagai dibeli bila > 0",
    )
    add("ID nota duplikat", int(ids.duplicated().sum()), "Proses dihentikan bila ada")
    add(
        "Nota tanpa produk",
        int((items == 0).sum()),
        "Dikeluarkan pada tahap seleksi",
    )
    add(
        "Nota dengan 1 jenis produk",
        int((items == 1).sum()),
        f"Dikeluarkan (association rule butuh >= {minimum_items} produk)",
    )
    add(
        f"Nota dengan >= {minimum_items} jenis produk",
        int((items >= minimum_items).sum()),
        "Dipakai sebagai data siap mining",
    )

    if dates is not None:
        add(
            "Tanggal tidak terbaca",
            int(dates.isna().sum()),
            "Diperiksa manual",
        )
        add(
            "Tanggal tidak berurutan",
            int((dates.diff().dt.days < 0).sum()),
            "Diperiksa manual",
        )
        if days is not None:
            expected = dates.dt.day_of_week.map(lambda i: DAY_NAMES[int(i)] if pd.notna(i) else "")
            mismatch = (
                days.astype(str).str.strip().str.lower()
                != expected.str.lower()
            ) & dates.notna()
            add(
                "Hari tidak sesuai tanggal",
                int(mismatch.sum()),
                "Diperiksa manual",
            )

    flagged, to_drop, _, _ = _detect_suspects(quantity, dates, suspect_min_items)
    add(
        f"Nota isi identik pada tanggal sama (>= {suspect_min_items} produk)",
        f"{int(flagged.sum())} nota ({int(to_drop.sum())} kelebihan)",
        "Ditandai; dapat dihapus lewat opsi aplikasi",
    )

    top_row = int(quantity.sum(axis=1).idxmax())
    add(
        "Kuantitas terbanyak dalam satu nota",
        f"{int(quantity.sum(axis=1).max())} porsi ({ids.iloc[top_row]})",
        "Diperiksa sebagai kemungkinan pencilan",
    )

    return pd.DataFrame(rows)


# =========================================================
# 3. PREPROCESSING LENGKAP
# =========================================================

def prepare_dataset(
    source,
    minimum_items=2,
    drop_suspected_duplicates=False,
    suspect_min_items=3,
    sheet_name="REKAP NOTA",
):
    """
    Menjalankan seluruh tahap preprocessing dan mengembalikan PreparedData.

    `source` dapat berupa path atau objek file (CSV/XLSX). Data biner (0/1)
    juga diterima karena merupakan kasus khusus dari data kuantitas.
    """

    table, id_column, product_columns, date_column, day_column = read_receipts(
        source, sheet_name
    )

    ids = table[id_column].fillna("").astype(str).str.strip()
    if (ids == "").any():
        raise ValueError("Ada ID transaksi yang kosong.")
    if ids.duplicated().any():
        raise ValueError(
            f"Ditemukan {int(ids.duplicated().sum())} ID transaksi duplikat. "
            "Periksa kembali identitas transaksi sebelum mining."
        )

    numeric = table[product_columns].apply(pd.to_numeric, errors="coerce")
    n_missing = int(numeric.isna().sum().sum())
    numeric = numeric.fillna(0)

    if (numeric < 0).any().any():
        raise ValueError("Ditemukan kuantitas negatif pada dataset.")

    n_decimal = int(((numeric % 1) != 0).sum().sum())
    quantity = numeric.astype(int) if n_decimal == 0 else numeric

    dates = None
    if date_column is not None:
        dates = pd.to_datetime(table[date_column], errors="coerce")
    days = table[day_column] if day_column is not None else None

    quality = build_quality_report(
        ids, quantity, dates, days, n_missing, n_decimal,
        minimum_items, suspect_min_items,
    )

    flagged, to_drop, group_id, _ = _detect_suspects(
        quantity, dates, suspect_min_items
    )

    suspects = pd.DataFrame(
        {
            id_column: ids[flagged],
            "Tanggal": dates[flagged].dt.strftime("%Y-%m-%d") if dates is not None else "",
            "Jenis Produk": (quantity[flagged] > 0).sum(axis=1),
            "Kelompok Identik": group_id[flagged],
            "Kelebihan (kandidat dihapus)": to_drop[flagged],
        }
    ).sort_values(["Kelompok Identik", id_column]).reset_index(drop=True)

    removed_ids = ids[to_drop].tolist() if drop_suspected_duplicates else []

    keep = ~to_drop if drop_suspected_duplicates else pd.Series(True, index=ids.index)
    ids_kept = ids[keep].reset_index(drop=True)
    quantity_kept = quantity[keep].reset_index(drop=True)
    dates_kept = dates[keep].reset_index(drop=True) if dates is not None else None
#3
    binary_all = (quantity_kept > 0).astype(int)
    item_counts = binary_all.sum(axis=1)
    valid_mask = item_counts >= minimum_items

    binary_valid = binary_all[valid_mask].reset_index(drop=True)
    quantity_valid = quantity_kept[valid_mask].reset_index(drop=True)
    valid_ids = ids_kept[valid_mask].reset_index(drop=True)
    valid_dates = (
        dates_kept[valid_mask].reset_index(drop=True)
        if dates_kept is not None
        else None
    )
    excluded_ids = ids_kept[~valid_mask].tolist()

    steps = pd.DataFrame(
        [
            ("1", "Pembacaan data mentah",
             f"{len(table):,} nota, {len(product_columns)} produk"),
            ("2", "Pembersihan nilai",
             f"{n_missing} sel kosong diisi 0; tidak ada nilai negatif"),
            ("3", "Pemeriksaan ID nota",
             "Tidak ada ID kosong atau duplikat"),
            ("4", "Deteksi nota isi identik",
             f"{int(flagged.sum())} nota ditandai; "
             + (f"{len(removed_ids)} nota dihapus"
                if drop_suspected_duplicates else "tidak ada yang dihapus")),
            ("5", f"Seleksi data (>= {minimum_items} jenis produk)",
             f"{len(excluded_ids):,} nota dikeluarkan, "
             f"{len(binary_valid):,} nota dianalisis"),
            ("6", "Transformasi ke biner",
             "Kuantitas > 0 menjadi 1, selain itu 0"),
            ("7", "Data siap mining",
             f"{len(binary_valid):,} transaksi x {len(product_columns)} produk"),
        ],
        columns=["No", "Tahap", "Keterangan"],
    )

    return PreparedData(
        id_column=id_column,
        product_columns=product_columns,
        ids=ids_kept,
        dates=dates_kept,
        quantity=quantity_kept,
        binary_all=binary_all,
        valid_mask=valid_mask,
        quantity_valid=quantity_valid,
        binary_valid=binary_valid,
        valid_ids=valid_ids,
        valid_dates=valid_dates,
        excluded_ids=excluded_ids,
        quality=quality,
        suspects=suspects,
        steps=steps,
        removed_duplicate_ids=removed_ids,
    )
