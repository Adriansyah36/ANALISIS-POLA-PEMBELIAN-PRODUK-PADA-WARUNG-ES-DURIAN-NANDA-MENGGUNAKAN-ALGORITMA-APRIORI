"""
Bab II (Data Understanding) - Exploratory Data Analysis.

Statistik deskriptif, tabel frekuensi produk, dan sebaran transaksi.
"""

import pandas as pd


def describe_series(values, label):
    """Ukuran pemusatan dan sebaran satu variabel numerik."""

    values = pd.Series(values).astype(float)
    mode = values.mode()

    return {
        "Variabel": label,
        "N": int(values.count()),
        "Rata-rata": values.mean(),
        "Median": values.median(),
        "Modus": float(mode.iloc[0]) if not mode.empty else float("nan"),
        "Std. Deviasi": values.std(ddof=1),
        "Minimum": values.min(),
        "Q1": values.quantile(0.25),
        "Q3": values.quantile(0.75),
        "Maksimum": values.max(),
    }


def descriptive_statistics(quantity):
    """Statistik deskriptif jenis produk dan total kuantitas per nota."""

    kinds = (quantity > 0).sum(axis=1)
    totals = quantity.sum(axis=1)

    return pd.DataFrame([
        describe_series(kinds, "Jumlah jenis produk per nota"),
        describe_series(totals, "Total kuantitas per nota"),
    ])


def product_frequency_table(quantity):
    """Frekuensi transaksi dan kuantitas setiap produk (terurut)."""

    n = len(quantity)
    buyers = (quantity > 0).sum()
    total_qty = quantity.sum()

    table = pd.DataFrame({
        "Produk": quantity.columns,
        "Jumlah Transaksi": buyers.values,
        "Persentase Transaksi": buyers.values / n,
        "Total Kuantitas": total_qty.values,
        "Rata-rata Kuantitas per Nota Pembeli": (
            total_qty.values / buyers.replace(0, float("nan")).values
        ),
    })

    return table.sort_values(
        ["Jumlah Transaksi", "Produk"], ascending=[False, True]
    ).reset_index(drop=True)


def items_per_receipt_distribution(quantity):
    """Distribusi jumlah jenis produk dalam satu nota."""

    counts = (quantity > 0).sum(axis=1)
    distribution = counts.value_counts().sort_index()

    return pd.DataFrame({
        "Jumlah Jenis Produk": distribution.index,
        "Jumlah Transaksi": distribution.values,
        "Persentase": distribution.values / len(counts),
    })


def daily_summary(quantity, dates):
    """Jumlah nota per hari dalam seminggu dan per tanggal."""

    if dates is None:
        return None, None

    frame = pd.DataFrame({"Tanggal": dates, "Nota": 1})

    names = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    frame["Hari"] = frame["Tanggal"].dt.day_of_week.map(lambda i: names[int(i)])

    per_day = (
        frame.groupby("Hari")["Nota"].sum().reindex(names).fillna(0).astype(int)
        .rename_axis("Hari").reset_index(name="Jumlah Nota")
    )
    per_date = (
        frame.groupby("Tanggal")["Nota"].sum()
        .rename_axis("Tanggal").reset_index(name="Jumlah Nota")
    )

    return per_day, per_date
