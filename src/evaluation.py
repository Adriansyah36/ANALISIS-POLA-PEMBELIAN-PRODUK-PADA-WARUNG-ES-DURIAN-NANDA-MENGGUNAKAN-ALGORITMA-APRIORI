"""
Bab V (Evaluasi).

Model association rule diuji dengan validasi hold-out berurutan waktu:
aturan dicari pada data awal (latih) lalu dihitung ulang pada data akhir
(uji). Aturan yang metriknya tetap memenuhi ambang pada data uji dinilai
stabil. Cara ini menjawab pertanyaan "apakah pola yang ditemukan hanya
kebetulan pada data tertentu atau tetap berlaku pada transaksi berikutnya".
"""

import pandas as pd

from src.apriori import run_apriori
from src.association_rules import generate_association_rules, split_itemset


def rule_metrics(binary_data, antecedent, consequent):
    """Frekuensi, support, confidence, lift satu aturan pada data tertentu."""

    n = len(binary_data)
    matrix = binary_data

    has_x = matrix[list(antecedent)].eq(1).all(axis=1)
    has_y = matrix[list(consequent)].eq(1).all(axis=1)

    freq_x = int(has_x.sum())
    freq_y = int(has_y.sum())
    freq_xy = int((has_x & has_y).sum())

    support = freq_xy / n if n else 0.0
    confidence = freq_xy / freq_x if freq_x else 0.0
    support_y = freq_y / n if n else 0.0
    lift = confidence / support_y if support_y else 0.0

    return {
        "Frekuensi X": freq_x,
        "Frekuensi X dan Y": freq_xy,
        "Support": support,
        "Confidence": confidence,
        "Lift": lift,
    }


def holdout_evaluation(
    binary_data,
    minimum_support,
    minimum_confidence,
    minimum_lift,
    maximum_itemset_size=5,
    train_fraction=0.70,
):
    """
    Validasi hold-out berurutan.

    Returns:
        detail  : tabel per aturan lolos pada data latih
        summary : ringkasan angka evaluasi
    """

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction harus di antara 0 dan 1.")

    cut = int(len(binary_data) * train_fraction)
    train = binary_data.iloc[:cut].reset_index(drop=True)
    test = binary_data.iloc[cut:].reset_index(drop=True)

    if train.empty or test.empty:
        raise ValueError("Data terlalu sedikit untuk validasi hold-out.")

    _, _, support_lookup, frequency_lookup = run_apriori(
        train, minimum_support, maximum_itemset_size
    )
    rules = generate_association_rules(
        support_lookup, frequency_lookup, len(train),
        minimum_confidence, minimum_lift,
    )

    passed = rules[rules["Status"] == "Lolos"].reset_index(drop=True)

    records = []
    for _, row in passed.iterrows():
        x = split_itemset(row["Produk X"])
        y = split_itemset(row["Produk Y"])
        m = rule_metrics(test, x, y)

        stable = (
            m["Confidence"] >= minimum_confidence
            and m["Lift"] >= minimum_lift
            and m["Frekuensi X dan Y"] > 0
        )

        records.append({
            "Produk X": row["Produk X"],
            "Produk Y": row["Produk Y"],
            "Confidence Latih": row["Confidence"],
            "Lift Latih": row["Lift"],
            "Confidence Uji": m["Confidence"],
            "Lift Uji": m["Lift"],
            "Selisih Confidence": m["Confidence"] - row["Confidence"],
            "Status Uji": "Stabil" if stable else "Tidak Stabil",
        })

    detail = pd.DataFrame(
        records,
        columns=[
            "Produk X", "Produk Y", "Confidence Latih", "Lift Latih",
            "Confidence Uji", "Lift Uji", "Selisih Confidence", "Status Uji",
        ],
    )

    stable_count = int((detail["Status Uji"] == "Stabil").sum()) if len(detail) else 0

    summary = {
        "Transaksi Latih": len(train),
        "Transaksi Uji": len(test),
        "Aturan Lolos (Latih)": len(detail),
        "Aturan Stabil (Uji)": stable_count,
        "Tingkat Stabilitas": (stable_count / len(detail)) if len(detail) else 0.0,
        "Rata-rata Selisih Confidence": (
            float(detail["Selisih Confidence"].mean()) if len(detail) else 0.0
        ),
    }

    return detail, summary
