from itertools import combinations
import math

import pandas as pd


ITEM_SEPARATOR = " + "


def split_itemset(text):
    """Memecah teks 'A + B' menjadi tuple produk (nama produk boleh memuat '+')."""
    return tuple(part.strip() for part in str(text).split(ITEM_SEPARATOR))


def interpret_rule(rule, total_transactions, companion_items=()):
    """
    Membuat kalimat interpretasi satu aturan asosiasi (Bab V).

    Dasar: pembagi support adalah jumlah transaksi yang dianalisis,
    bukan seluruh nota awal.
    """

    x, y = rule["Produk X"], rule["Produk Y"]
    confidence = rule["Confidence"] * 100
    support = rule["Support"] * 100
    lift = rule["Lift"]

    if lift > 1:
        relation = "hubungan positif (muncul bersama lebih sering dari kebetulan)"
    elif lift < 1:
        relation = "hubungan negatif (muncul bersama lebih jarang dari kebetulan)"
    else:
        relation = "tidak ada hubungan (independen)"

    text = (
        f"Dari transaksi yang mengandung {x}, sebanyak {confidence:.2f}% "
        f"juga mengandung {y}. Kombinasi ini muncul pada {support:.2f}% "
        f"dari {total_transactions:,} transaksi yang dianalisis. "
        f"Lift {lift:.2f} menunjukkan {relation}."
    )

    if any(item in companion_items for item in split_itemset(y)):
        text += (
            " Catatan: produk pendamping, sehingga perlu dinilai pemilik "
            "sebelum dijadikan paket promo."
        )

    return text


def explain_calculation(rule, total_transactions):
    """Uraian perhitungan langkah demi langkah satu aturan (Bab IV)."""

    n = total_transactions
    fx, fy, fxy = (
        int(rule["Frekuensi X"]),
        int(rule["Frekuensi Y"]),
        int(rule["Frekuensi X dan Y"]),
    )

    conviction = rule["Conviction"]
    conviction_text = "tak hingga" if math.isinf(conviction) else f"{conviction:.4f}"

    return "\n".join([
        f"Aturan : {rule['Produk X']}  ->  {rule['Produk Y']}",
        f"N (transaksi dianalisis)      = {n}",
        f"Frekuensi X                   = {fx}",
        f"Frekuensi Y                   = {fy}",
        f"Frekuensi X dan Y             = {fxy}",
        f"Support(X,Y)  = {fxy}/{n}            = {fxy / n:.4f}",
        f"Support(X)    = {fx}/{n}            = {fx / n:.4f}",
        f"Support(Y)    = {fy}/{n}            = {fy / n:.4f}",
        f"Confidence    = {fxy}/{fx} = {rule['Confidence']:.4f}",
        f"Lift          = {rule['Confidence']:.4f}/{fy / n:.4f} = {rule['Lift']:.4f}",
        f"Leverage      = {fxy / n:.4f} - ({fx / n:.4f} x {fy / n:.4f}) = {rule['Leverage']:.4f}",
        f"Conviction    = (1 - {fy / n:.4f}) / (1 - {rule['Confidence']:.4f}) = {conviction_text}",
        f"Status        = {rule['Status']}",
    ])


def generate_association_rules(
    support_lookup,
    frequency_lookup,
    total_transactions,
    minimum_confidence=0.50,
    minimum_lift=1.0,
):
    """
    Membentuk aturan asosiasi dari frequent itemset.

    Kolom hasil:
    Produk X, Produk Y, Frekuensi X, Frekuensi Y, Frekuensi X dan Y,
    Support, Confidence, Lift, Leverage, Conviction, Status.

    Leverage dan Conviction mengikuti materi Association Rule pada RPS
    minggu ke-12 (Support, Confidence, Lift, Conviction, Leverage).
    """

    if total_transactions <= 0:
        raise ValueError("Jumlah transaksi harus lebih dari 0.")

    if not 0 < minimum_confidence <= 1:
        raise ValueError("Minimum confidence harus lebih dari 0 dan maksimal 1.")

    if minimum_lift < 0:
        raise ValueError("Minimum lift tidak boleh negatif.")

    records = []

    for itemset, itemset_support in support_lookup.items():

        if len(itemset) < 2:
            continue

        for antecedent_size in range(1, len(itemset)):

            for antecedent in combinations(itemset, antecedent_size):

                consequent = tuple(
                    item for item in itemset if item not in antecedent
                )

                if (
                    antecedent not in support_lookup
                    or consequent not in support_lookup
                ):
                    continue

                support_x = support_lookup[antecedent]
                support_y = support_lookup[consequent]

                if support_x <= 0 or support_y <= 0:
                    continue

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
                    if (
                        confidence >= minimum_confidence
                        and lift >= minimum_lift
                    )
                    else "Tidak Lolos"
                )

                records.append({
                    "Produk X": ITEM_SEPARATOR.join(antecedent),
                    "Produk Y": ITEM_SEPARATOR.join(consequent),
                    "Frekuensi X": frequency_lookup[antecedent],
                    "Frekuensi Y": frequency_lookup[consequent],
                    "Frekuensi X dan Y": frequency_lookup[itemset],
                    "Support": itemset_support,
                    "Confidence": confidence,
                    "Lift": lift,
                    "Leverage": leverage,
                    "Conviction": conviction,
                    "Status": status,
                })

    columns = [
        "Produk X", "Produk Y", "Frekuensi X", "Frekuensi Y",
        "Frekuensi X dan Y", "Support", "Confidence", "Lift",
        "Leverage", "Conviction", "Status",
    ]

    rules_df = pd.DataFrame(records, columns=columns)

    if not rules_df.empty:
        rules_df = rules_df.sort_values(
            by=["Confidence", "Lift"], ascending=False
        ).reset_index(drop=True)

    return rules_df
