"""
Menjalankan seluruh alur analisis (Bab II - Bab V) dalam satu fungsi,
dipakai bersama oleh aplikasi Streamlit dan skrip run_pipeline.py.
"""

import config
from src import eda
from src.apriori import run_apriori
from src.association_rules import generate_association_rules, interpret_rule
from src.evaluation import holdout_evaluation
from src.export_results import create_summary_dataframe
from src.preprocessing import prepare_dataset

import pandas as pd


def build_interpretation(rules_df, total_transactions):
    """Tabel interpretasi untuk seluruh aturan yang lolos."""

    passed = rules_df[rules_df["Status"] == "Lolos"].reset_index(drop=True)

    rows = []
    for i, row in passed.iterrows():
        rows.append({
            "No": i + 1,
            "Antecedent": row["Produk X"],
            "Consequent": row["Produk Y"],
            "Support": row["Support"],
            "Confidence": row["Confidence"],
            "Lift": row["Lift"],
            "Leverage": row["Leverage"],
            "Conviction": row["Conviction"],
            "Interpretasi": interpret_rule(
                row, total_transactions, config.COMPANION_ITEMS
            ),
        })

    return pd.DataFrame(
        rows,
        columns=[
            "No", "Antecedent", "Consequent", "Support", "Confidence",
            "Lift", "Leverage", "Conviction", "Interpretasi",
        ],
    )


def run_analysis(
    source,
    minimum_support=config.MIN_SUPPORT,
    minimum_confidence=config.MIN_CONFIDENCE,
    minimum_lift=config.MIN_LIFT,
    maximum_itemset_size=config.MAX_ITEMSET_SIZE,
    minimum_items=config.MIN_TRANSACTION_ITEMS,
    drop_suspected_duplicates=False,
):
    prepared = prepare_dataset(
        source,
        minimum_items=minimum_items,
        drop_suspected_duplicates=drop_suspected_duplicates,
        suspect_min_items=config.SUSPECT_MIN_ITEMS,
    )

    data = prepared.binary_valid
    n = len(data)

    candidate_df, frequent_df, support_lookup, frequency_lookup = run_apriori(
        data, minimum_support, maximum_itemset_size
    )

    rules_df = generate_association_rules(
        support_lookup, frequency_lookup, n,
        minimum_confidence, minimum_lift,
    )

    interpretation = build_interpretation(rules_df, n)

    summary = create_summary_dataframe(
        total_raw_transactions=len(prepared.binary_all),
        total_transactions=n,
        total_products=data.shape[1],
        candidate_data=candidate_df,
        frequent_data=frequent_df,
        association_rules=rules_df,
        minimum_support=minimum_support,
        minimum_confidence=minimum_confidence,
        minimum_lift=minimum_lift,
    )

    try:
        holdout_detail, holdout_summary = holdout_evaluation(
            data, minimum_support, minimum_confidence, minimum_lift,
            maximum_itemset_size, config.HOLDOUT_TRAIN_FRACTION,
        )
    except ValueError:
        holdout_detail, holdout_summary = pd.DataFrame(), {}

    per_day, per_date = eda.daily_summary(prepared.quantity, prepared.dates)

    return {
        "prepared": prepared,
        "candidate_df": candidate_df,
        "frequent_df": frequent_df,
        "support_lookup": support_lookup,
        "frequency_lookup": frequency_lookup,
        "rules_df": rules_df,
        "interpretation": interpretation,
        "summary": summary,
        "holdout_detail": holdout_detail,
        "holdout_summary": holdout_summary,
        "eda_stats": eda.descriptive_statistics(prepared.quantity),
        "eda_products": eda.product_frequency_table(prepared.quantity),
        "eda_distribution": eda.items_per_receipt_distribution(prepared.quantity),
        "eda_per_day": per_day,
        "eda_per_date": per_date,
        "parameters": {
            "Minimum Support": minimum_support,
            "Minimum Confidence": minimum_confidence,
            "Minimum Lift": minimum_lift,
            "Ukuran Maksimum Itemset": maximum_itemset_size,
            "Minimum Jenis Produk per Nota": minimum_items,
            "Hapus Nota Isi Identik": drop_suspected_duplicates,
        },
    }
