import math
import pandas as pd
import pytest

import config
from src.association_rules import generate_association_rules, explain_calculation
from src.apriori import run_apriori
from src.data_loader import load_dataset
from src.eda import descriptive_statistics, product_frequency_table
from src.evaluation import holdout_evaluation
from src.pipeline import run_analysis
from src.preprocessing import prepare_dataset


def test_leverage_and_conviction_metrics():
    data = pd.DataFrame({
        "A": [1, 1, 1, 0],
        "B": [1, 1, 0, 0],
    })
    _, _, sup, freq = run_apriori(data, minimum_support=0.50, maximum_itemset_size=2)
    rules = generate_association_rules(sup, freq, len(data), minimum_confidence=0.50, minimum_lift=1.0)

    ab = rules[(rules["Produk X"] == "A") & (rules["Produk Y"] == "B")].iloc[0]
    ba = rules[(rules["Produk X"] == "B") & (rules["Produk Y"] == "A")].iloc[0]

    # Support(A,B)=0.5, Support(A)=0.75, Support(B)=0.5 -> Leverage = 0.5 - 0.375 = 0.125
    assert ab["Leverage"] == pytest.approx(0.125)
    # Conviction(A->B) = (1 - 0.5) / (1 - 2/3) = 0.5 / (1/3) = 1.5
    assert ab["Conviction"] == pytest.approx(1.5)
    # Confidence(B->A) = 1.0 -> Conviction = inf
    assert math.isinf(ba["Conviction"])

    explanation = explain_calculation(ab, len(data))
    assert "Leverage" in explanation and "Conviction" in explanation


def test_prepare_raw_dataset_and_eda():
    prepared = prepare_dataset(config.DEFAULT_RAW_DATASET, minimum_items=2)
    assert len(prepared.binary_all) == 1469
    assert len(prepared.binary_valid) == 1295
    assert len(prepared.excluded_ids) == 174
    assert prepared.binary_valid.shape[1] == 35
    assert len(prepared.suspects) == 17

    stats = descriptive_statistics(prepared.quantity)
    assert len(stats) == 2
    assert stats.iloc[0]["Rata-rata"] == pytest.approx(5733 / 1469)

    freq_tbl = product_frequency_table(prepared.quantity)
    assert freq_tbl.iloc[0]["Produk"] == "Es Teler Durian"
    assert freq_tbl.iloc[0]["Jumlah Transaksi"] == 898


def test_full_pipeline_and_holdout():
    result = run_analysis(config.DEFAULT_RAW_DATASET)
    assert len(result["candidate_df"]) == 391
    assert len(result["frequent_df"]) == 67
    assert len(result["rules_df"]) == 90
    assert (result["rules_df"]["Status"] == "Lolos").sum() == 12
    assert (result["rules_df"]["Status"] == "Tidak Lolos").sum() == 78
    assert result["holdout_summary"]["Transaksi Latih"] == 906
    assert result["holdout_summary"]["Transaksi Uji"] == 389


def test_data_loader_ignores_helper_columns(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text(
        "Kode Nota;Es Durian;Bakwan;Jumlah Jenis Produk\n"
        "N01;1;1;2\n"
        "N02;1;0;1\n",
        encoding="utf-8-sig",
    )
    ids, mat, rep = load_dataset(csv_file)
    assert list(mat.columns) == ["Es Durian", "Bakwan"]
    assert rep["total_products"] == 2
