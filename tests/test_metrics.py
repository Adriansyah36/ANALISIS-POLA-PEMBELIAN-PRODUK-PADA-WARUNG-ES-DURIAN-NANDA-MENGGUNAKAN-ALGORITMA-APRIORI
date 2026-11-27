
import pandas as pd
import pytest

from src.apriori import run_apriori
from src.association_rules import generate_association_rules


def prepare_test_data():
    """
    Membuat dataset sederhana untuk menguji metrik.

    Terdapat empat transaksi:
    A muncul 3 kali.
    B muncul 2 kali.
    A dan B muncul bersama 2 kali.
    """

    return pd.DataFrame({
        "A": [1, 1, 1, 0],
        "B": [1, 1, 0, 0]
    })


def calculate_test_rules(minimum_confidence=0.50, minimum_lift=1.0):
    """Menjalankan Apriori dan membentuk aturan asosiasi."""

    data = prepare_test_data()

    _, _, support_lookup, frequency_lookup = run_apriori(
        binary_data=data,
        minimum_support=0.50,
        maximum_itemset_size=2
    )

    rules = generate_association_rules(
        support_lookup=support_lookup,
        frequency_lookup=frequency_lookup,
        total_transactions=len(data),
        minimum_confidence=minimum_confidence,
        minimum_lift=minimum_lift
    )

    return rules


# =====================================================
# TEST 1: SUPPORT
# =====================================================

def test_support_calculation():
    rules = calculate_test_rules()

    rule = rules[
        (rules["Produk X"] == "A")
        & (rules["Produk Y"] == "B")
    ].iloc[0]

    # Dua dari empat transaksi membeli A dan B
    assert rule["Support"] == pytest.approx(0.50)


# =====================================================
# TEST 2: CONFIDENCE
# =====================================================

def test_confidence_calculation():
    rules = calculate_test_rules()

    rule = rules[
        (rules["Produk X"] == "A")
        & (rules["Produk Y"] == "B")
    ].iloc[0]

    # A dan B muncul bersama 2 kali.
    # A muncul sebanyak 3 kali.
    assert rule["Confidence"] == pytest.approx(2 / 3)


# =====================================================
# TEST 3: LIFT
# =====================================================

def test_lift_calculation():
    rules = calculate_test_rules()

    rule = rules[
        (rules["Produk X"] == "A")
        & (rules["Produk Y"] == "B")
    ].iloc[0]

    # Confidence A -> B = 2/3
    # Support B = 2/4
    # Lift = (2/3) / (2/4)
    assert rule["Lift"] == pytest.approx(4 / 3)


# =====================================================
# TEST 4: FREKUENSI PRODUK
# =====================================================

def test_product_frequencies():
    rules = calculate_test_rules()

    rule = rules[
        (rules["Produk X"] == "A")
        & (rules["Produk Y"] == "B")
    ].iloc[0]

    assert rule["Frekuensi X"] == 3
    assert rule["Frekuensi Y"] == 2
    assert rule["Frekuensi X dan Y"] == 2


# =====================================================
# TEST 5: STATUS ATURAN ASOSIASI
# =====================================================

def test_association_rule_status():
    # Confidence minimum 70%, Lift minimum 1
    rules = calculate_test_rules(
        minimum_confidence=0.70,
        minimum_lift=1.0
    )

    rule_ab = rules[
        (rules["Produk X"] == "A")
        & (rules["Produk Y"] == "B")
    ].iloc[0]

    rule_ba = rules[
        (rules["Produk X"] == "B")
        & (rules["Produk Y"] == "A")
    ].iloc[0]

    # A -> B memiliki confidence 66,67%, sehingga tidak lolos
    assert rule_ab["Status"] == "Tidak Lolos"

    # B -> A memiliki confidence 100%, sehingga lolos
    assert rule_ba["Status"] == "Lolos"
