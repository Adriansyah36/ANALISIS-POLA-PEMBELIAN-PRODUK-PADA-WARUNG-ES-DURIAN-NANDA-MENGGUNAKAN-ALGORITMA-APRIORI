
import pandas as pd

from src.apriori import (
    generate_candidates,
    count_itemset_frequency,
    run_apriori
)


# =====================================================
# TEST 1: PEMBENTUKAN KANDIDAT APRIORI
# =====================================================

def test_generate_candidates():
    previous_frequents = [
        (0, 1),
        (0, 2),
        (1, 2)
    ]

    candidates = generate_candidates(
        previous_frequents,
        itemset_size=3
    )

    assert candidates == [(0, 1, 2)]


# =====================================================
# TEST 2: PRUNING APRIORI
# =====================================================

def test_apriori_pruning():
    # Pasangan (1, 2) tidak tersedia.
    # Maka kandidat (0, 1, 2) harus ditolak.

    previous_frequents = [
        (0, 1),
        (0, 2)
    ]

    candidates = generate_candidates(
        previous_frequents,
        itemset_size=3
    )

    assert candidates == []


# =====================================================
# TEST 3: PERHITUNGAN FREKUENSI ITEMSET
# =====================================================

def test_count_itemset_frequency():
    data = pd.DataFrame({
        "Es Durian": [1, 1, 1, 0],
        "Air Mineral": [1, 1, 0, 1],
        "Bakwan": [0, 1, 1, 0]
    })

    frequency = count_itemset_frequency(
        data,
        ("Es Durian", "Air Mineral")
    )

    assert frequency == 2


# =====================================================
# TEST 4: PERHITUNGAN FREQUENT ITEMSET
# =====================================================

def test_run_apriori():
    data = pd.DataFrame({
        "A": [1, 1, 1, 0],
        "B": [1, 1, 0, 1],
        "C": [0, 1, 1, 1]
    })

    candidate_df, frequent_df, support_lookup, frequency_lookup = (
        run_apriori(
            binary_data=data,
            minimum_support=0.50,
            maximum_itemset_size=3
        )
    )

    # Memeriksa frekuensi masing-masing produk
    assert frequency_lookup[("A",)] == 3
    assert frequency_lookup[("B",)] == 3
    assert frequency_lookup[("C",)] == 3

    # Memeriksa frekuensi pasangan
    assert frequency_lookup[("A", "B")] == 2
    assert frequency_lookup[("A", "C")] == 2
    assert frequency_lookup[("B", "C")] == 2

    # Memeriksa Support pasangan
    assert support_lookup[("A", "B")] == 0.50

    # Tidak ada frequent 3-itemset
    assert ("A", "B", "C") not in support_lookup

    # Memastikan kandidat tiga produk tetap tercatat
    triple_candidate = candidate_df[
        candidate_df["Itemset"] == "A + B + C"
    ]

    assert len(triple_candidate) == 1
    assert triple_candidate.iloc[0]["Status"] == "Tidak Lolos"

    # Total frequent itemset adalah 3 produk + 3 pasangan
    assert len(frequent_df) == 6


# =====================================================
# TEST 5: VALIDASI DATA BINER
# =====================================================

def test_invalid_binary_data():
    data = pd.DataFrame({
        "A": [1, 0, 1],
        "B": [1, 2, 0]
    })

    try:
        run_apriori(data, minimum_support=0.50)
    except ValueError:
        return

    raise AssertionError(
        "Program seharusnya menolak nilai selain 0 dan 1."
    )
