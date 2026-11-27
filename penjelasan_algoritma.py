"""
Script Penjelas Algoritma Dasar Penelitian (Step-by-Step)
Judul: Analisis Pola Pembelian Produk pada Warung Es Durian Nanda
       Menggunakan Algoritma Apriori

Script ini memanggil langsung modul-modul asli pada folder `src/` (implementasi
murni Python/NumPy/Pandas dari nol tanpa library instan seperti mlxtend) untuk
menampilkan cara kerja setiap tahapan algoritma beserta hasil nyatanya.

Cara menjalankan dari folder project_apriori_es_durian_nanda:
    python penjelasan_algoritma.py
"""

import config
from src.apriori import generate_candidates, run_apriori
from src.association_rules import (
    explain_calculation,
    generate_association_rules,
    interpret_rule,
    split_itemset,
)
from src.evaluation import holdout_evaluation
from src.preprocessing import prepare_dataset


def cetak_judul(teks: str) -> None:
    print("\n" + "=" * 76)
    print(teks)
    print("=" * 76)


def main() -> None:
    cetak_judul("TAHAP 1: PREPROCESSING & TRANSFORMASI BINER (src/preprocessing.py)")
    prepared = prepare_dataset(
        source=config.DEFAULT_RAW_DATASET,
        minimum_items=config.MIN_TRANSACTION_ITEMS,
        drop_suspected_duplicates=False,
        suspect_min_items=config.SUSPECT_MIN_ITEMS,
    )

    print(f"- Sumber dataset         : {config.DEFAULT_RAW_DATASET.name}")
    print(f"- Total nota awal        : {len(prepared.binary_all):,} nota")
    print(f"- Jumlah menu produk     : {len(prepared.product_columns)} produk")
    print(f"- Nota < 2 jenis produk  : {len(prepared.excluded_ids):,} nota (dikeluarkan)")
    print(f"- Transaksi siap mining  : {len(prepared.binary_valid):,} nota (N = {len(prepared.binary_valid)})")
    print("\nRingkasan 7 Langkah Preprocessing:")
    print(prepared.steps.to_string(index=False))

    cetak_judul("TAHAP 2: ALGORITMA APRIORI - JOIN, PRUNE, & MINIMUM SUPPORT (src/apriori.py)")
    print(
        f"Parameter aktif: Min. Support = {config.MIN_SUPPORT:.0%}, "
        f"Max Ukuran Itemset = {config.MAX_ITEMSET_SIZE}"
    )

    candidate_df, frequent_df, support_lookup, frequency_lookup = run_apriori(
        binary_data=prepared.binary_valid,
        minimum_support=config.MIN_SUPPORT,
        maximum_itemset_size=config.MAX_ITEMSET_SIZE,
    )

    max_k = int(candidate_df["Ukuran Itemset"].max())
    print("\nRekapitulasi Iterasi Kandidat (Ck) -> Frequent Itemset (Lk):")
    for k in range(1, max_k + 1):
        c_k = int((candidate_df["Ukuran Itemset"] == k).sum())
        l_k = int((frequent_df["Ukuran Itemset"] == k).sum())
        print(f"  Iterasi k={k}: C{k} = {c_k:3d} kandidat  -->  L{k} = {l_k:2d} frequent itemset (Support >= 5%)")

    print(f"\nTotal keseluruhan: {len(candidate_df)} kandidat diperiksa, {len(frequent_df)} lolos menjadi Frequent Itemset.")

    # Contoh nyata cara kerja fungsi generate_candidates (Join & Prune)
    contoh_l2 = [(0, 1), (0, 2), (1, 2), (1, 3)]
    hasil_c3 = generate_candidates(contoh_l2, itemset_size=3)
    print("\nContoh ilustrasi fungsi generate_candidates (Join & Prune):")
    print(f"  Misal L2 (indeks produk) = {contoh_l2}")
    print(f"  Hasil Join + Prune C3    = {hasil_c3}")
    print("  Penjelasan: (0,1) dan (0,2) memiliki prefix sama (0,) -> digabung jadi (0,1,2).")
    print("  Seluruh subset ukuran 2 dari (0,1,2) yaitu (0,1), (0,2), (1,2) ada di L2 -> LOLOS PRUNE.")
    print("  Sedangkan (1,2) dan (1,3) digabung jadi (1,2,3), tetapi subset (2,3) tidak ada di L2 -> DIPANGKAS (PRUNE).")

    cetak_judul("TAHAP 3: PEMBENTUKAN ASSOCIATION RULES (src/association_rules.py)")
    print(
        f"Parameter aktif: Min. Confidence = {config.MIN_CONFIDENCE:.0%}, "
        f"Min. Lift = {config.MIN_LIFT:.2f}"
    )

    total_n = len(prepared.binary_valid)
    rules_df = generate_association_rules(
        support_lookup=support_lookup,
        frequency_lookup=frequency_lookup,
        total_transactions=total_n,
        minimum_confidence=config.MIN_CONFIDENCE,
        minimum_lift=config.MIN_LIFT,
    )

    passed_df = rules_df[rules_df["Status"] == "Lolos"].reset_index(drop=True)
    failed_df = rules_df[rules_df["Status"] == "Tidak Lolos"].reset_index(drop=True)

    print(f"- Total kandidat aturan dari L2 & L3 : {len(rules_df)} aturan")
    print(f"- Aturan Lolos (Conf >= 50%, Lift>=1): {len(passed_df)} aturan")
    print(f"- Aturan Tidak Lolos                 : {len(failed_df)} aturan\n")

    kolom_tampil = ["Produk X", "Produk Y", "Frekuensi X", "Frekuensi X dan Y", "Support", "Confidence", "Lift"]
    print("Daftar 12 Aturan Asosiasi yang Lolos:")
    tampil = passed_df[kolom_tampil].copy()
    tampil["Support"] = tampil["Support"].map(lambda v: f"{v:.2%}")
    tampil["Confidence"] = tampil["Confidence"].map(lambda v: f"{v:.2%}")
    tampil["Lift"] = tampil["Lift"].map(lambda v: f"{v:.2f}")
    print(tampil.to_string(index=True))

    print("\nContoh Uraian Perhitungan Matematis Aturan Terbaik (#1):")
    print("-" * 60)
    print(explain_calculation(passed_df.iloc[0], total_n))
    print("-" * 60)
    print("Interpretasi Bisnis:")
    print(interpret_rule(passed_df.iloc[0], total_n, config.COMPANION_ITEMS))

    cetak_judul("TAHAP 4: EVALUASI STABILITAS HOLD-OUT 70% : 30% (src/evaluation.py)")
    holdout_detail, holdout_summary = holdout_evaluation(
        binary_data=prepared.binary_valid,
        minimum_support=config.MIN_SUPPORT,
        minimum_confidence=config.MIN_CONFIDENCE,
        minimum_lift=config.MIN_LIFT,
        maximum_itemset_size=config.MAX_ITEMSET_SIZE,
        train_fraction=config.HOLDOUT_TRAIN_FRACTION,
    )
    for k, v in holdout_summary.items():
        if isinstance(v, float):
            print(f"- {k:30s}: {v:.2%}")
        else:
            print(f"- {k:30s}: {v}")

    cetak_judul("TAHAP 5: LOGIKA SIMULASI REKOMENDASI KASIR (app.py)")
    keranjang = {"Laksa Kuah"}
    print(f"Simulasi pesanan pelanggan di kasir: {keranjang}")
    rekomendasi = []
    for _, row in passed_df.iterrows():
        ant = set(split_itemset(row["Produk X"]))
        con = set(split_itemset(row["Produk Y"]))
        if ant.issubset(keranjang) and not con.issubset(keranjang):
            rekomendasi.append(
                f"  -> Rekomendasikan '{row['Produk Y']}' "
                f"(Confidence {row['Confidence']:.2%}, Lift {row['Lift']:.2f})"
            )
    for r in rekomendasi:
        print(r)


if __name__ == "__main__":
    main()
