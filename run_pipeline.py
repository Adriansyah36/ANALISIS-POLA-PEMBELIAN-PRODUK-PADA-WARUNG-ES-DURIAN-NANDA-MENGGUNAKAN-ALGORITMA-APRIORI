"""
Menjalankan seluruh analisis tanpa antarmuka dan menyimpan hasilnya.

    python run_pipeline.py                 # pakai data/Rekap_Nota_Mentah.csv
    python run_pipeline.py path/ke/data.xlsx
"""

import sys
from pathlib import Path

import config
from src.export_results import create_excel_export
from src.pipeline import run_analysis


def to_sheets(result):
    prepared = result["prepared"]

    parameters = result["parameters"]
    parameter_df = (
        __import__("pandas").DataFrame(
            [(k, str(v)) for k, v in parameters.items()],
            columns=["Parameter", "Nilai"],
        )
    )

    mining = prepared.binary_valid.copy()
    mining.insert(0, prepared.id_column, prepared.valid_ids)

    sheets = {
        "Parameter": parameter_df,
        "Ringkasan": result["summary"],
        "Kualitas Data": prepared.quality,
        "Langkah Preprocess": prepared.steps,
        "Nota Isi Identik": prepared.suspects,
        "Statistik Deskriptif": result["eda_stats"],
        "Frekuensi Produk": result["eda_products"],
        "Distribusi Jenis Produk": result["eda_distribution"],
        "Data Siap Mining": mining,
        "Candidate Itemset": result["candidate_df"],
        "Frequent Itemset": result["frequent_df"],
        "Association Rules": result["rules_df"],
        "Rules Lolos": result["rules_df"][result["rules_df"]["Status"] == "Lolos"],
        "Rules Tidak Lolos": result["rules_df"][result["rules_df"]["Status"] == "Tidak Lolos"],
        "Interpretasi": result["interpretation"],
    }

    if not result["holdout_detail"].empty:
        sheets["Evaluasi Hold-out"] = result["holdout_detail"]

    return sheets


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else config.DEFAULT_RAW_DATASET
    result = run_analysis(source)

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = config.OUTPUT_DIR / "Hasil_Analisis_Apriori.xlsx"
    target.write_bytes(create_excel_export(to_sheets(result)))

    print(result["summary"].to_string(index=False))
    print("\nEvaluasi hold-out:", result["holdout_summary"])
    print("\nTersimpan:", target)


if __name__ == "__main__":
    main()
