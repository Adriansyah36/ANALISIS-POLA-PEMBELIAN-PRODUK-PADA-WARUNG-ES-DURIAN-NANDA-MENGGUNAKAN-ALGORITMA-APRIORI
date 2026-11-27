import math
from io import BytesIO

import pandas as pd


# =========================================================
# 1. MENGUBAH DATAFRAME MENJADI CSV
# =========================================================

def dataframe_to_csv(dataframe):
    """Mengubah DataFrame menjadi CSV (bytes) untuk tombol download."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Data yang diberikan harus berupa DataFrame.")

    return dataframe.replace(math.inf, "tak hingga").to_csv(
        index=False, sep=";", decimal=",", encoding="utf-8-sig"
    ).encode("utf-8-sig")


# =========================================================
# 2. FILE EXCEL DENGAN BEBERAPA SHEET
# =========================================================

PERCENT_COLUMNS = {
    "Support", "Confidence", "Persentase", "Persentase Transaksi",
    "Confidence Latih", "Confidence Uji", "Selisih Confidence",
    "Tingkat Stabilitas",
}
DECIMAL_COLUMNS = {
    "Lift", "Lift Latih", "Lift Uji", "Leverage", "Conviction",
    "Rata-rata", "Median", "Modus", "Std. Deviasi", "Q1", "Q3",
    "Rata-rata Kuantitas per Nota Pembeli",
}


def _prepare_for_excel(dataframe):
    frame = dataframe.copy()
    for column in frame.columns:
        if frame[column].dtype == float:
            frame[column] = frame[column].map(
                lambda v: "tak hingga" if isinstance(v, float) and math.isinf(v) else v
            )
    return frame


def create_excel_export(sheets):
    """
    Menulis beberapa DataFrame ke satu workbook.

    Args:
        sheets: dict {nama_sheet: DataFrame} (urutan dipertahankan).
    """

    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:

        for sheet_name, dataframe in sheets.items():

            if not isinstance(dataframe, pd.DataFrame):
                raise TypeError(f"{sheet_name} harus berupa DataFrame.")

            name = sheet_name[:31]
            _prepare_for_excel(dataframe).to_excel(
                writer, sheet_name=name, index=False
            )

            worksheet = writer.sheets[name]
            worksheet.freeze_panes = "A2"

            for column_cells in worksheet.columns:
                letter = column_cells[0].column_letter
                header = column_cells[0].value
                max_length = max(
                    len(str(c.value)) if c.value is not None else 0
                    for c in column_cells[:200]
                )
                worksheet.column_dimensions[letter].width = min(max_length + 3, 45)

                if header in PERCENT_COLUMNS:
                    number_format = "0.00%"
                elif header in DECIMAL_COLUMNS:
                    number_format = "0.00"
                else:
                    continue
                for cell in column_cells[1:]:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = number_format

            if worksheet.max_row > 1 and worksheet.max_column > 0:
                worksheet.auto_filter.ref = worksheet.dimensions

    output.seek(0)
    return output.getvalue()


# =========================================================
# 3. RINGKASAN HASIL APRIORI
# =========================================================

def create_summary_dataframe(
    total_raw_transactions,
    total_transactions,
    total_products,
    candidate_data,
    frequent_data,
    association_rules,
    minimum_support,
    minimum_confidence,
    minimum_lift,
):
    """
    Tabel ringkasan. Nilai dibuat sebagai teks agar bilangan bulat tidak
    berubah menjadi desimal (mis. 1295 bukan 1295.0).
    """

    rows = [
        ("Total Transaksi Awal", f"{total_raw_transactions:,}"),
        ("Transaksi Dikeluarkan", f"{total_raw_transactions - total_transactions:,}"),
        ("Transaksi Dianalisis", f"{total_transactions:,}"),
        ("Jumlah Produk", f"{total_products}"),
        ("Minimum Support", f"{minimum_support:.2%}"),
        ("Minimum Confidence", f"{minimum_confidence:.2%}"),
        ("Minimum Lift", f"{minimum_lift:.2f}"),
    ]

    maximum_size = (
        int(candidate_data["Ukuran Itemset"].max())
        if not candidate_data.empty
        else 0
    )

    for size in range(1, maximum_size + 1):
        candidates = int((candidate_data["Ukuran Itemset"] == size).sum())
        frequents = (
            int((frequent_data["Ukuran Itemset"] == size).sum())
            if not frequent_data.empty
            else 0
        )
        rows.append((f"Candidate C{size}", f"{candidates}"))
        rows.append((f"Frequent L{size}", f"{frequents}"))

    rows.append(("Seluruh Kandidat", f"{len(candidate_data)}"))
    rows.append(("Total Frequent Itemset", f"{len(frequent_data)}"))

    passed = (
        int((association_rules["Status"] == "Lolos").sum())
        if not association_rules.empty else 0
    )
    failed = (
        int((association_rules["Status"] == "Tidak Lolos").sum())
        if not association_rules.empty else 0
    )

    rows.extend([
        ("Total Association Rules", f"{len(association_rules)}"),
        ("Rules Lolos", f"{passed}"),
        ("Rules Tidak Lolos", f"{failed}"),
    ])

    return pd.DataFrame(rows, columns=["Indikator", "Nilai"])
