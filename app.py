"""
Aplikasi Simulasi & Sistem Penambangan Data - Warung Es Durian Nanda
Dilengkapi Menu Dashboard Eksekutif, Simulasi Rekomendasi Kasir, serta
Tahapan Lengkap CRISP-DM sesuai RTM INF11121 Penambangan Data (Bab I - Bab VI).
"""

import math
import pandas as pd
import streamlit as st

import config
from run_pipeline import to_sheets
from src.association_rules import explain_calculation, split_itemset
from src.export_results import create_excel_export, dataframe_to_csv
from src.pipeline import run_analysis
from src.visualization import (
    create_confidence_chart,
    create_daily_trend_chart,
    create_day_chart,
    create_holdout_chart,
    create_items_distribution_chart,
    create_itemset_chart,
    create_lift_chart,
    create_product_frequency_chart,
    create_rule_status_chart,
    create_rules_scatter_chart,
)


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title=f"{config.APP_TITLE} - {config.APP_SUBTITLE}",
    page_icon="📊",
    layout="wide",
)

st.title(config.APP_TITLE)
st.caption(
    f"**{config.APP_SUBTITLE}** · {config.COURSE_NAME} ({config.SEMESTER_LABEL}) · "
    f"{config.APP_DESCRIPTION}"
)


# =========================================================
# 2. SIDEBAR: MENU NAVIGASI & PENGATURAN SIMULASI
# =========================================================

st.sidebar.title("🧭 Menu Aplikasi")
active_menu = st.sidebar.radio(
    "Pilih halaman:",
    options=[
        "Dashboard",
        "Simulasi Rekomendasi Kasir",
        "1. Business & Data Understanding",
        "2. Preprocess Data",
        "3. Model Apriori (Itemset)",
        "4. Association Rules & Hitungan",
        "5. Evaluasi & Visualisasi",
        "6. Penerapan & Ekspor",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.title("Pengaturan Simulasi")

with st.sidebar.expander("1. Sumber Data Transaksi", expanded=False):
    data_choice = st.radio(
        "Pilih sumber dataset",
        options=[
            "Data Mentah Nota (Rekap_Nota_Mentah.csv)",
            "Data Biner Siap Mining (Data_Siap_Mining.csv)",
            "Unggah File Baru (CSV / XLSX)",
        ],
        index=0,
    )
    uploaded_file = None
    if data_choice == "Unggah File Baru (CSV / XLSX)":
        uploaded_file = st.file_uploader(
            "Unggah file nota (kuantitas atau biner)",
            type=["csv", "xlsx", "xlsm"],
        )

with st.sidebar.expander("2. Opsi Preprocessing", expanded=False):
    minimum_items = st.number_input(
        "Minimum jenis produk per nota",
        min_value=1,
        max_value=10,
        value=config.MIN_TRANSACTION_ITEMS,
        step=1,
        help="Association rule membutuhkan minimal 2 jenis produk dalam satu nota.",
    )
    drop_duplicates = st.checkbox(
        "Hapus nota isi identik di tanggal sama",
        value=False,
        help=(
            f"Menghapus nota berlebih yang memiliki komposisi & porsi identik "
            f"(>= {config.SUSPECT_MIN_ITEMS} jenis menu) pada tanggal yang sama."
        ),
    )

st.sidebar.subheader("Parameter Algoritma Apriori")
minimum_support = st.sidebar.number_input(
    "Minimum Support",
    min_value=0.001,
    max_value=1.0,
    value=config.MIN_SUPPORT,
    step=0.01,
    format="%.3f",
)

minimum_confidence = st.sidebar.number_input(
    "Minimum Confidence",
    min_value=0.001,
    max_value=1.0,
    value=config.MIN_CONFIDENCE,
    step=0.01,
    format="%.3f",
)

minimum_lift = st.sidebar.number_input(
    "Minimum Lift",
    min_value=0.0,
    max_value=100.0,
    value=config.MIN_LIFT,
    step=0.1,
    format="%.2f",
)

maximum_itemset_size = st.sidebar.slider(
    "Ukuran maksimum itemset",
    min_value=2,
    max_value=8,
    value=config.MAX_ITEMSET_SIZE,
)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Ketua Tim: {config.TEAM_MEMBERS[0][0]} – {config.TEAM_MEMBERS[0][1]}"
)


# =========================================================
# 3. MENJALANKAN PIPELINE ANALISIS
# =========================================================

if data_choice == "Unggah File Baru (CSV / XLSX)":
    if uploaded_file is None:
        st.info("Silakan unggah file CSV atau XLSX transaksi nota pada panel pengaturan di sebelah kiri.")
        st.stop()
    source = uploaded_file
elif data_choice.startswith("Data Mentah") and config.DEFAULT_RAW_DATASET.exists():
    source = config.DEFAULT_RAW_DATASET
else:
    source = config.DEFAULT_DATASET

try:
    result = run_analysis(
        source=source,
        minimum_support=minimum_support,
        minimum_confidence=minimum_confidence,
        minimum_lift=minimum_lift,
        maximum_itemset_size=maximum_itemset_size,
        minimum_items=minimum_items,
        drop_suspected_duplicates=drop_duplicates,
    )
except Exception as error:
    st.error(f"Gagal memproses dataset: {error}")
    st.stop()

prepared = result["prepared"]
candidate_df = result["candidate_df"]
frequent_df = result["frequent_df"]
rules_df = result["rules_df"]
interpretation_df = result["interpretation"]
summary_df = result["summary"]
holdout_detail = result["holdout_detail"]
holdout_summary = result["holdout_summary"]

total_raw = len(prepared.binary_all)
total_valid = len(prepared.binary_valid)
total_products = prepared.binary_valid.shape[1]
total_excluded = len(prepared.excluded_ids)
total_qty_sold = int(prepared.quantity.sum().sum())

passed_df = (
    rules_df[rules_df["Status"] == "Lolos"].reset_index(drop=True)
    if not rules_df.empty
    else pd.DataFrame()
)
failed_df = (
    rules_df[rules_df["Status"] == "Tidak Lolos"].reset_index(drop=True)
    if not rules_df.empty
    else pd.DataFrame()
)
rules_passed = len(passed_df)
rules_failed = len(failed_df)


def _format_rules_for_display(df):
    disp = df.copy()
    disp["Support"] = disp["Support"] * 100
    disp["Confidence"] = disp["Confidence"] * 100
    disp["Conviction"] = disp["Conviction"].map(
        lambda v: "∞" if isinstance(v, float) and math.isinf(v) else f"{v:.2f}"
    )
    return disp.style.format({
        "Support": "{:.2f}%",
        "Confidence": "{:.2f}%",
        "Lift": "{:.2f}",
        "Leverage": "{:.4f}",
    })


# =========================================================
# MENU 0: DASHBOARD UTAMA
# =========================================================

if "Dashboard" in active_menu:
    st.header("📊 Dashboard Ringkasan Eksekutif & Hasil Apriori")

    if prepared.dates is not None and prepared.dates.notna().any():
        d_min = prepared.dates.min().strftime("%d %b %Y")
        d_max = prepared.dates.max().strftime("%d %b %Y")
        periode_text = f"Periode Transaksi: **{d_min} – {d_max}**"
    else:
        periode_text = "Sumber Data: **Matriks Transaksi Biner**"

    st.markdown(
        f"{periode_text} · Parameter Aktif: "
        f"**Min. Support {minimum_support:.1%}** | "
        f"**Min. Confidence {minimum_confidence:.1%}** | "
        f"**Min. Lift {minimum_lift:.2f}**"
    )

    # Baris KPI 1: Indikator Data & Penjualan
    top_prod_row = result["eda_products"].iloc[0]
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric(
        "Total Nota Awal",
        f"{total_raw:,}",
        delta=f"{total_products} jenis menu",
        delta_color="off",
    )
    r1c2.metric(
        "Transaksi Dianalisis",
        f"{total_valid:,}",
        delta=f"-{total_excluded:,} nota (< {minimum_items} menu)",
        delta_color="off",
    )
    r1c3.metric(
        "Total Kuantitas Terjual",
        f"{total_qty_sold:,} porsi",
        delta=f"Rata-rata {total_qty_sold / total_raw:.2f} porsi/nota",
        delta_color="off",
    )
    r1c4.metric(
        "Produk Terlaris",
        str(top_prod_row["Produk"]),
        delta=f"{int(top_prod_row['Jumlah Transaksi']):,} nota ({top_prod_row['Persentase Transaksi']:.1%})",
    )

    # Baris KPI 2: Indikator Model Apriori & Evaluasi
    l1_cnt = int((frequent_df["Ukuran Itemset"] == 1).sum()) if not frequent_df.empty else 0
    l2_cnt = int((frequent_df["Ukuran Itemset"] == 2).sum()) if not frequent_df.empty else 0
    l3_cnt = int((frequent_df["Ukuran Itemset"] == 3).sum()) if not frequent_df.empty else 0

    best_conf_val = f"{passed_df['Confidence'].max():.2%}" if not passed_df.empty else "-"
    best_conf_rule = (
        f"{passed_df.iloc[0]['Produk X']} → {passed_df.iloc[0]['Produk Y']}"
        if not passed_df.empty
        else "Belum ada aturan lolos"
    )
    stab_val = (
        f"{holdout_summary['Tingkat Stabilitas']:.1%}"
        if holdout_summary
        else "-"
    )
    stab_sub = (
        f"{holdout_summary['Aturan Stabil (Uji)']}/{holdout_summary['Aturan Lolos (Latih)']} aturan stabil di uji"
        if holdout_summary
        else "Data uji tidak tersedia"
    )

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric(
        "Total Frequent Itemset",
        f"{len(frequent_df):,}",
        delta=f"L1: {l1_cnt} | L2: {l2_cnt} | L3: {l3_cnt}",
        delta_color="off",
    )
    r2c2.metric(
        "Aturan Asosiasi Lolos",
        f"{rules_passed:,} / {len(rules_df):,}",
        delta=f"{rules_failed:,} tidak lolos",
        delta_color="off",
    )
    r2c3.metric(
        "Confidence Tertinggi",
        best_conf_val,
        delta=best_conf_rule,
        delta_color="off",
    )
    r2c4.metric(
        "Stabilitas Hold-out (70:30)",
        stab_val,
        delta=stab_sub,
        delta_color="off",
    )

    st.markdown("---")

    # Baris Grafik 1: Tren Harian (atau Hari) & Scatter Support vs Confidence
    g1_left, g1_right = st.columns(2)
    with g1_left:
        trend_chart = create_daily_trend_chart(result["eda_per_date"])
        if trend_chart is not None:
            st.plotly_chart(trend_chart, width="stretch")
        else:
            dist_chart = create_items_distribution_chart(result["eda_distribution"])
            st.plotly_chart(dist_chart, width="stretch")

    with g1_right:
        scatter_chart = create_rules_scatter_chart(
            rules_df, minimum_confidence, minimum_lift
        )
        if scatter_chart is not None:
            st.plotly_chart(scatter_chart, width="stretch")
        else:
            st.info("Belum ada aturan asosiasi untuk ditampilkan pada peta sebaran.")

    # Baris Grafik 2: Top 10 Produk & Perbandingan Candidate vs Frequent Itemset
    g2_left, g2_right = st.columns(2)
    with g2_left:
        top10_chart = create_product_frequency_chart(
            prepared.binary_all,
            top_n=10,
            basis_label=f"{total_raw:,} seluruh nota",
        )
        if top10_chart is not None:
            st.plotly_chart(top10_chart, width="stretch")

    with g2_right:
        itemset_chart = create_itemset_chart(candidate_df, frequent_df)
        if itemset_chart is not None:
            st.plotly_chart(itemset_chart, width="stretch")

    # Baris Grafik 3: Confidence & Status Rules
    g3_left, g3_right = st.columns([3, 2])
    with g3_left:
        conf_chart = create_confidence_chart(rules_df, top_n=10)
        if conf_chart is not None:
            st.plotly_chart(conf_chart, width="stretch")
    with g3_right:
        status_chart = create_rule_status_chart(rules_df)
        if status_chart is not None:
            st.plotly_chart(status_chart, width="stretch")

    st.markdown("---")
    st.subheader("🏆 Rekomendasi Paket Menu Utama (Aturan Lolos Non-Pendamping)")
    if interpretation_df.empty:
        st.info("Tidak ditemukan aturan lolos pada kombinasi parameter saat ini.")
    else:
        bundling_df = interpretation_df[
            ~interpretation_df["Consequent"].isin(config.COMPANION_ITEMS)
        ].reset_index(drop=True)

        if bundling_df.empty:
            bundling_df = interpretation_df.copy()

        bundling_disp = bundling_df[
            ["Antecedent", "Consequent", "Support", "Confidence", "Lift", "Interpretasi"]
        ].copy()
        st.dataframe(
            bundling_disp.style.format({
                "Support": "{:.2%}",
                "Confidence": "{:.2%}",
                "Lift": "{:.2f}",
            }),
            width="stretch",
            hide_index=True,
        )


# =========================================================
# MENU 1: SIMULASI REKOMENDASI KASIR INTERAKTIF
# =========================================================

elif "Simulasi Rekomendasi Kasir" in active_menu:
    st.header("🛒 Simulasi Keranjang Pesanan & Rekomendasi Menu Kasir")
    st.write(
        "Pilih satu atau beberapa menu yang sedang dipesan pelanggan untuk melihat "
        "rekomendasi menu tambahan (*upselling* / *bundling*) berdasarkan aturan "
        "asosiasi Apriori dan histori transaksi Warung Es Durian Nanda."
    )

    all_products = list(prepared.product_columns)
    default_pick = ["Laksa Kuah"] if "Laksa Kuah" in all_products else all_products[:1]

    selected_items = st.multiselect(
        "Masukkan menu dalam keranjang pelanggan:",
        options=all_products,
        default=default_pick,
    )

    if not selected_items:
        st.info("Pilih minimal satu menu produk di atas untuk menjalankan simulasi.")
    else:
        selected_set = set(selected_items)

        # 1. Mencari aturan asosiasi yang antecedent-nya merupakan subset pesanan pelanggan
        matched_rules = []
        if not rules_df.empty:
            for _, row in rules_df.iterrows():
                ant_items = set(split_itemset(row["Produk X"]))
                con_items = set(split_itemset(row["Produk Y"]))
                if ant_items.issubset(selected_set) and not con_items.issubset(selected_set):
                    matched_rules.append(row)

        matched_df = pd.DataFrame(matched_rules)

        # 2. Menghitung kemunculan historis langsung dari matriks transaksi
        mask_basket = prepared.binary_valid[selected_items].eq(1).all(axis=1)
        basket_count = int(mask_basket.sum())

        s1, s2, s3 = st.columns(3)
        s1.metric("Jumlah Menu Dipilih", f"{len(selected_items)} menu")
        s2.metric(
            "Nota Historis Memuat Pesanan Ini",
            f"{basket_count:,} nota",
            delta=f"{basket_count / total_valid:.2%} dari transaksi dianalisis",
            delta_color="off",
        )
        passed_matches = (
            int((matched_df["Status"] == "Lolos").sum())
            if not matched_df.empty
            else 0
        )
        s3.metric("Aturan Rekomendasi Lolos", f"{passed_matches} aturan")

        st.subheader("1. Rekomendasi Berdasarkan Aturan Asosiasi Apriori")
        if matched_df.empty:
            st.info(
                "Belum ada aturan pada daftar Frequent Itemset yang dipicu oleh pilihan ini "
                "dengan ambang Minimum Support saat ini. Lihat tabel frekuensi pendamping di bawah."
            )
        else:
            matched_df = matched_df.sort_values(
                by=["Status", "Confidence", "Lift"],
                ascending=[True, False, False],
            ).reset_index(drop=True)
            st.dataframe(
                _format_rules_for_display(matched_df),
                width="stretch",
                hide_index=True,
            )

        st.subheader("2. Peluang Pembelian Menu Tambahan dari Data Historis")
        if basket_count == 0:
            st.warning("Kombinasi pesanan tersebut belum pernah muncul bersamaan dalam 1 nota.")
        else:
            remaining_cols = [c for c in all_products if c not in selected_set]
            co_counts = prepared.binary_valid.loc[mask_basket, remaining_cols].sum()
            co_df = (
                pd.DataFrame({
                    "Rekomendasi Menu Tambahan": co_counts.index,
                    "Frekuensi Dibeli Bersama": co_counts.values,
                    "Peluang Tambah Menu (Confidence)": co_counts.values / basket_count,
                    "Kategori": [
                        "Produk Pendamping" if c in config.COMPANION_ITEMS else "Menu Utama / Paket"
                        for c in co_counts.index
                    ],
                })
                .query("`Frekuensi Dibeli Bersama` > 0")
                .sort_values("Frekuensi Dibeli Bersama", ascending=False)
                .head(10)
                .reset_index(drop=True)
            )
            st.dataframe(
                co_df.style.format({"Peluang Tambah Menu (Confidence)": "{:.2%}"}),
                width="stretch",
                hide_index=True,
            )


# =========================================================
# MENU 2: BUSINESS & DATA UNDERSTANDING (BAB I & II RTM)
# =========================================================

elif "1. Business & Data Understanding" in active_menu:
    st.header("Bab I & II — Pemahaman Masalah dan Eksplorasi Data (EDA)")

    with st.expander("Ringkasan Business Understanding & Identitas Tim", expanded=True):
        st.markdown(
            f"**Judul Proyek:** {config.PROJECT_TITLE}  \n"
            "**Permasalahan Mitra:** Warung Es Durian Nanda memiliki catatan nota penjualan "
            "historis untuk 35 menu makanan & minuman, tetapi belum dimanfaatkan untuk "
            "mengidentifikasi kombinasi menu yang sering dibeli bersamaan dalam satu transaksi.  \n"
            "**Tujuan Penambangan Data:** Menemukan pola asosiasi pembelian produk menggunakan "
            "Algoritma Apriori sebagai dasar penyusunan paket menu (*bundling*), penataan menu, "
            "dan promosi silang."
        )
        team_df = pd.DataFrame(
            config.TEAM_MEMBERS, columns=["NIM", "Nama Mahasiswa", "Peran"]
        )
        st.dataframe(team_df, width="stretch", hide_index=True)

    st.subheader("II.2 Jenis Data")
    jenis_df = pd.DataFrame([
        ("Tanggal", "Temporal (Date)", "Tanggal terjadinya transaksi penjualan"),
        ("Hari", "Kategorikal (Nominal)", "Nama hari transaksi (Senin s.d. Minggu)"),
        ("Kode Nota", "Kategorikal (Identifier)", "Nomor identitas unik setiap nota pesanan"),
        ("35 Kolom Menu Produk", "Numerik Diskrit (Rasio) -> Biner Asimetris (0/1)",
         "Kuantitas porsi pada data mentah; ditransformasikan menjadi 1 (dibeli) dan 0 (tidak dibeli)"),
    ], columns=["Atribut", "Jenis Data", "Keterangan"])
    st.dataframe(jenis_df, width="stretch", hide_index=True)

    st.subheader("II.3 Statistik Deskriptif Data Mentah")
    st.dataframe(
        result["eda_stats"].style.format({
            "Rata-rata": "{:.2f}",
            "Median": "{:.2f}",
            "Modus": "{:.2f}",
            "Std. Deviasi": "{:.2f}",
            "Minimum": "{:.0f}",
            "Q1": "{:.2f}",
            "Q3": "{:.2f}",
            "Maksimum": "{:.0f}",
        }),
        width="stretch",
        hide_index=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        raw_top_chart = create_product_frequency_chart(
            prepared.binary_all,
            top_n=10,
            basis_label=f"{total_raw:,} seluruh nota",
        )
        if raw_top_chart is not None:
            st.plotly_chart(raw_top_chart, width="stretch")

    with col_right:
        dist_chart = create_items_distribution_chart(result["eda_distribution"])
        st.plotly_chart(dist_chart, width="stretch")

    day_chart = create_day_chart(result["eda_per_day"])
    if day_chart is not None:
        st.plotly_chart(day_chart, width="stretch")

    st.subheader("Tabel Frekuensi Seluruh Produk")
    st.dataframe(
        result["eda_products"].style.format({
            "Persentase Transaksi": "{:.2%}",
            "Rata-rata Kuantitas per Nota Pembeli": "{:.2f}",
        }),
        width="stretch",
        hide_index=True,
    )


# =========================================================
# MENU 3: PREPROCESS DATA (BAB III RTM)
# =========================================================

elif "2. Preprocess Data" in active_menu:
    st.header("Bab III — Pemeriksaan Kualitas Data & Preprocessing")

    st.subheader("Tahapan Preprocessing yang Dijalankan")
    st.dataframe(prepared.steps, width="stretch", hide_index=True)

    st.subheader("Pemeriksaan Kualitas Data & Tindakan Penanganan")
    st.dataframe(prepared.quality, width="stretch", hide_index=True)

    st.subheader("Deteksi Nota dengan Isi Identik pada Tanggal Sama")
    if prepared.suspects.empty:
        st.success("Tidak ditemukan nota dengan komposisi identik pada tanggal yang sama.")
    else:
        st.warning(
            f"Terdeteksi {len(prepared.suspects)} nota yang memiliki komposisi dan kuantitas porsi "
            f"identik pada tanggal yang sama (>= {config.SUSPECT_MIN_ITEMS} jenis produk). "
            "Aktifkan opsi di sidebar bila ingin menguji analisis tanpa nota berlebih tersebut."
        )
        st.dataframe(prepared.suspects, width="stretch", hide_index=True)

    st.subheader("Preview Data Biner Siap Mining")
    preview_mining = prepared.binary_valid.copy()
    preview_mining.insert(0, prepared.id_column, prepared.valid_ids)
    st.dataframe(preview_mining.head(20), width="stretch", hide_index=True)
    st.caption(
        f"Menampilkan 20 baris pertama dari {total_valid:,} transaksi siap mining "
        f"(setelah mengeluarkan {total_excluded:,} nota dengan < {minimum_items} jenis produk)."
    )


# =========================================================
# MENU 4: MODEL APRIORI - ITEMSET (BAB IV RTM)
# =========================================================

elif "3. Model Apriori (Itemset)" in active_menu:
    st.header("Bab IV — Pembentukan Candidate & Frequent Itemset")

    max_k = int(candidate_df["Ukuran Itemset"].max()) if not candidate_df.empty else 0
    if max_k > 0:
        size_cols = st.columns(max_k)
        for idx, k in enumerate(range(1, max_k + 1)):
            c_cnt = int((candidate_df["Ukuran Itemset"] == k).sum())
            f_cnt = int((frequent_df["Ukuran Itemset"] == k).sum()) if not frequent_df.empty else 0
            size_cols[idx].metric(f"Tahap k={k} (C{k} -> L{k})", f"{f_cnt} Frequent", f"dari {c_cnt} Kandidat")

    st.subheader("1. Candidate Itemset (Seluruh Tahap)")
    if candidate_df.empty:
        st.warning("Tidak ada kandidat itemset yang terbentuk.")
    else:
        cand_disp = candidate_df.copy()
        cand_disp["Support"] = cand_disp["Support"] * 100
        st.dataframe(
            cand_disp.style.format({"Support": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
        )

    st.subheader("2. Frequent Itemset (Memenuhi Minimum Support)")
    if frequent_df.empty:
        st.warning("Belum ada frequent itemset yang memenuhi Minimum Support.")
    else:
        freq_disp = frequent_df.copy()
        freq_disp["Support"] = freq_disp["Support"] * 100
        st.dataframe(
            freq_disp.style.format({"Support": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
        )


# =========================================================
# MENU 5: ASSOCIATION RULES & PERHITUNGAN (BAB IV RTM)
# =========================================================

elif "4. Association Rules & Hitungan" in active_menu:
    st.header("Bab IV — Pembentukan Association Rules & Detail Perhitungan")

    if rules_df.empty:
        st.info("Belum ada aturan asosiasi yang dapat dibentuk.")
    else:
        st.subheader(f"Aturan Asosiasi yang Lolos ({len(passed_df)} Aturan)")
        if passed_df.empty:
            st.info("Tidak ada aturan yang memenuhi Minimum Confidence dan Minimum Lift.")
        else:
            st.dataframe(_format_rules_for_display(passed_df), width="stretch", hide_index=True)

        st.subheader("Uraian Perhitungan Step-by-Step (Sesuai Rubrik RTM Poin 9)")
        rule_options = [
            f"[{i + 1}] {r['Produk X']} -> {r['Produk Y']} ({r['Status']})"
            for i, r in rules_df.iterrows()
        ]
        chosen_idx = st.selectbox(
            "Pilih aturan untuk melihat langkah perhitungan matematisnya:",
            options=list(range(len(rule_options))),
            format_func=lambda i: rule_options[i],
        )
        st.code(explain_calculation(rules_df.iloc[chosen_idx], total_valid), language="text")

        with st.expander(f"Lihat Aturan Tidak Lolos ({len(failed_df)} Aturan)"):
            if not failed_df.empty:
                st.dataframe(_format_rules_for_display(failed_df), width="stretch", hide_index=True)


# =========================================================
# MENU 6: EVALUASI & VISUALISASI MODEL (BAB V RTM)
# =========================================================

elif "5. Evaluasi & Visualisasi" in active_menu:
    st.header("Bab V — Evaluasi Kebenaran & Stabilitas Model")

    if holdout_summary:
        st.subheader("1. Pengujian Stabilitas Aturan (Validasi Hold-out Kronologis 70% : 30%)")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Transaksi Latih (70%)", f"{holdout_summary['Transaksi Latih']:,}")
        e2.metric("Transaksi Uji (30%)", f"{holdout_summary['Transaksi Uji']:,}")
        e3.metric("Aturan Lolos di Data Latih", f"{holdout_summary['Aturan Lolos (Latih)']:,}")
        e4.metric(
            "Aturan Tetap Stabil di Data Uji",
            f"{holdout_summary['Aturan Stabil (Uji)']:,} ({holdout_summary['Tingkat Stabilitas']:.1%})",
        )

        if not holdout_detail.empty:
            st.dataframe(
                holdout_detail.style.format({
                    "Confidence Latih": "{:.2%}",
                    "Lift Latih": "{:.2f}",
                    "Confidence Uji": "{:.2%}",
                    "Lift Uji": "{:.2f}",
                    "Selisih Confidence": "{:+.2%}",
                }),
                width="stretch",
                hide_index=True,
            )
            holdout_chart = create_holdout_chart(holdout_detail)
            if holdout_chart is not None:
                st.plotly_chart(holdout_chart, width="stretch")

    st.subheader("2. Visualisasi Itemset dan Kekuatan Aturan")
    c_vis1, c_vis2 = st.columns(2)
    with c_vis1:
        itemset_chart = create_itemset_chart(candidate_df, frequent_df)
        if itemset_chart is not None:
            st.plotly_chart(itemset_chart, width="stretch")
    with c_vis2:
        status_chart = create_rule_status_chart(rules_df)
        if status_chart is not None:
            st.plotly_chart(status_chart, width="stretch")

    valid_top_chart = create_product_frequency_chart(
        prepared.binary_valid,
        top_n=10,
        basis_label=f"{total_valid:,} transaksi dianalisis",
    )
    if valid_top_chart is not None:
        st.plotly_chart(valid_top_chart, width="stretch")

    conf_chart = create_confidence_chart(rules_df, top_n=12)
    if conf_chart is not None:
        st.plotly_chart(conf_chart, width="stretch")

    lift_chart = create_lift_chart(rules_df, top_n=12)
    if lift_chart is not None:
        st.plotly_chart(lift_chart, width="stretch")


# =========================================================
# MENU 7: PENERAPAN, INTERPRETASI & EKSPOR (BAB VI RTM)
# =========================================================

elif "6. Penerapan & Ekspor" in active_menu:
    st.header("Bab VI — Interpretasi Bisnis, Rekomendasi Paket, & Ekspor Hasil")

    st.subheader("1. Interpretasi Aturan yang Lolos")
    if interpretation_df.empty:
        st.info("Tidak ada aturan lolos untuk diinterpretasikan.")
    else:
        interp_disp = interpretation_df.copy()
        interp_disp["Conviction"] = interp_disp["Conviction"].map(
            lambda v: "∞" if isinstance(v, float) and math.isinf(v) else f"{v:.2f}"
        )
        st.dataframe(
            interp_disp.style.format({
                "Support": "{:.2%}",
                "Confidence": "{:.2%}",
                "Lift": "{:.2f}",
                "Leverage": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )

        promo_mask = ~interpretation_df["Consequent"].isin(config.COMPANION_ITEMS)
        promo_rules = interpretation_df[promo_mask]
        companion_rules = interpretation_df[~promo_mask]

        st.subheader("2. Rekomendasi Strategi untuk Mitra Warung Es Durian Nanda")
        st.markdown(
            f"- **Kandidat Paket Menu / Bundling Utama ({len(promo_rules)} aturan):** "
            "Pasangan makanan berat/camilan menuju **Es Durian** dan **Es Teler Durian** "
            "(seperti *Laksa Kuah*, *Kentang Goreng*, *Pisang Coklat Keju*, *Bakwan*, *Tekwan*, "
            "dan *Ayam Bakar+Nasi*) memiliki *Confidence* 50%–68,71% dan *Lift* > 1. "
            "Kombinasi ini layak dijadikan paket hemat makan + dessert durian atau rekomendasi kasir (*upselling*).\n"
            f"- **Pola Produk Pendamping ({len(companion_rules)} aturan menuju Air Putih/Es Kosong):** "
            "Walaupun memiliki *Lift* tertinggi (1,79–1,93), *Air Putih/Es Kosong* merupakan "
            "minuman pendamping makan nasi (*Ayam Goreng Kari+Nasi*, *Nasi Putih*, *Ayam Cabe Hijau+Nasi*), "
            "sehingga lebih tepat dimanfaatkan untuk kesiapan stok/pelayanan meja daripada dijadikan paket diskon utama."
        )

    st.markdown("---")
    st.subheader("3. Ringkasan Hasil & Unduh Laporan Lengkap")
    st.dataframe(summary_df, width="stretch", hide_index=True)

    excel_bytes = create_excel_export(to_sheets(result))

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "📥 Unduh Workbook Lengkap (.xlsx)",
            data=excel_bytes,
            file_name="Hasil_Analisis_Apriori_Lengkap.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "📥 Unduh Association Rules (.csv)",
            data=dataframe_to_csv(rules_df),
            file_name="Hasil_Association_Rules.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl3:
        st.download_button(
            "📥 Unduh Interpretasi Aturan (.csv)",
            data=dataframe_to_csv(interpretation_df),
            file_name="Interpretasi_Hasil_Apriori.csv",
            mime="text/csv",
            width="stretch",
        )
