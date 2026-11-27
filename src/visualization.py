
import pandas as pd
import plotly.express as px


# =========================================================
# 1. GRAFIK FREKUENSI PRODUK
# =========================================================

def create_product_frequency_chart(binary_data, top_n=10, basis_label=""):
    """
    Membuat grafik produk yang paling sering muncul dalam transaksi.

    basis_label menjelaskan data dasar (mis. "1.295 transaksi dianalisis")
    agar angka tidak tampak bertentangan dengan basis data lain.
    """

    if binary_data.empty:
        return None

    frequency = (
        binary_data.sum()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )

    frequency.columns = [
        "Nama Produk",
        "Frekuensi Transaksi"
    ]

    title = f"Top {top_n} Produk Berdasarkan Frekuensi Transaksi"
    if basis_label:
        title += f" ({basis_label})"

    fig = px.bar(
        frequency,
        x="Frekuensi Transaksi",
        y="Nama Produk",
        orientation="h",
        text="Frekuensi Transaksi",
        title=title
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        xaxis_title="Jumlah Transaksi",
        yaxis_title="Nama Produk",
        height=500
    )

    return fig


# =========================================================
# 2. RINGKASAN JUMLAH CANDIDATE DAN FREQUENT ITEMSET
# =========================================================

def create_itemset_summary(candidate_df, frequent_df):
    """
    Membuat ringkasan jumlah kandidat dan frequent itemset
    berdasarkan ukuran itemset.
    """

    if candidate_df.empty:
        return pd.DataFrame(
            columns=[
                "Tahap",
                "Ukuran Itemset",
                "Jumlah Kandidat",
                "Jumlah Frequent Itemset"
            ]
        )

    candidate_summary = (
        candidate_df.groupby("Ukuran Itemset")
        .size()
        .reset_index(name="Jumlah Kandidat")
    )

    if frequent_df.empty:
        frequent_summary = pd.DataFrame(
            columns=[
                "Ukuran Itemset",
                "Jumlah Frequent Itemset"
            ]
        )
    else:
        frequent_summary = (
            frequent_df.groupby("Ukuran Itemset")
            .size()
            .reset_index(
                name="Jumlah Frequent Itemset"
            )
        )

    summary = candidate_summary.merge(
        frequent_summary,
        on="Ukuran Itemset",
        how="left"
    )

    summary["Jumlah Frequent Itemset"] = (
        summary["Jumlah Frequent Itemset"]
        .fillna(0)
        .astype(int)
    )

    summary["Tahap"] = summary[
        "Ukuran Itemset"
    ].apply(lambda value: f"Itemset {value}")

    return summary[
        [
            "Tahap",
            "Ukuran Itemset",
            "Jumlah Kandidat",
            "Jumlah Frequent Itemset"
        ]
    ]


# =========================================================
# 3. GRAFIK PERKEMBANGAN ITEMSET
# =========================================================

def create_itemset_chart(candidate_df, frequent_df):
    """
    Membandingkan jumlah kandidat dan frequent itemset
    pada setiap tahap.
    """

    summary = create_itemset_summary(
        candidate_df,
        frequent_df
    )

    if summary.empty:
        return None

    chart_data = summary.melt(
        id_vars=["Tahap"],
        value_vars=[
            "Jumlah Kandidat",
            "Jumlah Frequent Itemset"
        ],
        var_name="Jenis Itemset",
        value_name="Jumlah"
    )

    fig = px.bar(
        chart_data,
        x="Tahap",
        y="Jumlah",
        color="Jenis Itemset",
        barmode="group",
        text="Jumlah",
        title="Perbandingan Candidate dan Frequent Itemset"
    )

    fig.update_layout(
        xaxis_title="Tahapan Algoritma Apriori",
        yaxis_title="Jumlah Itemset",
        legend_title="Kategori",
        height=450
    )

    return fig


# =========================================================
# 4. GRAFIK STATUS ASSOCIATION RULES
# =========================================================

def create_rule_status_chart(rules_df):
    """
    Membuat grafik perbandingan aturan asosiasi
    yang lolos dan tidak lolos.
    """

    if rules_df.empty:
        return None

    status_summary = (
        rules_df["Status"]
        .value_counts()
        .reindex(
            ["Lolos", "Tidak Lolos"],
            fill_value=0
        )
        .rename_axis("Status")
        .reset_index(name="Jumlah Aturan")
    )

    fig = px.bar(
        status_summary,
        x="Status",
        y="Jumlah Aturan",
        text="Jumlah Aturan",
        title="Perbandingan Aturan Asosiasi"
    )

    fig.update_layout(
        xaxis_title="Status Aturan",
        yaxis_title="Jumlah Aturan",
        height=400
    )

    return fig


# =========================================================
# 5. GRAFIK CONFIDENCE ATURAN YANG LOLOS
# =========================================================

def create_confidence_chart(rules_df, top_n=10):
    """
    Menampilkan aturan asosiasi yang lolos
    berdasarkan nilai Confidence tertinggi.
    """

    if rules_df.empty:
        return None

    passed_rules = rules_df[
        rules_df["Status"] == "Lolos"
    ].copy()

    if passed_rules.empty:
        return None

    passed_rules = passed_rules.sort_values(
        "Confidence",
        ascending=False
    ).head(top_n)

    passed_rules["Aturan"] = (
        passed_rules["Produk X"]
        + " → "
        + passed_rules["Produk Y"]
    )

    passed_rules["Confidence (%)"] = (
        passed_rules["Confidence"] * 100
    )

    fig = px.bar(
        passed_rules,
        x="Confidence (%)",
        y="Aturan",
        orientation="h",
        text="Confidence (%)",
        title=f"Top {top_n} Aturan Berdasarkan Confidence"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        xaxis_title="Confidence (%)",
        yaxis_title="Aturan Asosiasi",
        height=550
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    return fig


# =========================================================
# 6. GRAFIK LIFT ATURAN YANG LOLOS
# =========================================================

def create_lift_chart(rules_df, top_n=10):
    """
    Menampilkan aturan asosiasi yang lolos
    berdasarkan nilai Lift tertinggi.
    """

    if rules_df.empty:
        return None

    passed_rules = rules_df[
        rules_df["Status"] == "Lolos"
    ].copy()

    if passed_rules.empty:
        return None

    passed_rules = passed_rules.sort_values(
        "Lift",
        ascending=False
    ).head(top_n)

    passed_rules["Aturan"] = (
        passed_rules["Produk X"]
        + " → "
        + passed_rules["Produk Y"]
    )

    fig = px.bar(
        passed_rules,
        x="Lift",
        y="Aturan",
        orientation="h",
        text="Lift",
        title=f"Top {top_n} Aturan Berdasarkan Lift"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        xaxis_title="Nilai Lift",
        yaxis_title="Aturan Asosiasi",
        height=550
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    return fig


# =========================================================
# 7. GRAFIK EDA TAMBAHAN (BAB II) DAN EVALUASI (BAB V)
# =========================================================

def create_items_distribution_chart(distribution):
    """Distribusi jumlah jenis produk per nota (sumbu-X = jumlah jenis)."""

    fig = px.bar(
        distribution,
        x="Jumlah Jenis Produk",
        y="Jumlah Transaksi",
        text="Jumlah Transaksi",
        title="Distribusi Jumlah Jenis Produk per Nota",
    )
    fig.update_xaxes(type="category")
    return fig


def create_day_chart(per_day):
    """Jumlah nota per hari dalam seminggu."""

    if per_day is None:
        return None

    return px.bar(
        per_day,
        x="Hari",
        y="Jumlah Nota",
        text="Jumlah Nota",
        title="Jumlah Nota per Hari",
    )


def create_holdout_chart(detail):
    """Perbandingan confidence latih dan uji setiap aturan lolos."""

    if detail is None or detail.empty:
        return None

    frame = detail.copy()
    frame["Aturan"] = frame["Produk X"] + " -> " + frame["Produk Y"]

    long = frame.melt(
        id_vars=["Aturan"],
        value_vars=["Confidence Latih", "Confidence Uji"],
        var_name="Data",
        value_name="Confidence",
    )

    fig = px.bar(
        long,
        x="Confidence",
        y="Aturan",
        color="Data",
        barmode="group",
        orientation="h",
        title="Confidence Data Latih vs Data Uji",
    )
    fig.update_layout(height=max(450, 40 * len(frame)))
    fig.update_xaxes(tickformat=".0%")
    return fig


def create_daily_trend_chart(per_date):
    """Grafik tren jumlah transaksi nota harian untuk Dashboard."""

    if per_date is None or per_date.empty:
        return None

    fig = px.area(
        per_date,
        x="Tanggal",
        y="Jumlah Nota",
        markers=True,
        title="Tren Jumlah Transaksi Harian",
    )
    fig.update_layout(
        xaxis_title="Tanggal Transaksi",
        yaxis_title="Jumlah Nota",
        height=380,
    )
    return fig


def create_rules_scatter_chart(rules_df, min_confidence=0.50, min_lift=1.0):
    """Peta sebaran Support vs Confidence seluruh aturan asosiasi."""

    if rules_df is None or rules_df.empty:
        return None

    frame = rules_df.copy()
    frame["Aturan"] = frame["Produk X"] + " → " + frame["Produk Y"]
    frame["Support (%)"] = frame["Support"] * 100
    frame["Confidence (%)"] = frame["Confidence"] * 100

    fig = px.scatter(
        frame,
        x="Support (%)",
        y="Confidence (%)",
        size="Lift",
        color="Status",
        hover_name="Aturan",
        hover_data={
            "Frekuensi X dan Y": True,
            "Support (%)": ":.2f",
            "Confidence (%)": ":.2f",
            "Lift": ":.2f",
        },
        color_discrete_map={"Lolos": "#16a34a", "Tidak Lolos": "#94a3b8"},
        title="Peta Sebaran Aturan Asosiasi (Support vs Confidence)",
    )
    fig.add_hline(
        y=min_confidence * 100,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Min. Confidence ({min_confidence:.0%})",
    )
    fig.update_layout(
        xaxis_title="Support (%)",
        yaxis_title="Confidence (%)",
        height=420,
    )
    return fig

