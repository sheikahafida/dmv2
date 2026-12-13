import json
import os
import html

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import confusion_matrix

# Import class transformer sebelum membaca artefak joblib
from utils.preprocessing import ImputasiBMI
from utils.styles import WARNA, apply_styles, kpi_card
from utils.illustrations import icon_svg, hero_banner
from utils.charts import (
    class_distribution_figure,
    metric_heatmap,
    confusion_matrix_figure,
)


st.set_page_config(
    page_title="StrokeLens | Research Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_styles()

FOLDER_ARTEFAK = "artifacts"
FILE_WAJIB = [
    "model_pipeline.joblib",
    "metrics_cv.csv",
    "metrics_test.csv",
    "confusion_matrices.csv",
    "threshold_data.csv",
    "feature_importance.csv",
    "logistic_coefficients.csv",
    "eda_data.csv",
    "data_quality.json",
    "metadata.json",
]


def periksa_artefak():
    file_hilang = [
        nama for nama in FILE_WAJIB
        if not os.path.exists(os.path.join(FOLDER_ARTEFAK, nama))
    ]

    if file_hilang:
        st.error("Artefak penelitian belum lengkap.")
        st.write("Jalankan seluruh notebook sampai cell **Export artefak untuk dashboard StrokeLens**.")
        st.write("File yang belum tersedia:")
        for nama in file_hilang:
            st.write(f"- `{FOLDER_ARTEFAK}/{nama}`")
        st.stop()


@st.cache_data
def baca_csv(nama_file, index_col=None):
    return pd.read_csv(os.path.join(FOLDER_ARTEFAK, nama_file), index_col=index_col)


@st.cache_data
def baca_json(nama_file):
    with open(os.path.join(FOLDER_ARTEFAK, nama_file), encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def baca_model():
    return joblib.load(os.path.join(FOLDER_ARTEFAK, "model_pipeline.joblib"))


def format_angka(nilai, desimal=0):
    if pd.isna(nilai):
        return "-"
    if desimal == 0:
        return f"{nilai:,.0f}".replace(",", ".")
    return f"{nilai:,.{desimal}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tampilkan_hero(judul, deskripsi, tags):
    st.markdown(
        hero_banner(judul, deskripsi, tags),
        unsafe_allow_html=True,
    )


def hitung_metrik(y_asli, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_asli, y_pred, labels=[0, 1]).ravel()

    recall = tp / (tp + fn) if (tp + fn) else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Recall": recall,
        "Precision": precision,
        "Specificity": specificity,
    }


def buat_kelompok_usia(data):
    batas_usia = [0, 2, 5, 12, 18, 30, 45, 60, float("inf")]
    label_usia = [
        "0 - <2", "2 - <5", "5 - <12", "12 - <18",
        "18 - <30", "30 - <45", "45 - <60", "60+"
    ]

    return pd.cut(
        data,
        bins=batas_usia,
        labels=label_usia,
        right=False,
        include_lowest=True,
    )


def tampilkan_kartu_metrik(label, nilai, format_nilai=".3f"):
    if pd.isna(nilai):
        teks = "-"
    elif format_nilai == "integer":
        teks = format_angka(nilai)
    else:
        teks = f"{nilai:.3f}"

    st.metric(label, teks)


periksa_artefak()

data = baca_csv("eda_data.csv")
metrics_cv = baca_csv("metrics_cv.csv")
metrics_test = baca_csv("metrics_test.csv")
confusion = baca_csv("confusion_matrices.csv")
threshold_data = baca_csv("threshold_data.csv")
importance = baca_csv("feature_importance.csv", index_col=0)
odds = baca_csv("logistic_coefficients.csv", index_col=0)
data_quality = baca_json("data_quality.json")
metadata = baca_json("metadata.json")
model_bundle = baca_model()

model_terbaik = metadata["model_terbaik"]
strategi_terbaik = metadata["strategi_imbalance"]
threshold_terbaik = float(metadata["threshold"])
fitur = metadata["nama_prediktor"]

halaman = [
    "Overview",
    "Data Explorer",
    "Model Performance",
    "Feature Insights",
    "Patient Simulator",
]

with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.4rem 0 1rem 0;">
            <div style="font-size:1.45rem;font-weight:800;color:#FFFFFF;">◈ StrokeLens</div>
            <div style="font-size:0.68rem;letter-spacing:.12em;color:#DDF2EF;font-weight:700;">
                RESEARCH DASHBOARD
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**NAVIGATION**")
    ikon_halaman = {
        "Overview": "▦",
        "Data Explorer": "◫",
        "Model Performance": "▥",
        "Feature Insights": "✦",
        "Patient Simulator": "◎",
    }
    halaman_aktif = st.radio(
        "Pilih halaman",
        halaman,
        format_func=lambda x: f"{ikon_halaman[x]}   {x}",
        label_visibility="collapsed",
        key="page_nav",
    )
    st.markdown("---")
    st.markdown("**GLOBAL CONTROLS**")
    st.caption("Reset hanya menghapus filter eksplorasi, bukan mengubah hasil eksperimen.")
    if st.button("↺  Reset Filter", use_container_width=True):
        for key in list(st.session_state.keys()):
            if key.startswith("explorer_"):
                del st.session_state[key]
        st.rerun()
    st.markdown("---")
    st.caption("Data Mining & Visualization")
    st.caption("Stroke status classification • 0 / 1")


# ============================================================
# 01. OVERVIEW
# ============================================================

if halaman_aktif == "Overview":
    tampilkan_hero(
        "Stroke analytics overview",
        "Ringkasan dataset, distribusi kelas, kualitas data, dan konteks evaluasi klasifikasi stroke.",
        [
            f"{len(data):,} observasi".replace(",", "."),
            f"{len(fitur)} prediktor",
            "Binary classification",
        ],
    )

    jumlah_stroke = int((data["stroke"] == 1).sum())
    jumlah_non_stroke = int((data["stroke"] == 0).sum())
    total_data = len(data)
    persentase_stroke = jumlah_stroke / total_data * 100 if total_data else 0
    rasio_imbalance = jumlah_non_stroke / jumlah_stroke if jumlah_stroke else np.nan

    st.markdown("### Dataset at a glance")
    baris_1 = st.columns(2)
    with baris_1[0]:
        kpi_card(
            "Total Observations",
            format_angka(total_data),
            "Seluruh observasi pada data EDA",
            icon_svg("users"),
            "#EAF5F3",
        )
    with baris_1[1]:
        kpi_card(
            "Stroke Cases (1)",
            format_angka(jumlah_stroke),
            f"{persentase_stroke:.2f}% dari seluruh observasi",
            icon_svg("heart", "#B69C00"),
            "#FFF9D9",
        )

    baris_2 = st.columns(2)
    with baris_2[0]:
        kpi_card(
            "Non-Stroke Cases (0)",
            format_angka(jumlah_non_stroke),
            f"{100-persentase_stroke:.2f}% dari seluruh observasi",
            icon_svg("activity"),
            "#EAF5F3",
        )
    with baris_2[1]:
        kpi_card(
            "Predictors",
            format_angka(len(fitur)),
            "Identifier tidak digunakan sebagai prediktor",
            icon_svg("layers", "#8DC26F"),
            "#F0F7E9",
        )

    st.markdown("")
    kolom_kiri, kolom_kanan = st.columns([1.15, 0.85], gap="large")

    with kolom_kiri:
        with st.container(border=True):
            st.markdown("**Class distribution**")
            fig = class_distribution_figure(jumlah_stroke, jumlah_non_stroke)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                f"Rasio non-stroke terhadap stroke: {rasio_imbalance:.1f}:1. "
                "Kelas stroke merupakan kelas minoritas."
            )

    with kolom_kanan:
        with st.container(border=True):
            st.markdown("**Key observations**")
            st.markdown(
                f"""
                <div class="sl-insight">
                    <b>Strong class imbalance</b><br>
                    Kelas stroke mencakup {persentase_stroke:.2f}% observasi. Accuracy saja
                    tidak cukup untuk menggambarkan kemampuan deteksi kelas minoritas.
                </div>
                <div class="sl-insight">
                    <b>Evaluation priority</b><br>
                    Recall, PR-AUC, dan MCC perlu dibaca bersama untuk melihat kemampuan
                    mendeteksi stroke dan keseimbangan prediksi kedua kelas.
                </div>
                <div class="sl-insight">
                    <b>Model interpretation</b><br>
                    Feature importance menjelaskan kontribusi prediktif dalam model,
                    bukan hubungan sebab-akibat.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Data quality & preprocessing")
    quality = data_quality
    missing_awal = quality.get("missing_sebelum_imputasi", {})
    missing_bmi = int(missing_awal.get("bmi", 0))
    missing_train = quality.get("missing_training_setelah_imputasi_eda", {})
    missing_test = quality.get("missing_testing_setelah_imputasi_eda", {})

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Rows before cleaning", format_angka(quality["jumlah_data_awal"]))
    q2.metric("Rows after cleaning", format_angka(quality["jumlah_data_setelah_cleaning"]))
    q3.metric("Duplicate rows", format_angka(quality["jumlah_baris_duplikat"]))
    q4.metric("Missing BMI (raw)", format_angka(missing_bmi))

    st.markdown(
        f"""
        <div class="sl-panel">
            <div class="sl-panel-title">Preprocessing summary</div>
            <div class="sl-muted">
                Missing BMI pada salinan training setelah imputasi: <b>{sum(missing_train.values())}</b> |
                Missing BMI pada salinan testing setelah imputasi: <b>{sum(missing_test.values())}</b> |
                Baris yang dihapus saat cleaning: <b>{quality["jumlah_baris_dihapus"]}</b>.
            </div>
            <div class="sl-warning" style="margin-top:.7rem;">
                Imputasi BMI untuk pemodelan dilakukan di dalam pipeline. Median gender dan kelompok usia
                dipelajari ulang dari training fold pada setiap proses cross-validation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 02. DATA EXPLORER
# ============================================================

elif halaman_aktif == "Data Explorer":
    tampilkan_hero(
        "Explore patient characteristics",
        "Telusuri distribusi jumlah kasus dan prevalensi stroke berdasarkan karakteristik demografis, kesehatan, dan sosial.",
        ["Interactive EDA", "Count vs prevalence", "Subgroup comparison"],
    )

    st.markdown("### Interactive filters")
    f1, f2, f3, f4, f5 = st.columns(5)

    data_filter = data.copy()
    data_filter["_age_group"] = buat_kelompok_usia(data_filter["age"]).astype(str)

    with f1:
        pilihan_usia = st.selectbox(
            "Age group",
            ["Semua"] + sorted(data_filter["_age_group"].dropna().unique().tolist()),
            key="explorer_age",
        )
    with f2:
        opsi_gender = sorted(data_filter["gender"].dropna().astype(str).unique().tolist())
        pilihan_gender = st.selectbox("Gender", ["Semua"] + opsi_gender, key="explorer_gender")
    with f3:
        pilihan_hipertensi = st.selectbox(
            "Hypertension",
            ["Semua", 0, 1],
            format_func=lambda x: "Semua" if x == "Semua" else ("Yes (1)" if x == 1 else "No (0)"),
            key="explorer_hypertension",
        )
    with f4:
        pilihan_jantung = st.selectbox(
            "Heart disease",
            ["Semua", 0, 1],
            format_func=lambda x: "Semua" if x == "Semua" else ("Yes (1)" if x == 1 else "No (0)"),
            key="explorer_heart",
        )
    with f5:
        opsi_merokok = sorted(data_filter["smoking_status"].dropna().astype(str).unique().tolist())
        pilihan_merokok = st.selectbox(
            "Smoking status",
            ["Semua"] + opsi_merokok,
            key="explorer_smoking",
        )

    if pilihan_usia != "Semua":
        data_filter = data_filter[data_filter["_age_group"] == pilihan_usia]
    if pilihan_gender != "Semua":
        data_filter = data_filter[data_filter["gender"].astype(str) == pilihan_gender]
    if pilihan_hipertensi != "Semua":
        data_filter = data_filter[data_filter["hypertension"] == pilihan_hipertensi]
    if pilihan_jantung != "Semua":
        data_filter = data_filter[data_filter["heart_disease"] == pilihan_jantung]
    if pilihan_merokok != "Semua":
        data_filter = data_filter[data_filter["smoking_status"].astype(str) == pilihan_merokok]

    st.markdown("---")
    pilih_kolom, pilih_metrik = st.columns([1, 1])
    with pilih_kolom:
        fitur_pilihan = st.selectbox(
            "Feature selector",
            fitur,
            index=fitur.index("age") if "age" in fitur else 0,
        )
    with pilih_metrik:
        metrik_pilihan = st.radio(
            "Metric",
            ["Stroke Count", "Stroke Prevalence (%)"],
            horizontal=True,
        )

    plot_data = data_filter.copy()
    if fitur_pilihan in ["age"]:
        plot_data["_kategori"] = buat_kelompok_usia(plot_data[fitur_pilihan]).astype(str)
    elif fitur_pilihan in ["avg_glucose_level", "bmi"]:
        nilai_valid = plot_data[fitur_pilihan].dropna()
        if len(nilai_valid) and nilai_valid.nunique() > 1:
            plot_data["_kategori"] = pd.qcut(
                plot_data[fitur_pilihan],
                q=min(6, nilai_valid.nunique()),
                duplicates="drop",
            ).astype(str)
        else:
            plot_data["_kategori"] = plot_data[fitur_pilihan].astype(str)
    else:
        plot_data["_kategori"] = plot_data[fitur_pilihan].fillna("Missing").astype(str)

    plot_data["_kategori"] = plot_data["_kategori"].replace("nan", "Missing")
    ringkasan = (
        plot_data.groupby("_kategori", dropna=False)
        .agg(
            total_pasien=("stroke", "size"),
            jumlah_stroke=("stroke", "sum"),
        )
        .reset_index()
    )
    ringkasan["prevalensi"] = (
        ringkasan["jumlah_stroke"] / ringkasan["total_pasien"] * 100
    )
    ringkasan["label"] = ringkasan.apply(
        lambda x: f'{x["_kategori"]} (n={int(x["total_pasien"]):,})',
        axis=1,
    )

    kiri, kanan = st.columns([1.5, 0.75], gap="large")
    with kiri:
        with st.container(border=True):
            if metrik_pilihan == "Stroke Count":
                nilai_y = "jumlah_stroke"
                judul_grafik = f"Jumlah kasus stroke berdasarkan {fitur_pilihan}"
                label_y = "Jumlah kasus stroke"
                warna = WARNA["yellow"]
                teks = ringkasan["jumlah_stroke"].map(lambda x: format_angka(x))
            else:
                nilai_y = "prevalensi"
                judul_grafik = f"Prevalensi stroke berdasarkan {fitur_pilihan}"
                label_y = "Stroke prevalence (%)"
                warna = WARNA["yellow"]
                teks = ringkasan["prevalensi"].map(lambda x: f"{x:.1f}%")

            fig = px.bar(
                ringkasan,
                x="label",
                y=nilai_y,
                text=teks,
                hover_data={
                    "total_pasien": True,
                    "jumlah_stroke": True,
                    "prevalensi": ":.2f",
                    "label": False,
                },
                color_discrete_sequence=[warna],
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(
                title=judul_grafik,
                xaxis_title=fitur_pilihan,
                yaxis_title=label_y,
                height=420,
                margin=dict(l=10, r=10, t=55, b=80),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=WARNA["ink"]),
            )
            fig.update_xaxes(tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Denominator (n) menunjukkan jumlah seluruh pasien pada kategori tersebut. "
                "Count menunjukkan volume kasus, sedangkan prevalence menormalkan jumlah kasus "
                "terhadap ukuran kelompok."
            )

    with kanan:
        with st.container(border=True):
            st.markdown("**Key observations**")
            st.metric("Observations after filters", format_angka(len(data_filter)))
            st.metric("Stroke cases after filters", format_angka(int(data_filter["stroke"].sum())))

            if len(ringkasan):
                tertinggi = ringkasan.sort_values("prevalensi", ascending=False).iloc[0]
                st.markdown(
                    f"""
                    <div class="sl-insight">
                        <b>Prevalensi tertinggi pada kategori</b><br>
                        {html.escape(str(tertinggi["_kategori"]))}: {tertinggi["prevalensi"]:.2f}%
                        dari {int(tertinggi["total_pasien"]):,} pasien.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if tertinggi["total_pasien"] < 10:
                    st.warning("Ukuran kelompok sangat kecil; interpretasikan prevalensi dengan hati-hati.")

            st.markdown(
                """
                <div class="sl-warning">
                    Eksplorasi ini menggambarkan pola distribusi dan prevalensi dalam dataset.
                    Hasilnya tidak membuktikan hubungan sebab-akibat dan bukan estimasi risiko klinis.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Summary table")
    tabel_tampil = ringkasan.rename(
        columns={
            "_kategori": "Kategori",
            "total_pasien": "Total pasien (n)",
            "jumlah_stroke": "Stroke count",
            "prevalensi": "Stroke prevalence (%)",
        }
    )
    st.dataframe(
        tabel_tampil[["Kategori", "Total pasien (n)", "Stroke count", "Stroke prevalence (%)"]]
        .style.format({"Stroke prevalence (%)": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# 03. MODEL PERFORMANCE
# ============================================================

elif halaman_aktif == "Model Performance":
    tampilkan_hero(
        "Model performance comparison",
        "Bandingkan hasil lima classifier dan strategi penanganan class imbalance menggunakan metrik yang relevan untuk kelas stroke.",
        [
            f'{metadata["jumlah_model"]} classifiers',
            f'{metadata["jumlah_kombinasi_cv"]} CV combinations',
            f"Selected: {model_terbaik}",
        ],
    )

    nama_metrik = {
        "Recall": "recall",
        "PR-AUC": "pr_auc",
        "MCC": "mcc",
        "F1-Score": "f1",
        "ROC-AUC": "roc_auc",
        "Precision": "precision",
        "Specificity": "specificity",
        "Accuracy": "accuracy",
    }

    col_metrik, col_model = st.columns([1, 1])
    with col_metrik:
        metrik_heatmap = st.selectbox("Pilih metrik heatmap", list(nama_metrik.keys()), index=0)
    with col_model:
        model_pilihan = st.selectbox(
            "Pilih classifier",
            metrics_test["Model"].tolist(),
            index=metrics_test["Model"].tolist().index(model_terbaik)
            if model_terbaik in metrics_test["Model"].tolist() else 0,
        )

    fig_heatmap, tabel_heatmap = metric_heatmap(
        metrics_cv,
        nama_metrik[metrik_heatmap],
        metrik_heatmap,
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)
    st.caption(
        "Heatmap menggunakan rata-rata cross-validation pada training set. "
        "Sel kosong menunjukkan kombinasi yang memang tidak dijalankan di notebook."
    )

    hasil_model = metrics_test[metrics_test["Model"] == model_pilihan].iloc[0]
    st.markdown("### Selected model evaluation")
    st.markdown(
        f"""
        <div class="sl-insight">
            <b>{model_pilihan}</b> menggunakan strategi <b>{hasil_model["Metode Resampling"]}</b>
            dengan threshold hasil tuning sebesar <b>{hasil_model["Threshold"]:.4f}</b>.
            Nilai berikut merupakan evaluasi pada data testing.
        </div>
        """,
        unsafe_allow_html=True,
    )

    daftar_score = [
        ("Recall", "Recall"),
        ("PR-AUC", "PR-AUC"),
        ("MCC", "MCC"),
        ("F1-score", "F1"),
        ("Precision", "Precision"),
        ("Specificity", "Specificity"),
        ("ROC-AUC", "ROC-AUC"),
        ("Accuracy", "Accuracy"),
    ]
    for awal in range(0, len(daftar_score), 4):
        kolom_score = st.columns(4)
        for kol, (label, nama_kolom) in zip(kolom_score, daftar_score[awal:awal+4]):
            with kol:
                tampilkan_kartu_metrik(label, float(hasil_model[nama_kolom]))

    kiri, kanan = st.columns([1, 1], gap="large")
    with kiri:
        with st.container(border=True):
            st.markdown("**Confusion matrix — testing set**")
            cm = confusion[confusion["Model"] == model_pilihan].iloc[0]
            fig_cm = confusion_matrix_figure(
                int(cm["TN"]), int(cm["FP"]), int(cm["FN"]), int(cm["TP"])
            )
            st.plotly_chart(fig_cm, use_container_width=True)

    with kanan:
        with st.container(border=True):
            st.markdown("**Threshold simulator**")
            kolom_score_model = model_pilihan
            if kolom_score_model in threshold_data.columns:
                threshold_default = float(hasil_model["Threshold"])
                threshold_simulasi = st.slider(
                    "Decision threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=min(max(threshold_default, 0.0), 1.0),
                    step=0.01,
                    key=f"threshold_{model_pilihan}",
                )
                y_asli = threshold_data["stroke"].astype(int)
                y_score = threshold_data[kolom_score_model].astype(float)
                y_pred = (y_score >= threshold_simulasi).astype(int)
                metrik_simulasi = hitung_metrik(y_asli, y_pred)

                s1, s2 = st.columns(2)
                s1.metric("Recall", f'{metrik_simulasi["Recall"]:.3f}')
                s2.metric("Precision", f'{metrik_simulasi["Precision"]:.3f}')
                s3, s4 = st.columns(2)
                s3.metric("False Positive", format_angka(metrik_simulasi["FP"]))
                s4.metric("False Negative", format_angka(metrik_simulasi["FN"]))
                st.caption(
                    "Simulasi dihitung dari probabilitas pada testing set. "
                    "Mengubah threshold di sini tidak mengubah model tersimpan."
                )
            else:
                st.info("Probabilitas testing untuk model ini belum tersedia.")

    st.markdown("### Reading the trade-off")
    st.markdown(
        """
        <div class="sl-warning">
            Accuracy tidak boleh menjadi satu-satunya dasar pemilihan model karena kelas non-stroke
            mendominasi dataset. Recall membantu melihat jumlah kasus stroke yang terdeteksi,
            PR-AUC merangkum trade-off precision–recall pada kelas positif, sedangkan MCC
            mempertimbangkan seluruh komponen confusion matrix.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Lihat tabel seluruh hasil testing"):
        st.dataframe(metrics_test, use_container_width=True, hide_index=True)


# ============================================================
# 04. FEATURE INSIGHTS
# ============================================================

elif halaman_aktif == "Feature Insights":
    tampilkan_hero(
        "Understand model predictions",
        "Pelajari kontribusi prediktif variabel pada model terpilih dan arah koefisien Logistic Regression.",
        ["Permutation importance", "Logistic coefficients", "Model interpretation"],
    )

    st.markdown("### Global feature importance")
    with st.container(border=True):
        importance_tampil = importance.copy()
        importance_tampil.index.name = "Feature"
        importance_tampil = importance_tampil.reset_index()
        importance_tampil = importance_tampil.sort_values("importance", ascending=True)

        fig_importance = px.bar(
            importance_tampil,
            x="importance",
            y="Feature",
            orientation="h",
            error_x="std" if "std" in importance_tampil.columns else None,
            color="importance",
            color_continuous_scale=["#A5DBD2", "#57909A"],
            labels={"importance": "Permutation importance", "Feature": "Predictor"},
        )
        fig_importance.add_vline(x=0, line_dash="dash", line_color="#6B7C7E")
        fig_importance.update_layout(
            height=470,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
            font=dict(color=WARNA["ink"]),
        )
        st.plotly_chart(fig_importance, use_container_width=True)
        st.caption(
            "Permutation importance dihitung pada testing set menggunakan average precision. "
            "Nilai negatif berarti pengacakan fitur tidak menurunkan skor pada evaluasi tersebut."
        )

    kiri, kanan = st.columns([1.1, 0.9], gap="large")
    with kiri:
        with st.container(border=True):
            st.markdown("**Logistic Regression coefficients**")
            odds_tampil = odds.copy()
            odds_tampil.index.name = "Encoded feature"
            odds_tampil = odds_tampil.reset_index()
            if "koefisien" in odds_tampil.columns:
                odds_tampil["abs_koefisien"] = odds_tampil["koefisien"].abs()
                odds_tampil = odds_tampil.sort_values("abs_koefisien", ascending=False)
            st.dataframe(
                odds_tampil.drop(columns=["abs_koefisien"], errors="ignore"),
                use_container_width=True,
                hide_index=True,
            )

    with kanan:
        with st.container(border=True):
            st.markdown("**Key interpretation**")
            if len(importance_tampil):
                teratas = importance_tampil.sort_values("importance", ascending=False).head(3)
                for _, baris in teratas.iterrows():
                    st.markdown(
                        f"""
                        <div class="sl-insight">
                            <b>{html.escape(str(baris["Feature"]))}</b><br>
                            Permutation importance: {baris["importance"]:.4f}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.markdown(
                """
                <div class="sl-warning">
                    Predictive contribution ≠ causal effect. Feature importance menunjukkan
                    kontribusi terhadap performa model pada data evaluasi, bukan bukti bahwa
                    suatu variabel menyebabkan stroke.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Local explanation")
    if os.path.exists(os.path.join(FOLDER_ARTEFAK, "shap_local.csv")):
        shap_data = baca_csv("shap_local.csv")
        st.dataframe(shap_data, use_container_width=True, hide_index=True)
    else:
        st.info(
            "SHAP belum dihitung pada notebook yang menjadi sumber hasil penelitian. "
            "Karena itu, dashboard tidak menampilkan waterfall atau kontribusi lokal yang belum tersedia."
        )

    if os.path.exists(os.path.join(FOLDER_ARTEFAK, "feature_selection_comparison.csv")):
        st.markdown("### Feature selection comparison")
        perbandingan_fitur = baca_csv("feature_selection_comparison.csv")
        st.dataframe(perbandingan_fitur, use_container_width=True, hide_index=True)


# ============================================================
# 05. PATIENT SIMULATOR
# ============================================================

elif halaman_aktif == "Patient Simulator":
    tampilkan_hero(
        "Patient classification simulator",
        "Masukkan karakteristik pasien untuk melihat kelas yang diprediksi oleh model penelitian. Fitur ini hanya untuk demonstrasi edukasi.",
        [
            f"Model: {model_terbaik}",
            f"Strategy: {strategi_terbaik}",
            "Class 0 / Class 1",
        ],
    )

    st.markdown("### Patient profile input")
    st.caption("Rentang numerik mengikuti rentang observasi dataset, bukan batas klinis.")

    kategori = {
        kolom: sorted(data[kolom].dropna().astype(str).unique().tolist())
        for kolom in [
            "gender", "ever_married", "Residence_type", "work_type", "smoking_status"
        ]
    }

    umur_min = float(data["age"].min())
    umur_max = float(data["age"].max())
    bmi_min = float(data["bmi"].min())
    bmi_max = float(data["bmi"].max())
    glukosa_min = float(data["avg_glucose_level"].min())
    glukosa_max = float(data["avg_glucose_level"].max())

    with st.form("patient_input"):
        kolom_demografi, kolom_kesehatan, kolom_sosial = st.columns(3, gap="large")

        with kolom_demografi:
            st.markdown("**Demographics**")
            age = st.number_input(
                "Age",
                min_value=umur_min,
                max_value=umur_max,
                value=float(data["age"].median()),
                step=1.0,
            )
            gender = st.selectbox("Gender", kategori["gender"])
            residence = st.selectbox("Residence type", kategori["Residence_type"])
            married = st.selectbox("Ever married", kategori["ever_married"])

        with kolom_kesehatan:
            st.markdown("**Health conditions**")
            hypertension = st.selectbox(
                "Hypertension",
                [0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
            )
            heart_disease = st.selectbox(
                "Heart disease",
                [0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
            )
            bmi = st.number_input(
                "BMI",
                min_value=bmi_min,
                max_value=bmi_max,
                value=float(data["bmi"].median()),
                step=0.1,
            )
            avg_glucose = st.number_input(
                "Average glucose level",
                min_value=glukosa_min,
                max_value=glukosa_max,
                value=float(data["avg_glucose_level"].median()),
                step=0.1,
            )

        with kolom_sosial:
            st.markdown("**Lifestyle & social**")
            work_type = st.selectbox("Work type", kategori["work_type"])
            smoking_status = st.selectbox("Smoking status", kategori["smoking_status"])
            st.markdown("")
            st.markdown(
                """
                <div class="sl-insight">
                    Input akan diproses menggunakan preprocessing dan model yang sama
                    dengan artefak training.
                </div>
                """,
                unsafe_allow_html=True,
            )

        jalankan_prediksi = st.form_submit_button(
            "Run classification",
            type="primary",
            use_container_width=True,
        )

    if jalankan_prediksi:
        input_pasien = pd.DataFrame(
            [{
                "gender": gender,
                "age": age,
                "hypertension": hypertension,
                "heart_disease": heart_disease,
                "ever_married": married,
                "work_type": work_type,
                "Residence_type": residence,
                "avg_glucose_level": avg_glucose,
                "bmi": bmi,
                "smoking_status": smoking_status,
            }],
            columns=fitur,
        )

        model = model_bundle["model"]
        prediksi = int(model.predict(input_pasien)[0])
        skor_model = float(model.predict_proba(input_pasien)[0, 1])

        if prediksi == 1:
            warna_hasil = "#FFF5C2"
            label_hasil = "Class 1 — Stroke"
            warna_teks = "#665600"
        else:
            warna_hasil = "#E7F4F1"
            label_hasil = "Class 0 — Non-Stroke"
            warna_teks = "#326F78"

        st.markdown("### Classification result")
        st.markdown(
            f"""
            <div class="sl-result" style="background:{warna_hasil};">
                <div>
                    <div class="sl-small-label">Predicted class</div>
                    <h2 style="color:{warna_teks};">{label_hasil}</h2>
                    <div style="color:{warna_teks};font-size:.82rem;">
                        Model: {html.escape(str(model_terbaik))} |
                        Strategy: {html.escape(str(strategi_terbaik))}
                    </div>
                </div>
                <div style="text-align:right;">
                    <div class="sl-small-label">Model score</div>
                    <div style="font-size:1.8rem;font-weight:800;color:{warna_teks};">
                        {skor_model:.3f}
                    </div>
                    <div style="font-size:.72rem;color:{warna_teks};">
                        Threshold: {threshold_terbaik:.4f}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        kiri, kanan = st.columns([1, 1], gap="large")
        with kiri:
            with st.container(border=True):
                st.markdown("**Global contributing features**")
                top_fitur = importance.sort_values("importance", ascending=False).head(5)
                for nama_fitur, baris in top_fitur.iterrows():
                    st.write(f"**{nama_fitur}** — {baris['importance']:.4f}")
                st.caption(
                    "Daftar ini merupakan kontribusi global model, bukan penjelasan lokal "
                    "tentang alasan spesifik prediksi pasien yang dimasukkan."
                )

        with kanan:
            with st.container(border=True):
                st.markdown("**Population context**")
                kelompok_umur = buat_kelompok_usia(pd.Series([age])).iloc[0]
                data_konteks = data.copy()
                data_konteks["_age_group"] = buat_kelompok_usia(data_konteks["age"])
                cohort = data_konteks[
                    (data_konteks["gender"].astype(str) == str(gender))
                    & (data_konteks["_age_group"] == kelompok_umur)
                ]

                if len(cohort):
                    prevalensi_kohort = cohort["stroke"].mean() * 100
                    st.metric("Similar group size", format_angka(len(cohort)))
                    st.metric("Observed stroke prevalence", f"{prevalensi_kohort:.2f}%")
                    st.caption(
                        f"Kelompok pembanding: gender {gender}, usia {kelompok_umur}. "
                        "Ini adalah ringkasan kelompok dalam dataset, bukan risiko individu."
                    )
                    if len(cohort) < 10:
                        st.warning("Jumlah observasi kelompok pembanding kecil.")
                else:
                    st.info("Tidak ada kelompok pembanding yang sesuai pada dataset.")

        st.markdown(
            """
            <div class="sl-warning">
                <b>Medical disclaimer.</b> StrokeLens merupakan alat demonstrasi penelitian dan edukasi,
                bukan alat diagnosis atau pengganti konsultasi tenaga kesehatan. Dataset hanya memiliki
                label biner 0/1 dan tidak memuat tingkat keparahan stroke. Model score bukan persentase
                risiko klinis yang tervalidasi. Jangan menggunakan hasil simulasi untuk mengambil
                keputusan medis.
            </div>
            """,
            unsafe_allow_html=True,
        )

else:
    st.info("Pilih halaman dari navigasi di sidebar.")
