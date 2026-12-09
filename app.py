# -*- coding: utf-8 -*-
import pandas as pd
import streamlit as st

# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="Pemantauan Kualitas Udara",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================
# 2. DESAIN DASHBOARD
# =====================================================

st.markdown(
    """
<style>
.stApp {
    background: #F4F7FB;
    animation: pageFadeIn 0.7s ease-out both;
}

@keyframes pageFadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes softRise {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes gentlePulse {
    0%, 100% { box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04); }
    50% { box-shadow: 0 8px 20px rgba(37, 99, 235, 0.10); }
}

.block-container {
    max-width: 1480px;
    padding-top: 1.6rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #0F172A;
    font-weight: 700;
}

p, label {
    color: #475569;
}

[data-testid="stSidebar"] {
    background: #0F172A;
}

[data-testid="stSidebar"] * {
    color: #F8FAFC;
}

[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #0F172A;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 16px 18px;
    border-radius: 14px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    animation: softRise 0.65s ease both;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    animation: gentlePulse 2s ease-in-out infinite;
}

[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 600;
    font-size: 0.9rem;
}

[data-testid="stMetricValue"] {
    color: #0F172A;
    font-weight: 700;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    margin-bottom: 8px;
}

.stTabs [data-baseweb="tab-panel"] {
    animation: softRise 0.4s ease-out both;
}

div[data-testid="stDataFrame"] {
    animation: softRise 0.55s ease-out both;
}

.stTabs [data-baseweb="tab"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 10px 18px;
    font-weight: 600;
    color: #334155;
}

.stTabs [aria-selected="true"] {
    background: #DBEAFE !important;
    border-color: #93C5FD !important;
    color: #1D4ED8 !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    overflow: hidden;
}

.stDownloadButton button {
    background: #2563EB;
    color: #FFFFFF;
    border-radius: 9px;
    border: none;
    font-weight: 600;
    padding: 0.5rem 1rem;
}

.stDownloadButton button:hover {
    background: #1D4ED8;
    color: #FFFFFF;
}

.panduan-box {
    background: #FFFFFF;
    border-left: 4px solid #2563EB;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================
# 3. FUNGSI BANTU
# =====================================================

LABEL_KOLOM = {
    "id_monitoring_udara": "ID Catatan",
    "session_id": "Sesi",
    "waktu_tercatat": "Waktu Pencatatan",
    "keterangan_anomali_final": "Jenis Anomali / Sensor",
    "suhu": "Suhu (°C)",
    "kelembaban": "Kelembaban (%)",
    "pm10": "PM10 (µg/m³)",
    "pm25": "PM2.5 (µg/m³)",
    "barometer": "Tekanan Udara (hPa)",
    "Status Deteksi": "Kondisi Pembacaan",
    "skor_severity_tanpa_barometer": "Skor Keparahan",
    "tingkat_severity_final": "Tingkat Keparahan",
    "jumlah_kejadian": "Jumlah Kejadian",
    "rata_rata_severity": "Rata-rata Keparahan",
    "severity_tertinggi": "Keparahan Tertinggi",
    "rendah": "Ringan (Rendah)",
    "sedang": "Waspada (Sedang)",
    "tinggi": "Mendesak (Tinggi)",
}


def format_sesi(value):
    """Mengubah nilai sesi menjadi label yang mudah dibaca."""
    try:
        return f"Sesi {int(float(value))}"
    except (ValueError, TypeError):
        return f"Sesi {value}"


def sort_key_sesi(value):
    """Kunci pengurutan numerik agar Sesi 2 tidak kalah dengan Sesi 10."""
    try:
        return (0, float(value))
    except (ValueError, TypeError):
        return (1, str(value))


def daftar_sesi(data):
    """Mengambil daftar sesi secara berurutan."""
    sesi = data["session_id"].dropna().unique().tolist()
    return sorted(sesi, key=sort_key_sesi)


def normalisasi_severity(series):
    """Merapikan label tingkat keparahan agar konsisten."""
    peta = {
        "rendah": "Rendah",
        "ringan": "Rendah",
        "low": "Rendah",
        "sedang": "Sedang",
        "waspada": "Sedang",
        "medium": "Sedang",
        "tinggi": "Tinggi",
        "mendesak": "Tinggi",
        "high": "Tinggi",
    }
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: peta.get(x, x.capitalize() if x else "Tidak Diketahui"))
    )


def tampilkan_tabel(data, kolom):
    """Menampilkan tabel dengan nama kolom yang ramah dibaca."""
    kolom_tersedia = [k for k in kolom if k in data.columns]
    if not kolom_tersedia:
        st.info("Kolom data belum tersedia untuk ditampilkan.")
        return

    tabel = data[kolom_tersedia].rename(columns=LABEL_KOLOM)
    st.dataframe(tabel, use_container_width=True, hide_index=True)


def siapkan_csv(data, kolom):
    """Menyiapkan file CSV yang aman dibuka di Excel."""
    kolom_tersedia = [k for k in kolom if k in data.columns]
    tabel = data[kolom_tersedia].rename(columns=LABEL_KOLOM)
    return tabel.to_csv(index=False).encode("utf-8-sig")


# =====================================================
# 4. MEMBACA DATA
# =====================================================

@st.cache_data
def load_data():
    data = pd.read_csv("outputs/data_dashboard.csv")

    kolom_wajib = [
        "session_id",
        "waktu_tercatat",
        "suhu",
        "kelembaban",
        "pm10",
        "pm25",
        "barometer",
        "hybrid_anomaly",
        "tingkat_severity_final",
        "keterangan_anomali_final",
    ]

    kolom_hilang = [k for k in kolom_wajib if k not in data.columns]
    if kolom_hilang:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(kolom_hilang)}")

    data["waktu_tercatat"] = pd.to_datetime(data["waktu_tercatat"], errors="coerce")

    kolom_numerik = [
        "session_id",
        "suhu",
        "kelembaban",
        "pm10",
        "pm25",
        "barometer",
        "skor_severity_tanpa_barometer",
    ]
    for kolom in kolom_numerik:
        if kolom in data.columns:
            data[kolom] = pd.to_numeric(data[kolom], errors="coerce")

    nilai_boolean = (
        data["hybrid_anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        })
    )
    if nilai_boolean.isna().any():
        raise ValueError("Terdapat nilai tidak valid pada kolom hybrid_anomaly.")

    data["hybrid_anomaly"] = nilai_boolean.astype(bool)
    data["tingkat_severity_final"] = normalisasi_severity(
        data["tingkat_severity_final"]
    )

    return data


@st.cache_data
def load_rekap_severity():
    rekap = pd.read_csv("outputs/rekap_severity_per_sesi.csv")

    kolom_wajib = [
        "session_id",
        "jumlah_kejadian",
        "rata_rata_severity",
        "severity_tertinggi",
        "rendah",
        "sedang",
        "tinggi",
    ]
    kolom_hilang = [k for k in kolom_wajib if k not in rekap.columns]
    if kolom_hilang:
        raise ValueError(f"Kolom rekap tidak ditemukan: {', '.join(kolom_hilang)}")

    for kolom in ["jumlah_kejadian", "rata_rata_severity", "rendah", "sedang", "tinggi"]:
        rekap[kolom] = pd.to_numeric(rekap[kolom], errors="coerce").fillna(0)

    rekap["severity_tertinggi"] = normalisasi_severity(rekap["severity_tertinggi"])
    rekap["_urutan_sesi"] = rekap["session_id"].map(sort_key_sesi)
    rekap = rekap.sort_values("_urutan_sesi").drop(columns=["_urutan_sesi"]).reset_index(drop=True)

    return rekap


try:
    df = load_data()
except Exception as e:
    st.error(f"Gagal memuat data utama: {e}")
    st.stop()

if df.empty:
    st.warning("Data pemantauan masih kosong.")
    st.stop()

rekap = None
pesan_rekap = ""
try:
    rekap = load_rekap_severity()
except Exception as e:
    pesan_rekap = str(e)


# =====================================================
# 5. PERHITUNGAN RINGKASAN
# =====================================================

total_data = len(df)
total_normal = int((~df["hybrid_anomaly"]).sum())
total_anomali = int(df["hybrid_anomaly"].sum())
persentase_anomali = (total_anomali / total_data * 100) if total_data > 0 else 0.0
waktu_terakhir = df["waktu_tercatat"].max()
sesi_testing = daftar_sesi(df)
jumlah_sesi_testing = len(sesi_testing)


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown("# 🌿 UDARA SEHAT AI")
    st.caption("PANDUAN & INFORMASI DATA")
    st.divider()

    st.markdown("### Tentang Dashboard")
    st.write(
        "Dashboard ini membantu memantau kondisi udara dari sensor dan "
        "menandai pembacaan yang tidak wajar agar mudah diperiksa."
    )

    st.markdown("### Kamus Singkat")
    st.write("- **Normal:** Pembacaan sensor dalam batas wajar.")
    st.write("- **Tidak Wajar (Anomali):** Pembacaan menyimpang dari pola umum.")
    st.write("- **PM2.5 & PM10:** Partikel debu halus di udara; makin tinggi makin perlu diwaspadai.")
    st.write("- **Tingkat Keparahan:** *Rendah* (ringan), *Sedang* (waspada), *Tinggi* (mendesak).")

    st.divider()

    st.markdown("### Ringkasan Kumpulan Data")
    st.write("Total Keseluruhan: **38.531 baris** (52 sesi)")
    st.write("Data Latihan Model: **27.116 baris** (41 sesi)")
    st.write(f"Data Uji Dipantau: **{total_data:,} baris** ({jumlah_sesi_testing} sesi)")

    if pd.notna(waktu_terakhir):
        st.divider()
        st.markdown("### Pembaruan Data Terakhir")
        st.write(waktu_terakhir.strftime("%d-%m-%Y %H:%M:%S"))


# =====================================================
# 7. HEADER
# =====================================================

st.markdown(
    """
<div style="
    background: linear-gradient(120deg, #0F172A, #1D4ED8);
    padding: 28px 32px;
    border-radius: 16px;
    margin-bottom: 22px;
">
    <h1 style="color: #FFFFFF; margin: 0; font-size: 30px;">
        Pemantauan Kualitas Udara
    </h1>
    <p style="
        color: #DBEAFE;
        margin-top: 10px;
        margin-bottom: 16px;
        font-size: 15px;
        line-height: 1.6;
    ">
        Pantau suhu, kelembaban, partikel debu udara, dan tekanan udara secara praktis
        untuk mengenali kondisi tidak wajar sejak dini.
    </p>
    <span style="
        display: inline-block;
        background: #EFF6FF;
        color: #1E40AF;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    ">
        DETEKSI OTOMATIS BERBASIS AI
    </span>
</div>
""",
    unsafe_allow_html=True,
)


# =====================================================
# 8. RINGKASAN UTAMA & PEMBAGIAN DATA
# =====================================================

st.subheader("Ringkasan Kondisi Pembacaan")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Catatan Uji", f"{total_data:,}")
col2.metric("Pembacaan Normal", f"{total_normal:,}")
col3.metric("Pembacaan Tidak Wajar", f"{total_anomali:,}")
col4.metric("Persentase Tidak Wajar", f"{persentase_anomali:.2f}%")

st.caption(
    "Catatan 'Tidak Wajar' menandakan data sensor yang berbeda dari pola normal "
    "dan layak dicek pada tab Detail Ketidakwajaran."
)

with st.expander("Lihat informasi pembagian data latihan dan data uji"):
    d1, d2, d3 = st.columns(3)
    d1.metric("Seluruh Data", "38.531 baris", "52 sesi")
    d2.metric("Data Latihan (Training)", "27.116 baris", "41 sesi")
    d3.metric("Data Uji (Testing)", f"{total_data:,} baris", f"{jumlah_sesi_testing} sesi")
    st.caption(
        "Data dibagi per sesi pengamatan agar pengujian mencerminkan kondisi "
        "pemantauan nyata di lapangan."
    )


# =====================================================
# 9. TAB DASHBOARD
# =====================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Ringkasan Umum",
    "🌡️ Grafik per Sensor",
    "🕒 Riwayat Waktu",
    "🚨 Detail Ketidakwajaran",
])


# =====================================================
# TAB 1 - RINGKASAN UMUM
# =====================================================

with tab1:
    st.markdown(
        """
        <div class="panduan-box">
            <b>Cara membaca tab ini:</b> Lihat perbandingan jumlah data <b>Normal</b> dan
            <b>Tidak Wajar</b>, lalu cek seberapa sering kejadian tidak wajar berada di
            tingkat <b>Rendah</b>, <b>Sedang</b>, atau <b>Tinggi</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Perbandingan Kondisi Pembacaan")
    col1, col2 = st.columns([1.4, 1])

    grafik_kondisi = pd.DataFrame({
        "Kondisi": ["Normal", "Tidak Wajar"],
        "Jumlah Catatan": [total_normal, total_anomali],
    })

    with col1:
        st.markdown("#### Grafik Jumlah Catatan")
        st.bar_chart(grafik_kondisi.set_index("Kondisi"))

    with col2:
        st.markdown("#### Tabel Ringkasan")
        st.dataframe(grafik_kondisi, use_container_width=True, hide_index=True)
        st.info(
            "Sistem menggabungkan aturan ambang batas dan pembelajaran pola data "
            "untuk menemukan pembacaan yang menyimpang."
        )

    st.divider()
    st.subheader("Tingkat Keparahan Kejadian")

    if rekap is not None and not rekap.empty:
        jumlah_kejadian = int(rekap["jumlah_kejadian"].sum())
        total_rendah = int(rekap["rendah"].sum())
        total_sedang = int(rekap["sedang"].sum())
        total_tinggi = int(rekap["tinggi"].sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Kejadian", f"{jumlah_kejadian:,}")
        k2.metric("Rendah (Ringan)", f"{total_rendah:,}")
        k3.metric("Sedang (Waspada)", f"{total_sedang:,}")
        k4.metric("Tinggi (Mendesak)", f"{total_tinggi:,}")

        st.caption(
            "Satu kejadian dapat terdiri dari beberapa baris pembacaan beruntun "
            "yang dikelompokkan sebagai satu peristiwa."
        )

        g1, g2 = st.columns(2)

        severity_series = pd.Series(
            {"Rendah": total_rendah, "Sedang": total_sedang, "Tinggi": total_tinggi}
        )

        with g1:
            st.markdown("#### Grafik Tingkat Keparahan")
            st.bar_chart(severity_series)

        with g2:
            st.markdown("#### Persentase Tiap Tingkat")
            if jumlah_kejadian > 0:
                tabel_severity = pd.DataFrame({
                    "Tingkat Keparahan": ["Rendah (Ringan)", "Sedang (Waspada)", "Tinggi (Mendesak)"],
                    "Jumlah Kejadian": [total_rendah, total_sedang, total_tinggi],
                    "Persentase (%)": [
                        round(total_rendah / jumlah_kejadian * 100, 2),
                        round(total_sedang / jumlah_kejadian * 100, 2),
                        round(total_tinggi / jumlah_kejadian * 100, 2),
                    ],
                })
                st.dataframe(tabel_severity, use_container_width=True, hide_index=True)
            else:
                st.info("Belum ada kejadian yang tercatat.")

        st.divider()
        st.subheader("Rekap Keparahan per Sesi")

        rekap_tampil = rekap.copy()
        rekap_tampil["Label Sesi"] = rekap_tampil["session_id"].map(format_sesi)

        st.markdown("#### Rata-rata Skor Keparahan per Sesi")
        st.line_chart(
            rekap_tampil.set_index("Label Sesi")[["rata_rata_severity"]].rename(
                columns={"rata_rata_severity": "Rata-rata Keparahan"}
            )
        )

        st.markdown("#### Rincian Tiap Sesi")
        tampilkan_tabel(
            rekap_tampil,
            [
                "Label Sesi",
                "jumlah_kejadian",
                "rata_rata_severity",
                "severity_tertinggi",
                "rendah",
                "sedang",
                "tinggi",
            ],
        )
    else:
        st.warning(
            "Data rekap keparahan per sesi belum dapat ditampilkan. "
            f"Detail: {pesan_rekap or 'Data rekap kosong.'}"
        )


# =====================================================
# TAB 2 - GRAFIK PER SENSOR
# =====================================================

with tab2:
    st.markdown(
        """
        <div class="panduan-box">
            <b>Cara membaca tab ini:</b> Pilih sesi dan salah satu parameter sensor
            untuk melihat naik-turunnya nilai dari waktu ke waktu beserta nilai
            terendah, rata-rata, dan tertingginya.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Monitoring Nilai Sensor per Sesi")

    f1, f2, f3 = st.columns([1.2, 1.2, 1.6])

    with f1:
        pilihan_sesi_sensor = st.selectbox(
            "Pilih Sesi",
            sesi_testing,
            format_func=format_sesi,
            key="sensor_session",
        )

    daftar_sensor = {
        "Suhu Udara (°C)": ("suhu", "°C"),
        "Kelembaban Udara (%)": ("kelembaban", "%"),
        "Partikel Debu PM10 (µg/m³)": ("pm10", "µg/m³"),
        "Partikel Debu Halus PM2.5 (µg/m³)": ("pm25", "µg/m³"),
        "Tekanan Udara / Barometer (hPa)": ("barometer", "hPa"),
    }

    with f2:
        pilihan_sensor = st.selectbox(
            "Pilih Parameter Sensor",
            list(daftar_sensor.keys()),
            key="sensor_parameter",
        )

    with f3:
        jumlah_titik = st.select_slider(
            "Jumlah Titik Data Terbaru",
            options=[50, 100, 250, 500, 1000, 2000],
            value=500,
            key="sensor_jumlah_data",
        )

    nama_kolom, satuan = daftar_sensor[pilihan_sensor]

    df_sensor_sesi = (
        df[df["session_id"] == pilihan_sesi_sensor]
        .dropna(subset=["waktu_tercatat"])
        .sort_values("waktu_tercatat")
    )

    m1, m2 = st.columns(2)
    m1.metric("Sesi Aktif", format_sesi(pilihan_sesi_sensor))
    m2.metric("Jumlah Data di Sesi Ini", f"{len(df_sensor_sesi):,}")

    grafik_sensor = (
        df_sensor_sesi[["waktu_tercatat", nama_kolom]]
        .dropna()
        .tail(jumlah_titik)
    )

    st.markdown(f"#### {pilihan_sensor} — {format_sesi(pilihan_sesi_sensor)}")

    if not grafik_sensor.empty:
        st.line_chart(
            grafik_sensor.set_index("waktu_tercatat")[[nama_kolom]].rename(
                columns={nama_kolom: pilihan_sensor}
            )
        )

        s1, s2, s3 = st.columns(3)
        s1.metric("Terendah", f"{grafik_sensor[nama_kolom].min():.2f} {satuan}")
        s2.metric("Rata-rata", f"{grafik_sensor[nama_kolom].mean():.2f} {satuan}")
        s3.metric("Tertinggi", f"{grafik_sensor[nama_kolom].max():.2f} {satuan}")
    else:
        st.warning("Tidak ada data sensor yang dapat ditampilkan untuk sesi ini.")


# =====================================================
# TAB 3 - RIWAYAT WAKTU
# =====================================================

with tab3:
    st.markdown(
        """
        <div class="panduan-box">
            <b>Cara membaca tab ini:</b> Gunakan filter waktu dan sesi untuk memeriksa
            catatan mentah pembacaan sensor, lalu unduh hasilnya dalam format CSV bila perlu.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Riwayat Pembacaan Sensor")

    r1, r2 = st.columns([1.5, 1])

    with r1:
        pilihan_rentang = st.radio(
            "Rentang Waktu dari Data Terakhir",
            ["10 Menit Terakhir", "30 Menit Terakhir", "60 Menit Terakhir", "Semua Data"],
            horizontal=True,
            key="history_range",
        )

    with r2:
        pilihan_sesi_riwayat = st.selectbox(
            "Filter Sesi",
            ["Semua Sesi"] + sesi_testing,
            format_func=lambda x: "Semua Sesi" if x == "Semua Sesi" else format_sesi(x),
            key="history_session",
        )

    data_dasar = df.dropna(subset=["waktu_tercatat"]).copy()
    if pilihan_sesi_riwayat != "Semua Sesi":
        data_dasar = data_dasar[data_dasar["session_id"] == pilihan_sesi_riwayat]

    if not data_dasar.empty:
        waktu_akhir_riwayat = data_dasar["waktu_tercatat"].max()

        peta_menit = {
            "10 Menit Terakhir": 10,
            "30 Menit Terakhir": 30,
            "60 Menit Terakhir": 60,
        }

        if pilihan_rentang in peta_menit:
            batas_waktu = waktu_akhir_riwayat - pd.Timedelta(minutes=peta_menit[pilihan_rentang])
            df_riwayat = data_dasar[
                (data_dasar["waktu_tercatat"] >= batas_waktu)
                & (data_dasar["waktu_tercatat"] <= waktu_akhir_riwayat)
            ].copy()
            st.caption(
                f"Rentang waktu: {batas_waktu.strftime('%d-%m-%Y %H:%M:%S')} "
                f"s/d {waktu_akhir_riwayat.strftime('%d-%m-%Y %H:%M:%S')}"
            )
        else:
            df_riwayat = data_dasar.copy()
            st.caption("Menampilkan seluruh catatan waktu yang tersedia pada pilihan sesi.")

        df_riwayat = df_riwayat.sort_values("waktu_tercatat", ascending=False).copy()
        df_riwayat["Status Deteksi"] = df_riwayat["hybrid_anomaly"].map({
            True: "Tidak Wajar",
            False: "Normal",
        })
        df_riwayat["Label Sesi"] = df_riwayat["session_id"].map(format_sesi)

        c1, c2 = st.columns(2)
        c1.metric("Jumlah Baris Ditampilkan", f"{len(df_riwayat):,}")
        c2.metric(
            "Sesi Dipilih",
            "Semua Sesi" if pilihan_sesi_riwayat == "Semua Sesi" else format_sesi(pilihan_sesi_riwayat),
        )

        kolom_riwayat = [
            "waktu_tercatat",
            "Label Sesi",
            "suhu",
            "kelembaban",
            "pm10",
            "pm25",
            "barometer",
            "Status Deteksi",
            "tingkat_severity_final",
        ]

        st.markdown("#### Tabel Riwayat")
        tampilkan_tabel(df_riwayat, kolom_riwayat)

        st.download_button(
            "📥 Unduh Riwayat (CSV)",
            data=siapkan_csv(df_riwayat, kolom_riwayat),
            file_name="riwayat_kualitas_udara.csv",
            mime="text/csv",
        )
    else:
        st.info("Tidak ada data yang cocok dengan filter yang dipilih.")


# =====================================================
# TAB 4 - DETAIL KETIDAKWAJARAN
# =====================================================

with tab4:
    st.markdown(
        """
        <div class="panduan-box">
            <b>Cara membaca tab ini:</b> Fokus melihat catatan yang terdeteksi
            <b>Tidak Wajar</b>. Kolom <b>Jenis Anomali / Sensor</b> menjelaskan anomali
            yang dikenali oleh rule-based. Jika hanya AI yang mendeteksi pola tidak normal,
            sensor spesifik belum tentu dapat ditentukan. Saring berdasarkan sesi atau
            tingkat keparahan untuk menemukan waktu yang perlu diperiksa.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Daftar Pembacaan Tidak Wajar")

    df_anomali = df[df["hybrid_anomaly"]].copy()

    a1, a2 = st.columns(2)
    with a1:
        pilihan_sesi_anomali = st.selectbox(
            "Pilih Sesi",
            ["Semua Sesi"] + sesi_testing,
            format_func=lambda x: "Semua Sesi" if x == "Semua Sesi" else format_sesi(x),
            key="anomaly_session",
        )

    with a2:
        pilihan_severity = st.multiselect(
            "Filter Tingkat Keparahan",
            ["Rendah", "Sedang", "Tinggi"],
            default=["Rendah", "Sedang", "Tinggi"],
            key="anomaly_severity",
        )

    if pilihan_sesi_anomali != "Semua Sesi":
        df_anomali = df_anomali[df_anomali["session_id"] == pilihan_sesi_anomali]

    if pilihan_severity:
        df_anomali = df_anomali[df_anomali["tingkat_severity_final"].isin(pilihan_severity)]
    else:
        df_anomali = df_anomali.iloc[0:0]

    df_anomali = df_anomali.sort_values("waktu_tercatat", ascending=False).copy()
    df_anomali["Label Sesi"] = df_anomali["session_id"].map(format_sesi)

    st.divider()

    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Total Catatan Tidak Wajar", f"{len(df_anomali):,}")
    x2.metric("Rendah", f"{(df_anomali['tingkat_severity_final'] == 'Rendah').sum():,}")
    x3.metric("Sedang", f"{(df_anomali['tingkat_severity_final'] == 'Sedang').sum():,}")
    x4.metric("Tinggi", f"{(df_anomali['tingkat_severity_final'] == 'Tinggi').sum():,}")

    if pilihan_sesi_anomali == "Semua Sesi":
        st.info("Menampilkan data tidak wajar dari seluruh sesi uji.")
    else:
        st.info(f"Menampilkan data tidak wajar pada {format_sesi(pilihan_sesi_anomali)}.")

    kolom_anomali = [
        "id_monitoring_udara",
        "Label Sesi",
        "waktu_tercatat",
        "keterangan_anomali_final",
        "suhu",
        "kelembaban",
        "pm10",
        "pm25",
        "barometer",
        "skor_severity_tanpa_barometer",
        "tingkat_severity_final",
    ]

    st.markdown("#### Tabel Rincian")
    tampilkan_tabel(df_anomali, kolom_anomali)

    st.download_button(
        label="📥 Unduh Data Tidak Wajar (CSV)",
        data=siapkan_csv(df_anomali, kolom_anomali),
        file_name="data_tidak_wajar_udara.csv",
        mime="text/csv",
    )


# =====================================================
# 10. FOOTER
# =====================================================

st.divider()
st.markdown(
    """
<div style="text-align:center; padding:12px;">
    <p style="color:#64748B; font-size:13px; margin:0;">
        <b>Dashboard Pemantauan Kualitas Udara</b> · Sistem Deteksi Kondisi Tidak Wajar Berbasis AI
    </p>
</div>
""",
    unsafe_allow_html=True,
)
