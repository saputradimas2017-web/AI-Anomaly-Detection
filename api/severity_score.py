
import pandas as pd


# Batas normal sensor berdasarkan data training sesi 1â€“41
BATAS_SENSOR = {
    "suhu": (15.04, 38.48),
    "kelembaban": (20.50, 96.50),
    "pm10": (-17.00, 79.00),
    "pm25": (-5.00, 35.00)
}

# Batas skor Isolation Forest dari data training
BATAS_IF_MIN = -0.173239383444280
BATAS_DURASI_P95 = 780.15  # P95 durasi kejadian dari evaluasi testing (detik)

SENSOR_SEVERITY = list(BATAS_SENSOR.keys())


def kategori_severity(skor):
    if skor < 30:
        return "Rendah"
    elif skor < 60:
        return "Sedang"
    return "Tinggi"


def tentukan_jenis(row):
    jenis = []

    if row["kandidat_spike"]:
        jenis.append("SPIKE")

    if row["stuck_value"]:
        jenis.append("STUCK")

    if row["unusual_value"]:
        jenis.append("UNUSUAL")

    if len(jenis) == 0:
        return "AI Anomaly"

    return " + ".join(jenis)


def hitung_severity_score(data_hybrid):
    """
    Menghitung Severity Score berdasarkan seluruh data Hybrid AI.

    Data yang digunakan:
    - session_id
    - waktu_tercatat
    - hybrid_anomaly
    - kandidat_spike
    - stuck_value
    - unusual_value
    - suhu, kelembaban, pm10, pm25
    - skor_if
    - ai_anomaly
    - rule_based_anomaly
    """

    kolom_wajib = [
        "session_id",
        "waktu_tercatat",
        "hybrid_anomaly",
        "kandidat_spike",
        "stuck_value",
        "unusual_value",
        "suhu",
        "kelembaban",
        "pm10",
        "pm25",
        "skor_if",
        "ai_anomaly",
        "rule_based_anomaly"
    ]

    if data_hybrid.empty:
        return pd.DataFrame()

    kolom_hilang = [
        kolom for kolom in kolom_wajib
        if kolom not in data_hybrid.columns
    ]

    if kolom_hilang:
        raise ValueError(
            f"Kolom data belum lengkap: {kolom_hilang}"
        )

    df_hybrid = data_hybrid.copy()

    df_hybrid["waktu_tercatat"] = pd.to_datetime(
        df_hybrid["waktu_tercatat"],
        format="ISO8601"
    )

    df_hybrid = df_hybrid.sort_values(
        ["session_id", "waktu_tercatat"]
    ).reset_index(drop=True)

    # Mengambil seluruh baris anomali Hybrid AI
    df = df_hybrid[
        df_hybrid["hybrid_anomaly"].astype(bool)
    ].copy()

    if df.empty:
        return pd.DataFrame()

    # Menentukan jenis anomali
    df["jenis_anomali_final"] = df.apply(
        tentukan_jenis,
        axis=1
    )

    # Menghitung interval antar-data dalam setiap sesi
    df["interval_detik"] = (
        df.groupby("session_id")["waktu_tercatat"]
        .diff()
        .dt.total_seconds()
    )

    # Membentuk kelompok kejadian anomali
    sesi_berubah = (
        df["session_id"] != df["session_id"].shift()
    )

    jenis_berubah = (
        df["jenis_anomali_final"]
        != df["jenis_anomali_final"].shift()
    )

    jeda_panjang = df["interval_detik"] > 300

    df["kejadian_baru"] = (
        sesi_berubah | jenis_berubah | jeda_panjang
    )

    df["id_kejadian"] = df["kejadian_baru"].cumsum()

    # Ringkasan kejadian
    ringkasan = (
        df.groupby([
            "session_id",
            "id_kejadian",
            "jenis_anomali_final"
        ])
        .agg(
            waktu_mulai=("waktu_tercatat", "min"),
            waktu_selesai=("waktu_tercatat", "max"),
            jumlah_data=("waktu_tercatat", "size")
        )
        .reset_index()
    )

    # Menghitung median interval dari seluruh data testing
    df_interval = df_hybrid.copy()

    df_interval["interval_sesi"] = (
        df_interval.groupby("session_id")["waktu_tercatat"]
        .diff()
        .dt.total_seconds()
    )

    interval_valid = df_interval[
        df_interval["interval_sesi"].between(1, 300)
    ]

    median_interval_sesi = (
        interval_valid.groupby("session_id")["interval_sesi"]
        .median()
    )

    median_interval_global = (
        interval_valid["interval_sesi"].median()
    )

    if pd.isna(median_interval_global):
        median_interval_global = 60.0

    ringkasan["interval_pengamatan_detik"] = (
        ringkasan["session_id"]
        .map(median_interval_sesi)
        .fillna(median_interval_global)
    )

    # Durasi kejadian ditambah interval pengamatan
    ringkasan["durasi_detik"] = (
        (
            ringkasan["waktu_selesai"]
            - ringkasan["waktu_mulai"]
        ).dt.total_seconds()
        + ringkasan["interval_pengamatan_detik"]
    )

    # Menghitung deviasi empat sensor
    kolom_deviasi = []

    for sensor, (bawah, atas) in BATAS_SENSOR.items():
        rentang = atas - bawah
        kolom = f"deviasi_{sensor}"

        kolom_deviasi.append(kolom)
        df[kolom] = 0.0

        kondisi_bawah = df[sensor] < bawah
        kondisi_atas = df[sensor] > atas

        df.loc[kondisi_bawah, kolom] = (
            (bawah - df.loc[kondisi_bawah, sensor])
            / rentang * 100
        )

        df.loc[kondisi_atas, kolom] = (
            (df.loc[kondisi_atas, sensor] - atas)
            / rentang * 100
        )

    df["deviasi_sensor"] = (
        df[kolom_deviasi].mean(axis=1)
    )

    # Menghitung deviasi AI
    df["deviasi_ai"] = 0.0

    kondisi_ai = df["ai_anomaly"].astype(bool)

    df.loc[kondisi_ai, "deviasi_ai"] = (
        -df.loc[kondisi_ai, "skor_if"]
        / abs(BATAS_IF_MIN) * 100
    ).clip(0, 100)

    # Mengambil deviasi terbesar antara sensor dan AI
    df["deviasi_gabungan"] = df[
        ["deviasi_sensor", "deviasi_ai"]
    ].max(axis=1)

    # Skor deviasi dikelompokkan berdasarkan ID kejadian
    ringkasan_deviasi = (
        df.groupby("id_kejadian")
        .agg(
            skor_deviasi=("deviasi_gabungan", "mean")
        )
        .reset_index()
    )

    # Menghitung skor durasi menggunakan P95
    batas_durasi = BATAS_DURASI_P95

    if pd.isna(batas_durasi) or batas_durasi <= 0:
        batas_durasi = 1.0

    ringkasan["skor_durasi"] = (
        ringkasan["durasi_detik"]
        / batas_durasi * 100
    ).clip(0, 100)

    # Menghitung jumlah sensor yang terdampak
    for kolom in kolom_deviasi:
        df[kolom] = (df[kolom] > 0).astype(int)

    df["jumlah_sensor_terdampak"] = (
        df[kolom_deviasi].sum(axis=1)
    )

    ringkasan_sensor = (
        df.groupby(["session_id", "id_kejadian"])
        .agg(
            jumlah_sensor_terdampak=(
                "jumlah_sensor_terdampak",
                "max"
            )
        )
        .reset_index()
    )

    ringkasan_sensor["skor_sensor"] = (
        ringkasan_sensor["jumlah_sensor_terdampak"]
        / 4 * 100
    )

    # Menghitung kesepakatan Rule-Based dan AI
    df["kedua_metode"] = (
        df["rule_based_anomaly"].astype(bool)
        & df["ai_anomaly"].astype(bool)
    ).astype(int)

    ringkasan_agreement = (
        df.groupby(["session_id", "id_kejadian"])
        .agg(
            persentase_kesepakatan=(
                "kedua_metode",
                "mean"
            )
        )
        .reset_index()
    )

    ringkasan_agreement["skor_agreement"] = (
        ringkasan_agreement["persentase_kesepakatan"]
        * 100
    )

    # Menggabungkan seluruh komponen Severity Score
    hasil = (
        ringkasan
        .merge(
            ringkasan_deviasi,
            on="id_kejadian",
            how="left"
        )
        .merge(
            ringkasan_sensor,
            on=["session_id", "id_kejadian"],
            how="left"
        )
        .merge(
            ringkasan_agreement,
            on=["session_id", "id_kejadian"],
            how="left"
        )
    )

    # Menghitung Severity Score akhir
    hasil["severity_score"] = (
        hasil["skor_deviasi"] * 0.40
        + hasil["skor_durasi"] * 0.25
        + hasil["skor_sensor"] * 0.20
        + hasil["skor_agreement"] * 0.15
    )

    # Menentukan tingkat Severity
    hasil["tingkat_severity"] = (
        hasil["severity_score"].apply(kategori_severity)
    )

    return hasil
