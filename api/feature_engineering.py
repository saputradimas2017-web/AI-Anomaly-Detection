
import pandas as pd
import numpy as np


FITUR_MODEL = [
    "suhu",
    "kelembaban",
    "pm10",
    "pm25",
    "barometer",
    "barometer_duration",
    "barometer_change_flag",
    "barometer_delta",
    "pm10_duration",
    "pm10_change_flag",
    "pm10_delta",
    "pm25_duration",
    "pm25_change_flag",
    "pm25_delta",
    "gap_panjang_flag",
    "awal_sesi_flag"
]


def buat_fitur(riwayat):
    if not riwayat:
        raise ValueError("Riwayat sensor masih kosong")

    df = pd.DataFrame(riwayat).copy()

    df["waktu_tercatat"] = pd.to_datetime(
        df["waktu_tercatat"],
        format="ISO8601",
        errors="raise"
    )

    df = df.sort_values("waktu_tercatat").reset_index(drop=True)

    # Menghitung jarak waktu antar pembacaan
    df["gap_sec"] = (
        df["waktu_tercatat"].diff().dt.total_seconds()
    )

    # Membentuk sesi baru jika jeda lebih dari 1 jam
    df["awal_sesi_flag"] = (
        df["gap_sec"].isna() |
        (df["gap_sec"] > 3600)
    ).astype(int)

    df["session_id"] = df["awal_sesi_flag"].cumsum()

    # Flag jeda panjang dalam sesi
    df["gap_panjang_flag"] = (
        (df["session_id"] == df["session_id"].shift()) &
        (df["gap_sec"] > 300)
    ).astype(int)

    # Menghitung fitur temporal setiap sensor
    for sensor in ["barometer", "pm10", "pm25"]:

        perubahan = (
            df["session_id"].ne(df["session_id"].shift()) |
            df[sensor].ne(df[sensor].shift())
        )

        grup = (
            perubahan |
            (df["gap_sec"] > 300)
        ).cumsum()

        waktu_awal = (
            df.groupby(grup)["waktu_tercatat"]
            .transform("first")
        )

        df[f"{sensor}_duration"] = (
            df["waktu_tercatat"] - waktu_awal
        ).dt.total_seconds() / 60

        df[f"{sensor}_change_flag"] = perubahan.astype(int)

        df[f"{sensor}_delta"] = (
            df.groupby("session_id")[sensor]
            .diff()
            .fillna(0)
        )

    # Mengambil fitur untuk model
    fitur = df[FITUR_MODEL].iloc[[-1]].copy()

    # Memastikan seluruh fitur berupa angka valid
    fitur = fitur.replace([np.inf, -np.inf], np.nan)

    if fitur.isna().any().any():
        raise ValueError("Terdapat fitur yang tidak valid")

    return fitur

def buat_semua_fitur(riwayat):
    """
    Menghasilkan fitur seluruh riwayat sensor
    untuk kebutuhan deteksi dan Severity Score.
    """

    if not riwayat:
        raise ValueError("Riwayat sensor masih kosong")

    df = pd.DataFrame(riwayat).copy()

    df["waktu_tercatat"] = pd.to_datetime(
        df["waktu_tercatat"],
        format="ISO8601",
        errors="raise"
    )

    df = df.sort_values(
        "waktu_tercatat"
    ).reset_index(drop=True)

    df["gap_sec"] = (
        df["waktu_tercatat"].diff().dt.total_seconds()
    )

    df["awal_sesi_flag"] = (
        df["gap_sec"].isna() |
        (df["gap_sec"] > 3600)
    ).astype(int)

    df["session_id"] = df["awal_sesi_flag"].cumsum()

    df["gap_panjang_flag"] = (
        (df["session_id"] == df["session_id"].shift()) &
        (df["gap_sec"] > 300)
    ).astype(int)

    for sensor in ["barometer", "pm10", "pm25"]:

        perubahan = (
            df["session_id"].ne(df["session_id"].shift()) |
            df[sensor].ne(df[sensor].shift())
        )

        grup = (
            perubahan |
            (df["gap_sec"] > 300)
        ).cumsum()

        waktu_awal = (
            df.groupby(grup)["waktu_tercatat"]
            .transform("first")
        )

        df[f"{sensor}_duration"] = (
            df["waktu_tercatat"] - waktu_awal
        ).dt.total_seconds() / 60

        df[f"{sensor}_change_flag"] = (
            perubahan.astype(int)
        )

        df[f"{sensor}_delta"] = (
            df.groupby("session_id")[sensor]
            .diff()
            .fillna(0)
        )

    fitur = df[
        FITUR_MODEL
    ].copy()

    fitur = fitur.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if fitur.isna().any().any():
        raise ValueError("Terdapat fitur yang tidak valid")

    return fitur

