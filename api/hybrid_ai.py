import joblib
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "hybrid_isolation_forest_no_tvoc.joblib"
)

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
    "awal_sesi_flag",
]


# Memuat model satu kali ketika modul dipanggil
model = joblib.load(MODEL_PATH)


def prediksi_ai(fitur):
    """
    Melakukan prediksi Isolation Forest
    menggunakan 16 fitur sesuai urutan model.

    Return:
        prediksi_if: 1 = Normal, -1 = Anomali
        ai_anomaly: True = Anomali, False = Normal
    """

    if isinstance(fitur, dict):
        data = pd.DataFrame([fitur])
    elif isinstance(fitur, pd.Series):
        data = pd.DataFrame([fitur.to_dict()])
    elif isinstance(fitur, pd.DataFrame):
        data = fitur.copy()
    else:
        raise TypeError(
            "Input harus berupa dict, Series, atau DataFrame."
        )

    kolom_kurang = [
        kolom for kolom in FITUR_MODEL
        if kolom not in data.columns
    ]

    if kolom_kurang:
        raise ValueError(
            f"Fitur model belum lengkap: {kolom_kurang}"
        )

    data_model = data[FITUR_MODEL]

    if data_model.isnull().any().any():
        raise ValueError(
            "Data fitur masih memiliki nilai kosong."
        )

    hasil = model.predict(data_model)

    prediksi_if = int(hasil[-1])
    ai_anomaly = prediksi_if == -1

    return {
        "prediksi_if": prediksi_if,
        "ai_anomaly": ai_anomaly,
    }
