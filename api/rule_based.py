
import json
from pathlib import Path


# Ambang Spike dari notebook
BATAS_SPIKE_PM10 = 24
BATAS_SPIKE_PM25 = 12

# Ambang Stuck dari notebook
BATAS_STUCK = {
    "barometer": 10,
    "pm10": 15,
    "pm25": 15
}

# Notebook 03 menghitung batas IQR dari sesi pelatihan.
IQR_PATH = Path(__file__).resolve().parent.parent / "models" / "batas_iqr.json"
BATAS_IQR = json.loads(IQR_PATH.read_text(encoding="utf-8"))


def deteksi_rule_based(fitur):
    """
    Mendeteksi Spike, Stuck, dan Unusual
    pada satu baris fitur sensor terbaru.
    """

    data = fitur.iloc[-1]

    # 1. Deteksi Spike
    spike_pm10 = abs(data["pm10_delta"]) > BATAS_SPIKE_PM10
    spike_pm25 = abs(data["pm25_delta"]) > BATAS_SPIKE_PM25

    kandidat_spike = bool(spike_pm10 or spike_pm25)

    # 2. Deteksi Stuck
    stuck_sensor = {}

    for sensor, batas in BATAS_STUCK.items():
        stuck_sensor[sensor] = bool(
            data[f"{sensor}_duration"] > batas
        )

    stuck_value = any(stuck_sensor.values())

    # 3. Deteksi Unusual
    unusual_sensor = {}

    for sensor, batas in BATAS_IQR.items():
        nilai = data[sensor]

        unusual_sensor[sensor] = bool(
            nilai < batas["bawah"] or
            nilai > batas["atas"]
        )

    unusual_value = any(unusual_sensor.values())

    # 4. Penggabungan Rule-Based
    rule_based_anomaly = bool(
        kandidat_spike or stuck_value or unusual_value
    )

    return {
        "kandidat_spike": kandidat_spike,
        "spike_pm10": bool(spike_pm10),
        "spike_pm25": bool(spike_pm25),
        "stuck_sensor": stuck_sensor,
        "stuck_value": bool(stuck_value),
        "unusual_sensor": unusual_sensor,
        "unusual_value": bool(unusual_value),
        "rule_based_anomaly": rule_based_anomaly
    }