
import pandas as pd


# Ambang Spike dari notebook
BATAS_SPIKE_PM10 = 24
BATAS_SPIKE_PM25 = 12

# Ambang Stuck dari notebook
BATAS_STUCK = {
    "barometer": 10,
    "pm10": 15,
    "pm25": 15
}

# Batas IQR dari dataset pelatihan no-TVOC
BATAS_IQR = {
    "suhu": {
        "bawah": 14.69,
        "atas": 39.33
    },
    "kelembaban": {
        "bawah": 20.5,
        "atas": 96.5
    },
    "pm10": {
        "bawah": -16.0,
        "atas": 80.0
    },
    "pm25": {
        "bawah": -4.0,
        "atas": 36.0
    },
    "barometer": {
        "bawah": 694.660000000000082,
        "atas": 709.140000000000100
    }
}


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

def deteksi_rule_based_semua(fitur):
    """
    Mendeteksi Spike, Stuck, dan Unusual
    pada seluruh baris fitur sensor.
    """

    hasil = pd.DataFrame(index=fitur.index)

    # 1. Deteksi Spike
    hasil["spike_pm10"] = (
        fitur["pm10_delta"].abs() > BATAS_SPIKE_PM10
    )

    hasil["spike_pm25"] = (
        fitur["pm25_delta"].abs() > BATAS_SPIKE_PM25
    )

    hasil["kandidat_spike"] = (
        hasil["spike_pm10"] |
        hasil["spike_pm25"]
    )

    # 2. Deteksi Stuck
    for sensor, batas in BATAS_STUCK.items():
        hasil[f"stuck_{sensor}"] = (
            fitur[f"{sensor}_duration"] > batas
        )

    kolom_stuck = [
        f"stuck_{sensor}"
        for sensor in BATAS_STUCK
    ]

    hasil["stuck_value"] = hasil[
        kolom_stuck
    ].any(axis=1)

    # 3. Deteksi Unusual
    for sensor, batas in BATAS_IQR.items():
        hasil[f"unusual_{sensor}"] = (
            (fitur[sensor] < batas["bawah"]) |
            (fitur[sensor] > batas["atas"])
        )

    kolom_unusual = [
        f"unusual_{sensor}"
        for sensor in BATAS_IQR
    ]

    hasil["unusual_value"] = hasil[
        kolom_unusual
    ].any(axis=1)

    # 4. Penggabungan Rule-Based
    hasil["rule_based_anomaly"] = (
        hasil["kandidat_spike"] |
        hasil["stuck_value"] |
        hasil["unusual_value"]
    )

    return hasil
