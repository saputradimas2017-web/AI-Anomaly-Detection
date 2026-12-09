
import pandas as pd

from api.rule_based import deteksi_rule_based


def buat_data_sensor(**perubahan):
    data = {
        "suhu": 28.7,
        "kelembaban": 64,
        "pm10": 40,
        "pm25": 20,
        "barometer": 702.5,

        "pm10_delta": 5,
        "pm25_delta": 3,

        "barometer_duration": 2,
        "pm10_duration": 2,
        "pm25_duration": 2
    }

    data.update(perubahan)

    return pd.DataFrame([data])


def test_deteksi_kondisi_normal():
    hasil = deteksi_rule_based(buat_data_sensor())

    assert hasil["rule_based_anomaly"] is False
    assert hasil["kandidat_spike"] is False
    assert hasil["stuck_value"] is False
    assert hasil["unusual_value"] is False


def test_deteksi_spike_pm10():
    hasil = deteksi_rule_based(
        buat_data_sensor(pm10_delta=58)
    )

    assert hasil["kandidat_spike"] is True
    assert hasil["spike_pm10"] is True
    assert hasil["rule_based_anomaly"] is True


def test_deteksi_spike_pm25():
    hasil = deteksi_rule_based(
        buat_data_sensor(pm25_delta=27)
    )

    assert hasil["spike_pm25"] is True
    assert hasil["rule_based_anomaly"] is True


def test_deteksi_stuck_barometer():
    hasil = deteksi_rule_based(
        buat_data_sensor(barometer_duration=11)
    )

    assert hasil["stuck_value"] is True
    assert hasil["stuck_sensor"]["barometer"] is True


def test_deteksi_unusual_pm10():
    hasil = deteksi_rule_based(
        buat_data_sensor(pm10=100)
    )

    assert hasil["unusual_value"] is True
    assert hasil["unusual_sensor"]["pm10"] is True
    assert hasil["rule_based_anomaly"] is True
