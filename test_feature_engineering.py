
import pandas as pd
import pytest

from api.feature_engineering import buat_fitur, FITUR_MODEL


@pytest.fixture
def riwayat_sensor():
    return [
        {
            "waktu_tercatat": "2026-12-09 23:00:00",
            "suhu": 28.5,
            "kelembaban": 65,
            "pm10": 25,
            "pm25": 12,
            "barometer": 702.5
        },
        {
            "waktu_tercatat": "2026-12-09 23:01:00",
            "suhu": 28.6,
            "kelembaban": 64,
            "pm10": 27,
            "pm25": 13,
            "barometer": 702.5
        },
        {
            "waktu_tercatat": "2026-12-09 23:02:00",
            "suhu": 28.7,
            "kelembaban": 64,
            "pm10": 85,
            "pm25": 40,
            "barometer": 702.5
        }
    ]


def test_fitur_sesuai_urutan_model(riwayat_sensor):
    hasil = buat_fitur(riwayat_sensor)

    assert list(hasil.columns) == FITUR_MODEL
    assert len(hasil) == 1
    assert len(hasil.columns) == 16


def test_delta_sensor_terhitung(riwayat_sensor):
    hasil = buat_fitur(riwayat_sensor)

    assert hasil.iloc[0]["pm10_delta"] == 58
    assert hasil.iloc[0]["pm25_delta"] == 27


def test_fitur_berisi_nilai_numerik_valid(riwayat_sensor):
    hasil = buat_fitur(riwayat_sensor)

    assert hasil.notna().all().all()
    assert all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in hasil.dtypes
    )


def test_riwayat_kosong_menghasilkan_error():
    with pytest.raises(ValueError, match="Riwayat sensor masih kosong"):
        buat_fitur([])
