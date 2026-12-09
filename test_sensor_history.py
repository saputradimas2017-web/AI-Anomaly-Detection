
import api.sensor_history as sensor_history


def test_simpan_dan_ambil_riwayat(monkeypatch, tmp_path):
    # Menggunakan database sementara, bukan database utama
    db_test = tmp_path / "sensor_test.db"

    monkeypatch.setattr(
        sensor_history,
        "DB_PATH",
        db_test
    )

    sensor_history.buat_tabel()

    data = {
        "waktu_tercatat": "2026-12-09 23:15:00",
        "suhu": 28.5,
        "kelembaban": 65,
        "pm10": 25,
        "pm25": 12,
        "barometer": 702.5
    }

    sensor_history.simpan_data(data)

    hasil = sensor_history.ambil_riwayat(limit=5)

    assert len(hasil) == 1
    assert hasil[0]["suhu"] == 28.5
    assert hasil[0]["pm10"] == 25
    assert hasil[0]["pm25"] == 12


def test_batas_jumlah_riwayat(monkeypatch, tmp_path):
    db_test = tmp_path / "sensor_test.db"

    monkeypatch.setattr(
        sensor_history,
        "DB_PATH",
        db_test
    )

    sensor_history.buat_tabel()

    for menit in range(3):
        sensor_history.simpan_data({
            "waktu_tercatat": f"2026-12-09 23:1{menit}:00",
            "suhu": 28.5 + menit,
            "kelembaban": 65,
            "pm10": 25 + menit,
            "pm25": 12,
            "barometer": 702.5
        })

    hasil = sensor_history.ambil_riwayat(limit=2)

    assert len(hasil) == 2
    assert hasil[-1]["pm10"] == 27
