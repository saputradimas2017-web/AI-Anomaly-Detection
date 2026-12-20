from flask import Flask, request, jsonify
from datetime import datetime
import numpy as np
import pandas as pd

from sensor_history import (
    buat_tabel,
    simpan_data,
    ambil_riwayat,
    ambil_semua_riwayat
)

from hybrid_detection import (
    deteksi_hybrid,
    deteksi_hybrid_semua
)

from severity_score import hitung_severity_score

app = Flask(__name__)

FITUR_SENSOR = [
    "suhu",
    "kelembaban",
    "pm10",
    "pm25",
    "barometer"
]

LIMIT_RIWAYAT = 500

# Memastikan tabel database tersedia
buat_tabel()


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "success",
        "message": "Hybrid AI Sensor Anomaly Detection API aktif",
        "model": "Rule-Based + Isolation Forest",
        "fitur_sensor": FITUR_SENSOR
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "status": "error",
                "message": "Data JSON tidak valid"
            }), 400

        # Memeriksa kelengkapan data sensor
        fitur_hilang = [
            fitur for fitur in FITUR_SENSOR
            if fitur not in data
        ]

        if fitur_hilang:
            return jsonify({
                "status": "error",
                "message": "Data sensor belum lengkap",
                "fitur_hilang": fitur_hilang
            }), 400

        # Memeriksa nilai sensor
        nilai_sensor = {}

        for fitur in FITUR_SENSOR:
            nilai = float(data[fitur])

            if not np.isfinite(nilai):
                raise ValueError(
                    f"Nilai {fitur} harus berupa angka valid"
                )

            nilai_sensor[fitur] = nilai

        # Waktu dibuat oleh server
        waktu_sekarang = datetime.now().isoformat(
            timespec="seconds"
        )

        data_simpan = {
            "waktu_tercatat": waktu_sekarang,
            **nilai_sensor
        }

        # Menyimpan data sensor
        simpan_data(data_simpan)

        # Mengambil riwayat sensor
        riwayat = ambil_riwayat(limit=LIMIT_RIWAYAT)

        # Menjalankan Hybrid AI
        hasil = deteksi_hybrid(riwayat)

        return jsonify({
            "status": "success",
            "waktu_tercatat": waktu_sekarang,
            "kategori": hasil["status"],
            "hybrid_anomaly": hasil["hybrid_anomaly"],
            "keterangan_anomali": hasil["keterangan_anomali"],
            "data_sensor": nilai_sensor,
            "hasil_rule_based": hasil["hasil_rule_based"],
            "hasil_ai": hasil["hasil_ai"]
        }), 200

    except (TypeError, ValueError, OverflowError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Terjadi kesalahan saat deteksi Hybrid AI"
        )

        return jsonify({
            "status": "error",
            "message": "Terjadi kesalahan pada proses deteksi"
        }), 500


@app.route("/severity", methods=["GET"])
def severity():

    try:
        # Mengambil seluruh riwayat sensor
        data = ambil_semua_riwayat()

        if not data:
            return jsonify({
                "status": "success",
                "message": "Belum ada riwayat data sensor",
                "jumlah_data": 0,
                "jumlah_kejadian": 0,
                "data_severity": []
            }), 200

        # Mengubah data menjadi DataFrame
        df = pd.DataFrame(data)

        df["waktu_tercatat"] = pd.to_datetime(
            df["waktu_tercatat"],
            format="ISO8601"
        )

        df = df.sort_values(
            "waktu_tercatat"
        ).reset_index(drop=True)

        # Menghitung session_id
        gap = df["waktu_tercatat"].diff().dt.total_seconds()

        df["session_id"] = (
            (gap.isna()) | (gap > 3600)
        ).cumsum()

        # Menjalankan deteksi Hybrid AI seluruh riwayat
        deteksi = deteksi_hybrid_semua(data)

        # Menggabungkan data sensor dan hasil deteksi
        gabungan = pd.concat(
            [
                df.reset_index(drop=True),
                deteksi.reset_index(drop=True)
            ],
            axis=1
        )

        # Menghitung Severity Score
        hasil = hitung_severity_score(gabungan)

        # Mengubah waktu menjadi format JSON
        hasil = hasil.copy()

        for kolom in ["waktu_mulai", "waktu_selesai"]:
            if kolom in hasil.columns:
                hasil[kolom] = hasil[kolom].apply(
                    lambda nilai: (
                        nilai.isoformat()
                        if isinstance(nilai, (pd.Timestamp, datetime))
                        else nilai
                    )
                )

        # Mengubah nilai kosong menjadi None
        hasil = hasil.astype(object).where(
            pd.notna(hasil),
            None
        )

        data_severity = hasil.to_dict(
            orient="records"
        )

        return jsonify({
            "status": "success",
            "jumlah_data": len(df),
            "jumlah_kejadian": len(hasil),
            "distribusi_severity": (
                hasil["tingkat_severity"].value_counts().to_dict()
                if "tingkat_severity" in hasil.columns
                else {}
            ),
            "data_severity": data_severity
        }), 200

    except Exception:
        app.logger.exception(
            "Terjadi kesalahan saat menghitung Severity Score"
        )

        return jsonify({
            "status": "error",
            "message": "Terjadi kesalahan pada proses Severity Score"
        }), 500

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
