from flask import Flask, request, jsonify
from datetime import datetime
import numpy as np

from sensor_history import buat_tabel, simpan_data, ambil_riwayat
from hybrid_detection import deteksi_hybrid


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


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
