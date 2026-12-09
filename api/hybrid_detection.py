
from feature_engineering import buat_fitur
from rule_based import deteksi_rule_based
from hybrid_ai import prediksi_ai


def deteksi_hybrid(riwayat):
    """
    Menggabungkan Rule-Based dan Isolation Forest.
    Status akhir hanya Normal atau Hybrid AI.
    """

    # 1. Feature Engineering
    fitur = buat_fitur(riwayat)

    # 2. Rule-Based Detection
    hasil_rule = deteksi_rule_based(fitur)

    # 3. Isolation Forest
    hasil_ai = prediksi_ai(fitur)

    # 4. Penggabungan hasil deteksi
    hybrid_anomaly = bool(
        hasil_rule["rule_based_anomaly"]
        or hasil_ai["ai_anomaly"]
    )

    # 5. Menentukan keterangan anomali
    jenis_anomali = []

    if hasil_rule["kandidat_spike"]:
        jenis_anomali.append("Spike")

    if hasil_rule["stuck_value"]:
        jenis_anomali.append("Stuck")

    if hasil_rule["unusual_value"]:
        jenis_anomali.append("Unusual")

    if hasil_ai["ai_anomaly"] and not jenis_anomali:
        jenis_anomali.append("AI Anomaly")

    # 6. Status akhir
    status = "Hybrid AI" if hybrid_anomaly else "Normal"

    return {
        "status": status,
        "hybrid_anomaly": hybrid_anomaly,
        "keterangan_anomali": jenis_anomali,
        "hasil_rule_based": hasil_rule,
        "hasil_ai": hasil_ai
    }
