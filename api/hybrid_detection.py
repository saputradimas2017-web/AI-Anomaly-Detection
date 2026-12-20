
import pandas as pd

from feature_engineering import (
    buat_fitur,
    buat_semua_fitur
)

from rule_based import (
    deteksi_rule_based,
    deteksi_rule_based_semua
)

from hybrid_ai import (
    prediksi_ai,
    prediksi_ai_semua
)

def deteksi_hybrid(riwayat):
    """
    Menggabungkan Rule-Based dan Isolation Forest
    untuk satu data sensor terbaru.
    """

    fitur = buat_fitur(riwayat)

    hasil_rule = deteksi_rule_based(fitur)
    hasil_ai = prediksi_ai(fitur)

    hybrid_anomaly = bool(
        hasil_rule["rule_based_anomaly"]
        or hasil_ai["ai_anomaly"]
    )

    jenis_anomali = []

    if hasil_rule["kandidat_spike"]:
        jenis_anomali.append("Spike")

    if hasil_rule["stuck_value"]:
        jenis_anomali.append("Stuck")

    if hasil_rule["unusual_value"]:
        jenis_anomali.append("Unusual")

    if hasil_ai["ai_anomaly"] and not jenis_anomali:
        jenis_anomali.append("AI Anomaly")

    status = "Hybrid AI" if hybrid_anomaly else "Normal"

    return {
        "status": status,
        "hybrid_anomaly": hybrid_anomaly,
        "keterangan_anomali": jenis_anomali,
        "hasil_rule_based": hasil_rule,
        "hasil_ai": hasil_ai
    }


def deteksi_hybrid_semua(riwayat):
    """
    Menggabungkan Rule-Based dan Isolation Forest
    untuk seluruh riwayat sensor.
    """

    fitur = buat_semua_fitur(riwayat)

    hasil_rule = deteksi_rule_based_semua(fitur)
    hasil_ai = prediksi_ai_semua(fitur)

    hasil = pd.DataFrame(index=fitur.index)

    # Kolom Rule-Based yang dibutuhkan Severity Score
    hasil["kandidat_spike"] = (
        hasil_rule["kandidat_spike"]
    )

    hasil["stuck_value"] = (
        hasil_rule["stuck_value"]
    )

    hasil["unusual_value"] = (
        hasil_rule["unusual_value"]
    )

    hasil["rule_based_anomaly"] = (
        hasil_rule["rule_based_anomaly"]
    )

    # Hasil Isolation Forest
    hasil["ai_anomaly"] = hasil_ai["ai_anomaly"]
    hasil["prediksi_if"] = hasil_ai["prediksi_if"]
    hasil["skor_if"] = hasil_ai["skor_if"]

    # Hasil Hybrid AI
    hasil["hybrid_anomaly"] = (
        hasil["rule_based_anomaly"]
        | hasil["ai_anomaly"]
    )

    hasil["status"] = hasil["hybrid_anomaly"].map({
        True: "Hybrid AI",
        False: "Normal"
    })

    # Keterangan jenis anomali
    keterangan = []

    for index in fitur.index:
        jenis = []

        if hasil_rule.loc[index, "kandidat_spike"]:
            jenis.append("Spike")

        if hasil_rule.loc[index, "stuck_value"]:
            jenis.append("Stuck")

        if hasil_rule.loc[index, "unusual_value"]:
            jenis.append("Unusual")

        if hasil_ai.loc[index, "ai_anomaly"] and not jenis:
            jenis.append("AI Anomaly")

        keterangan.append(", ".join(jenis))

    hasil["keterangan_anomali"] = keterangan

    return hasil
