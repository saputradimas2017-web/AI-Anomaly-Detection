
import os
import pandas as pd

# =====================================================
# 1. MEMBACA DATA
# =====================================================

df_hybrid = pd.read_csv(
    "outputs/hasil_hybrid_ai_testing_no_tvoc.csv"
)

df_severity = pd.read_csv(
    "notebooks/outputs/hasil_severity_scoring_4sensor.csv"
)

# =====================================================
# 2. VALIDASI DATA
# =====================================================

# Memastikan ID tidak duplikat
if df_hybrid["id_monitoring_udara"].duplicated().any():
    raise ValueError("ID duplikat ditemukan pada data Hybrid AI.")

if df_severity["id_monitoring_udara"].duplicated().any():
    raise ValueError("ID duplikat ditemukan pada data Severity.")

# Memastikan kolom Hybrid AI tersedia
kolom_wajib = [
    "id_monitoring_udara",
    "session_id",
    "waktu_tercatat",
    "hybrid_anomaly",
    "kategori_hybrid"
]

for kolom in kolom_wajib:
    if kolom not in df_hybrid.columns:
        raise ValueError(f"Kolom {kolom} tidak ditemukan.")

# =====================================================
# 3. MEMILIH DATA SEVERITY
# =====================================================

kolom_severity = [
    "id_monitoring_udara",
    "skor_severity_tanpa_barometer",
    "tingkat_severity_final"
]

df_severity_pilihan = df_severity[kolom_severity].copy()

# =====================================================
# 4. MENGGABUNGKAN DATA
# =====================================================

df_dashboard = df_hybrid.merge(
    df_severity_pilihan,
    on="id_monitoring_udara",
    how="left",
    validate="one_to_one"
)

# =====================================================
# 5. VALIDASI HASIL HYBRID AI
# =====================================================

# Memastikan boolean terbaca dengan benar
if df_dashboard["hybrid_anomaly"].dtype != bool:
    df_dashboard["hybrid_anomaly"] = (
        df_dashboard["hybrid_anomaly"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

if df_dashboard["hybrid_anomaly"].isna().any():
    raise ValueError("Terdapat nilai Hybrid AI yang tidak valid.")

# =====================================================
# 6. MENGATUR SEVERITY
# =====================================================

# Data normal mendapatkan Severity 0
mask_normal = ~df_dashboard["hybrid_anomaly"]

df_dashboard.loc[
    mask_normal, "tingkat_severity_final"
] = "Normal"

df_dashboard.loc[
    mask_normal, "skor_severity_tanpa_barometer"
] = 0

# Anomali wajib memiliki Severity Score
mask_anomali = df_dashboard["hybrid_anomaly"]

if df_dashboard.loc[
    mask_anomali, "skor_severity_tanpa_barometer"
].isna().any():
    raise ValueError(
        "Ada data anomali yang belum memiliki Severity Score."
    )

# =====================================================
# 7. MENYIMPAN DATA DASHBOARD
# =====================================================

os.makedirs("outputs", exist_ok=True)

df_dashboard.to_csv(
    "outputs/data_dashboard.csv",
    index=False
)

# =====================================================
# 8. HASIL VALIDASI
# =====================================================

print("DATA DASHBOARD BERHASIL DIPERBARUI")

print("\nTOTAL DATA:", len(df_dashboard))

print("\nJUMLAH SESI:")
print(df_dashboard["session_id"].nunique())

print("\nDISTRIBUSI HYBRID AI:")
print(
    df_dashboard["hybrid_anomaly"]
    .value_counts()
)

print("\nDISTRIBUSI SEVERITY:")
print(
    df_dashboard["tingkat_severity_final"]
    .value_counts()
)

print("\nTOTAL KEJADIAN ANOMALI:")
print(df_dashboard["hybrid_anomaly"].sum())

print("\nDUPLIKAT ID:")
print(df_dashboard["id_monitoring_udara"].duplicated().sum())

print("\nFILE TERSIMPAN:")
print("outputs/data_dashboard.csv")
