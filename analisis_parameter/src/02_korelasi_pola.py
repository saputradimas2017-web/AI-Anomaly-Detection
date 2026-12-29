import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Tuple
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def cari_sesi_terbaru(processed_dir: Path) -> Optional[int]:
    files = list(processed_dir.glob("sesi_*_lag.csv"))
    sesi_ids: List[int] = []
    for p in files:
        bagian = p.stem.replace("sesi_", "").replace("_lag", "")
        if bagian.isdigit():
            sesi_ids.append(int(bagian))
    return max(sesi_ids) if sesi_ids else None


def pastikan_file_sesi(
    session_arg: str,
    gap_minutes: float,
    session_mode: str = "window24h",
    session_hours: float = 24.0,
) -> Tuple[Path, int]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    mode = session_arg.strip().lower()
    base_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "01_prep_sesi_lag.py"),
        "--gap-minutes",
        str(gap_minutes),
        "--session-mode",
        session_mode,
        "--session-hours",
        str(session_hours),
    ]

    if mode == "latest":
        subprocess.run(base_cmd + ["--session", "latest"], check=True)
        sid = cari_sesi_terbaru(PROCESSED_DIR)
        if sid is None:
            raise FileNotFoundError("Tidak ada file sesi_*_lag.csv yang terbentuk.")
        return PROCESSED_DIR / f"sesi_{sid}_lag.csv", sid

    sid = int(session_arg)
    target_csv = PROCESSED_DIR / f"sesi_{sid}_lag.csv"
    if not target_csv.exists():
        subprocess.run(base_cmd + ["--session", str(sid)], check=True)
        if not target_csv.exists():
            sid_terbaru = cari_sesi_terbaru(PROCESSED_DIR)
            if sid_terbaru is None:
                raise FileNotFoundError(f"File {target_csv} tidak ditemukan.")
            sid = sid_terbaru
            target_csv = PROCESSED_DIR / f"sesi_{sid}_lag.csv"

    return target_csv, sid


def korelasi_pasangan_aman(
    df: pd.DataFrame, col_a: str, col_b: str, method: str = "spearman"
) -> Optional[float]:
    if col_a not in df.columns or col_b not in df.columns:
        return None
    pasangan = df[[col_a, col_b]].dropna()
    if len(pasangan) < 3:
        return None
    val = pasangan[col_a].corr(pasangan[col_b], method=method)
    if pd.isna(val):
        return None
    return round(float(val), 3)


def median_aman(df: pd.DataFrame, col: str) -> Optional[float]:
    if col not in df.columns or df[col].dropna().empty:
        return None
    return round(float(df[col].median()), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tahap 2: Korelasi & pola kebiasaan per sesi.")
    parser.add_argument(
        "--session",
        type=str,
        default="latest",
        help="ID sesi (contoh: 1, 10) atau 'latest' untuk siklus operasi paling baru.",
    )
    parser.add_argument(
        "--gap-minutes",
        type=float,
        default=180.0,
        help=(
            "Batas jeda waktu (menit) yang dianggap alat dimatikan untuk memulai sesi baru "
            "(default: 180 menit / 3 jam)."
        ),
    )
    parser.add_argument(
        "--session-mode",
        type=str,
        choices=["window24h", "calendar24h", "gap"],
        default="window24h",
        help="Mode pembagian sesi yang diteruskan ke tahap 01 (default: window24h).",
    )
    parser.add_argument(
        "--session-hours",
        type=float,
        default=24.0,
        help="Panjang maksimal 1 sesi dalam jam untuk mode 24h (default: 24.0).",
    )
    args = parser.parse_args()

    input_csv, selected_id = pastikan_file_sesi(
        args.session,
        args.gap_minutes,
        session_mode=args.session_mode,
        session_hours=args.session_hours,
    )
    output_json = PROCESSED_DIR / f"sesi_{selected_id}_pola.json"

    df_sesi = pd.read_csv(input_csv)
    df_sesi["waktu_tercatat"] = pd.to_datetime(df_sesi["waktu_tercatat"], errors="coerce")
    df_sesi = df_sesi.sort_values("waktu_tercatat").reset_index(drop=True)

    target_cols = [c for c in ["pm25", "pm10"] if c in df_sesi.columns]
    env_cols = [c for c in ["suhu", "kelembaban", "barometer", "tvoc"] if c in df_sesi.columns]
    lag_cols = [
        c for c in [
            "pm25_lag1", "pm25_lag5", "pm25_lag15", "pm25_lag30",
            "pm10_lag1", "pm10_lag5", "pm10_lag15", "pm10_lag30",
        ]
        if c in df_sesi.columns
    ]

    pearson_tbl = pd.DataFrame()
    spearman_tbl = pd.DataFrame()
    if len(df_sesi) >= 3 and target_cols and env_cols:
        pearson_tbl = df_sesi[target_cols + env_cols].corr(method="pearson").loc[target_cols, env_cols]
        spearman_tbl = df_sesi[target_cols + env_cols].corr(method="spearman").loc[target_cols, env_cols]

    lag_pearson = pd.DataFrame()
    if len(df_sesi) >= 3 and target_cols and lag_cols:
        lag_pearson = df_sesi[target_cols + lag_cols].corr(method="pearson").loc[target_cols, lag_cols]

    pola_kebiasaan: Dict[str, Optional[float]] = {
        "pm25_vs_pm10_spearman": korelasi_pasangan_aman(df_sesi, "pm25", "pm10", "spearman"),
        "suhu_vs_kelembaban_spearman": korelasi_pasangan_aman(df_sesi, "suhu", "kelembaban", "spearman"),
        "pm25_vs_lag1_spearman": korelasi_pasangan_aman(df_sesi, "pm25", "pm25_lag1", "spearman"),
        "pm25_median": median_aman(df_sesi, "pm25"),
        "pm10_median": median_aman(df_sesi, "pm10"),
        "suhu_median": median_aman(df_sesi, "suhu"),
        "kelembaban_median": median_aman(df_sesi, "kelembaban"),
    }

    print(f"=== [Tahap 3 & 4] Korelasi & Pola Kebiasaan Sesi {selected_id} ===")
    print(f"Mode sesi: {args.session_mode} ({args.session_hours:.1f} jam) | Gap: {args.gap_minutes:.0f} menit")
    print(f"Jumlah baris sesi: {len(df_sesi)}")
    if len(df_sesi) > 0:
        print(f"Rentang waktu: {df_sesi['waktu_tercatat'].min()} s.d. {df_sesi['waktu_tercatat'].max()}")

    if not pearson_tbl.empty:
        print("\nKorelasi Pearson:")
        print(pearson_tbl.round(3).to_string())
    else:
        print("\nKorelasi Pearson: data belum cukup (minimal 3 baris).")

    if not spearman_tbl.empty:
        print("\nKorelasi Spearman:")
        print(spearman_tbl.round(3).to_string())
    else:
        print("\nKorelasi Spearman: data belum cukup (minimal 3 baris).")

    if not lag_pearson.empty:
        print("\nKorelasi Time-Lag (Pearson):")
        print(lag_pearson.round(3).to_string())

    print("\nPola Kebiasaan Sesi:")
    for k, v in pola_kebiasaan.items():
        print(f"  - {k}: {v}")

    ringkasan_simpan = {
        "session_id": int(selected_id),
        "session_mode": args.session_mode,
        "session_hours": float(args.session_hours),
        "gap_minutes": float(args.gap_minutes),
        "jumlah_baris": int(len(df_sesi)),
        "waktu_mulai": str(df_sesi["waktu_tercatat"].min()) if len(df_sesi) > 0 else None,
        "waktu_akhir": str(df_sesi["waktu_tercatat"].max()) if len(df_sesi) > 0 else None,
        "pola_kebiasaan": pola_kebiasaan,
        "pearson": pearson_tbl.round(4).to_dict() if not pearson_tbl.empty else {},
        "spearman": spearman_tbl.round(4).to_dict() if not spearman_tbl.empty else {},
        "lag_pearson": lag_pearson.round(4).to_dict() if not lag_pearson.empty else {},
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(ringkasan_simpan, f, indent=2, ensure_ascii=False)

    print(f"\nRingkasan tersimpan ke: {output_json}")


if __name__ == "__main__":
    main()