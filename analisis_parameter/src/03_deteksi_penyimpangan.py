import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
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


def cari_skrip_tahap(prefix: str) -> Optional[Path]:
    matches = sorted(SCRIPTS_DIR.glob(f"{prefix}*.py"))
    return matches[0] if matches else None


def siapkan_input_sesi(
    session_arg: str,
    gap_minutes: float,
    session_mode: str = "window24h",
    session_hours: float = 24.0,
) -> Tuple[Path, Path, int]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    mode = session_arg.strip().lower()
    base_args = [
        "--gap-minutes",
        str(gap_minutes),
        "--session-mode",
        session_mode,
        "--session-hours",
        str(session_hours),
    ]

    if mode == "latest":
        skrip_1 = cari_skrip_tahap("01_")
        if skrip_1 is not None:
            subprocess.run(
                [sys.executable, str(skrip_1), "--session", "latest"] + base_args,
                check=True,
            )
        sid = cari_sesi_terbaru(PROCESSED_DIR)
        if sid is None:
            raise FileNotFoundError("Tidak ada file sesi_*_lag.csv yang ditemukan.")
    else:
        sid = int(session_arg)
        lag_csv = PROCESSED_DIR / f"sesi_{sid}_lag.csv"
        if not lag_csv.exists():
            skrip_1 = cari_skrip_tahap("01_")
            if skrip_1 is not None:
                subprocess.run(
                    [sys.executable, str(skrip_1), "--session", str(sid)] + base_args,
                    check=True,
                )
            if not lag_csv.exists():
                sid_terbaru = cari_sesi_terbaru(PROCESSED_DIR)
                if sid_terbaru is None:
                    raise FileNotFoundError(f"File {lag_csv} tidak ditemukan.")
                sid = sid_terbaru

    lag_csv = PROCESSED_DIR / f"sesi_{sid}_lag.csv"
    pola_json = PROCESSED_DIR / f"sesi_{sid}_pola.json"

    if not pola_json.exists():
        skrip_2 = cari_skrip_tahap("02_")
        if skrip_2 is not None:
            subprocess.run(
                [sys.executable, str(skrip_2), "--session", str(sid)] + base_args,
                check=True,
            )

    return lag_csv, pola_json, sid


def ambil_r_suhu_pm25(pola: Dict[str, Any]) -> float:
    pearson_section = pola.get("pearson")
    if isinstance(pearson_section, dict):
        pm25_dict = pearson_section.get("pm25")
        if isinstance(pm25_dict, dict):
            val = pm25_dict.get("suhu")
            if val is not None:
                try:
                    return float(val)
                except (ValueError, TypeError):
                    pass
    return -0.6


def main() -> None:
    parser = argparse.ArgumentParser(description="Tahap 5-7: Deteksi penyimpangan per sesi.")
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
        help="Mode pembagian sesi yang diteruskan ke tahap 01 & 02 (default: window24h).",
    )
    parser.add_argument(
        "--session-hours",
        type=float,
        default=24.0,
        help="Panjang maksimal 1 sesi dalam jam untuk mode 24h (default: 24.0).",
    )
    args = parser.parse_args()

    input_csv, pola_json, selected_id = siapkan_input_sesi(
        args.session,
        args.gap_minutes,
        session_mode=args.session_mode,
        session_hours=args.session_hours,
    )
    out_csv = PROCESSED_DIR / f"sesi_{selected_id}_penyimpangan.csv"
    out_json = PROCESSED_DIR / f"sesi_{selected_id}_penyimpangan.json"

    df = pd.read_csv(input_csv)
    df["waktu_tercatat"] = pd.to_datetime(df["waktu_tercatat"], errors="coerce")
    df = df.dropna(subset=["waktu_tercatat"]).sort_values("waktu_tercatat").reset_index(drop=True)

    pola: Dict[str, Any] = {}
    if pola_json.exists():
        with open(pola_json, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                pola = loaded

    if len(df) == 0:
        df["is_menyimpang"] = pd.Series(dtype=bool)
        df["jenis_penyimpangan"] = pd.Series(dtype=str)
        rentang_list: List[Dict[str, Any]] = []
    else:
        for col in ["pm25", "pm10", "suhu", "kelembaban", "barometer"]:
            if col in df.columns:
                med = df[col].median()
                q75, q25 = df[col].quantile(0.75), df[col].quantile(0.25)
                iqr_val = float(q75 - q25) if pd.notna(q75 - q25) else 0.0
                iqr = max(iqr_val, 1e-6)
                df[f"{col}_rob_z"] = (df[col] - med) / (0.7413 * iqr)
            else:
                df[f"{col}_rob_z"] = 0.0

        df["pm25_step1"] = df["pm25"].diff().abs().fillna(0.0) if "pm25" in df.columns else 0.0
        df["pm10_step1"] = df["pm10"].diff().abs().fillna(0.0) if "pm10" in df.columns else 0.0
        df["suhu_step1"] = df["suhu"].diff().abs().fillna(0.0) if "suhu" in df.columns else 0.0
        df["rh_step1"] = df["kelembaban"].diff().abs().fillna(0.0) if "kelembaban" in df.columns else 0.0

        ambang_pm25 = max(2.5, float(df["pm25_rob_z"].quantile(0.95)))
        ambang_pm10 = max(2.5, float(df["pm10_rob_z"].quantile(0.95)))
        ambang_step25 = max(3.0, float(df["pm25_step1"].quantile(0.97)))
        suhu_step_q75 = float(df["suhu_step1"].quantile(0.75))

        kondisi_lonjakan = (df["pm25_rob_z"] >= ambang_pm25) | (df["pm10_rob_z"] >= ambang_pm10)
        kondisi_cepat_vs_lingkungan = (df["pm25_step1"] >= ambang_step25) & (df["suhu_step1"] < suhu_step_q75)

        r_suhu_pm25 = ambil_r_suhu_pm25(pola)
        kondisi_arah_berbeda = (
            (r_suhu_pm25 < -0.3)
            & (df["pm25_rob_z"] >= 1.8)
            & (df["suhu_rob_z"] >= 1.0)
        )

        df["is_menyimpang"] = kondisi_lonjakan | kondisi_cepat_vs_lingkungan | kondisi_arah_berbeda

        def label_kasus(row: pd.Series) -> str:
            alasan: List[str] = []
            if row["pm25_rob_z"] >= ambang_pm25 or row["pm10_rob_z"] >= ambang_pm10:
                alasan.append("lonjakan_partikulat_di_luar_kebiasaan_sesi")
            if row["pm25_step1"] >= ambang_step25 and row["suhu_step1"] < suhu_step_q75:
                alasan.append("kenaikan_partikulat_lebih_cepat_dari_perubahan_sekitar")
            if (r_suhu_pm25 < -0.3) and (row["pm25_rob_z"] >= 1.8) and (row["suhu_rob_z"] >= 1.0):
                alasan.append("partikulat_tinggi_saat_suhu_tinggi_keluar_arah_sesi")
            return " + ".join(alasan) if alasan else "normal_mengikuti_pola"

        df["jenis_penyimpangan"] = df.apply(label_kasus, axis=1)

        menyimpang_df = df[df["is_menyimpang"]].copy()
        rentang_list = []

        if len(menyimpang_df) > 0:
            gap_dt = menyimpang_df["waktu_tercatat"].diff().dt.total_seconds() / 60.0
            menyimpang_df["event_id"] = (gap_dt.isna() | (gap_dt > 5)).cumsum()

            for eid, grp in menyimpang_df.groupby("event_id"):
                idx_max = grp["pm25"].idxmax()
                puncak_row = df.loc[idx_max]
                mode_series = grp["jenis_penyimpangan"].mode()
                jenis_dominan = mode_series.iloc[0] if not mode_series.empty else "penyimpangan"

                rentang_list.append({
                    "event_id": int(eid),
                    "mulai": str(grp["waktu_tercatat"].min()),
                    "selesai": str(grp["waktu_tercatat"].max()),
                    "jumlah_titik": int(len(grp)),
                    "pm25_puncak": round(float(grp["pm25"].max()), 2),
                    "pm10_puncak": round(float(grp["pm10"].max()), 2),
                    "suhu_saat_puncak": round(float(puncak_row["suhu"]), 2) if pd.notna(puncak_row["suhu"]) else None,
                    "kelembaban_saat_puncak": round(float(puncak_row["kelembaban"]), 2) if pd.notna(puncak_row["kelembaban"]) else None,
                    "barometer_saat_puncak": round(float(puncak_row["barometer"]), 2) if pd.notna(puncak_row["barometer"]) else None,
                    "jenis_penyimpangan": jenis_dominan,
                })

    rentang_df = pd.DataFrame(rentang_list)

    print(f"=== [Tahap 5-7] Deteksi Penyimpangan Sesi {selected_id} ===")
    print(f"Mode sesi: {args.session_mode} ({args.session_hours:.1f} jam) | Gap: {args.gap_minutes:.0f} menit")
    print(f"Total titik observasi      : {len(df)}")
    print(f"Total titik menyimpang     : {int(df['is_menyimpang'].sum()) if len(df) > 0 else 0}")
    print(f"Total rentang penyimpangan : {len(rentang_df)}")

    if len(rentang_df) > 0:
        print("\nTop 10 Rentang Penyimpangan (berdasarkan PM2.5 puncak):")
        print(rentang_df.sort_values("pm25_puncak", ascending=False).head(10).to_string(index=False))
    else:
        print("\nTidak ada rentang penyimpangan signifikan; kondisi cenderung mengikuti ritme sesi.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    sid_simpan = selected_id
    if len(df) > 0 and "session_id" in df.columns and df["session_id"].notna().any():
        try:
            sid_simpan = int(df["session_id"].iloc[0])
        except (ValueError, TypeError):
            sid_simpan = selected_id

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "session_id": sid_simpan,
                "session_mode": args.session_mode,
                "session_hours": float(args.session_hours),
                "gap_minutes": float(args.gap_minutes),
                "total_titik": int(len(df)),
                "total_titik_menyimpang": int(df["is_menyimpang"].sum()) if len(df) > 0 else 0,
                "total_rentang": int(len(rentang_df)),
                "rentang_penyimpangan": rentang_list,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nTersimpan ke: {out_csv} dan {out_json}")


if __name__ == "__main__":
    main()