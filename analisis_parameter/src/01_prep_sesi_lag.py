import argparse
import csv
from pathlib import Path
import pandas as pd

# Lokasi folder utama proyek: .../analisis_udara/ai_parameter
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_CSV = BASE_DIR / "data" / "raw" / "DATA SENSOR.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def baca_csv_aman(path_file: Path) -> pd.DataFrame:
    with open(path_file, "r", encoding="utf-8", errors="replace", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            delim = dialect.delimiter
        except csv.Error:
            delim = ";" if sample.count(";") > sample.count(",") else ","

        reader = csv.reader(f, delimiter=delim)
        header = next(reader, None)
        if not header:
            raise ValueError("File CSV kosong atau tidak memiliki header.")

        header = [str(col).strip().lower() for col in header]
        expected_len = len(header)

        rows = []
        skipped_lines = []
        for line_no, row in enumerate(reader, start=2):
            if len(row) == expected_len:
                rows.append(row)
            else:
                skipped_lines.append(line_no)

    if skipped_lines:
        print(
            f"Peringatan: {len(skipped_lines)} baris dilewati karena jumlah kolom tidak sesuai. "
            f"Contoh baris: {skipped_lines[:10]}"
        )

    return pd.DataFrame(rows, columns=header)


def bentuk_sesi_siklus_alat(
    df: pd.DataFrame,
    gap_minutes: float,
    session_mode: str = "window24h",
    session_hours: float = 24.0,
) -> pd.DataFrame:
    """
    Membentuk session_id berdasarkan:
    - gap        : siklus nyala -> mati (pecah jika jeda > gap_minutes)
    - window24h  : siklus nyala -> mati dengan batas jendela berjalan (default 24 jam)
    - calendar24h: blok 24 jam kalender, tetap pecah jika jeda > gap_minutes
    """
    out = df.sort_values("waktu_tercatat").reset_index(drop=True).copy()
    if out.empty:
        out["gap_minutes"] = pd.Series(dtype=float)
        out["session_id"] = pd.Series(dtype=int)
        return out

    out["gap_minutes"] = out["waktu_tercatat"].diff().dt.total_seconds() / 60.0
    mode = session_mode.strip().lower()

    if mode == "gap":
        out["session_id"] = (out["gap_minutes"].isna() | (out["gap_minutes"] > gap_minutes)).cumsum()
        return out

    if mode == "calendar24h":
        bucket_seconds = max(1.0, session_hours) * 3600.0
        bucket = (out["waktu_tercatat"].astype("int64") // 10**9) // int(bucket_seconds)
        new_session = (
            out["gap_minutes"].isna()
            | (out["gap_minutes"] > gap_minutes)
            | (pd.Series(bucket).diff().fillna(0) != 0)
        )
        out["session_id"] = new_session.cumsum().astype(int)
        return out

    # Default: window24h (jendela berjalan dari awal tiap sesi)
    max_delta = pd.Timedelta(hours=max(0.1, session_hours))
    session_ids: list[int] = []
    current_sid = 1
    session_start = out["waktu_tercatat"].iloc[0]

    for idx, ts in enumerate(out["waktu_tercatat"]):
        if idx == 0:
            session_ids.append(current_sid)
            continue

        gap_val = out["gap_minutes"].iloc[idx]
        gap_break = pd.isna(gap_val) or (gap_val > gap_minutes)
        duration_break = (ts - session_start) >= max_delta

        if gap_break or duration_break:
            current_sid += 1
            session_start = ts

        session_ids.append(current_sid)

    out["session_id"] = session_ids
    return out


def pilih_sesi(df: pd.DataFrame, session_arg: str) -> tuple[pd.DataFrame, int]:
    total_sesi = int(df["session_id"].nunique())
    sesi_counts = df["session_id"].value_counts()
    top_sesi = sesi_counts.head(5)

    print(f"\nTotal siklus sesi terbentuk: {total_sesi} sesi")
    print("Top 5 session_id berdasarkan jumlah baris:")
    print(top_sesi.to_string())

    mode = session_arg.strip().lower()
    if mode == "latest":
        latest_sid = int(df.sort_values("waktu_tercatat")["session_id"].iloc[-1])
        sesi_df = df[df["session_id"] == latest_sid].copy()
        print(f"\nMode 'latest': otomatis memilih session_id={latest_sid}.")
        return sesi_df, latest_sid

    target_session = int(session_arg)
    sesi_df = df[df["session_id"] == target_session].copy()
    if len(sesi_df) == 0:
        fallback_session = int(sesi_counts.index[0]) if len(sesi_counts) > 0 else 1
        print(
            f"\nCatatan: session_id={target_session} tidak ditemukan/kosong, "
            f"otomatis memakai session_id={fallback_session}."
        )
        sesi_df = df[df["session_id"] == fallback_session].copy()
        return sesi_df, fallback_session

    return sesi_df, target_session


def buat_fitur_lag(sesi_df: pd.DataFrame, num_cols: list[str], lag_steps: list[int]) -> pd.DataFrame:
    out = sesi_df.sort_values("waktu_tercatat").reset_index(drop=True).copy()
    for col in num_cols:
        if col in out.columns:
            for step in lag_steps:
                out[f"{col}_lag{step}"] = out[col].shift(step)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tahap 1: Siapkan sesi siklus operasi alat (nyala -> mati / 24 jam) dan fitur time-lag."
    )
    parser.add_argument(
        "--session",
        type=str,
        default="latest",
        help="ID sesi (contoh: 1, 10, atau 'latest' untuk siklus operasi paling baru).",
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
        help="Mode pembagian sesi: window24h (default), calendar24h, atau gap.",
    )
    parser.add_argument(
        "--session-hours",
        type=float,
        default=24.0,
        help="Panjang maksimal 1 sesi dalam jam untuk mode window24h/calendar24h (default: 24.0).",
    )
    args = parser.parse_args()

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"File input tidak ditemukan: {INPUT_CSV}")

    df = baca_csv_aman(INPUT_CSV)
    print("Kolom terbaca:", list(df.columns))
    print("Total baris valid terbaca:", len(df))

    df["waktu_tercatat"] = pd.to_datetime(df["waktu_tercatat"], format="mixed", errors="coerce")

    num_cols = ["suhu", "kelembaban", "pm10", "pm25", "barometer", "tvoc"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["waktu_tercatat", "pm25", "pm10", "suhu", "kelembaban", "barometer"])
    df = bentuk_sesi_siklus_alat(
        df,
        gap_minutes=args.gap_minutes,
        session_mode=args.session_mode,
        session_hours=args.session_hours,
    )

    sesi_df, selected_id = pilih_sesi(df, args.session)

    lag_steps = [1, 5, 15, 30]
    sesi_df = buat_fitur_lag(sesi_df, num_cols, lag_steps)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = PROCESSED_DIR / f"sesi_{selected_id}_lag.csv"
    sesi_df.to_csv(output_csv, index=False)

    jumlah_baris = len(sesi_df)
    lag_tersedia = [step for step in lag_steps if jumlah_baris > step]

    print(
        f"\nMode sesi: {args.session_mode} | Batas alat mati: {args.gap_minutes:.0f} menit "
        f"| Durasi maks sesi: {args.session_hours:.1f} jam"
    )
    print("session_id terpilih:", selected_id)
    print("Jumlah baris sesi:", jumlah_baris)
    if jumlah_baris > 0:
        waktu_mulai = sesi_df["waktu_tercatat"].min()
        waktu_selesai = sesi_df["waktu_tercatat"].max()
        durasi_jam = (waktu_selesai - waktu_mulai).total_seconds() / 3600.0
        jeda_internal_maks = sesi_df["gap_minutes"].iloc[1:].max() if jumlah_baris > 1 else 0.0
        print(f"Rentang waktu: {waktu_mulai} s.d. {waktu_selesai} (durasi {durasi_jam:.2f} jam)")
        print(f"Jeda internal terpanjang dalam sesi ini: {jeda_internal_maks:.1f} menit")
    print("Total fitur lag terbentuk:", len([c for c in sesi_df.columns if "_lag" in c]))
    print("Langkah lag dengan data memadai:", lag_tersedia)
    print("File tersimpan di:", output_csv)


if __name__ == "__main__":
    main()