import argparse
import html
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "output"


def daftar_semua_sesi(processed_dir: Path) -> List[int]:
    patterns = (
        "sesi_*_penyimpangan.csv",
        "sesi_*_pola.json",
        "sesi_*_lag.csv",
    )
    ids = set()
    for pat in patterns:
        for p in processed_dir.glob(pat):
            m = re.match(r"sesi_(\d+)_", p.stem)
            if m:
                ids.add(int(m.group(1)))
    return sorted(ids)


def cari_sesi_terbaru(processed_dir: Path) -> Optional[int]:
    ids = daftar_semua_sesi(processed_dir)
    return max(ids) if ids else None


def cari_skrip_tahap(prefix: str) -> Optional[Path]:
    matches = sorted(SCRIPTS_DIR.glob(f"{prefix}*.py"))
    return matches[0] if matches else None


def siapkan_file_visual_narasi(
    session_arg: str,
    gap_minutes: float,
    session_mode: str = "window24h",
    session_hours: float = 24.0,
    strict: bool = False,
) -> Tuple[Path, Path, Path, int]:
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
        skrip_3 = cari_skrip_tahap("03_")
        if skrip_3 is not None:
            subprocess.run([sys.executable, str(skrip_3), "--session", "latest"] + base_args, check=True)
        sid = cari_sesi_terbaru(PROCESSED_DIR)
        if sid is None:
            raise FileNotFoundError("Tidak ada data sesi yang siap divisualisasikan.")
    else:
        sid = int(session_arg)
        peny_csv = PROCESSED_DIR / f"sesi_{sid}_penyimpangan.csv"
        if not peny_csv.exists():
            skrip_3 = cari_skrip_tahap("03_")
            if skrip_3 is not None:
                subprocess.run([sys.executable, str(skrip_3), "--session", str(sid)] + base_args, check=False)
        if not peny_csv.exists():
            if strict:
                raise FileNotFoundError(f"Sesi {sid}: {peny_csv} tidak ditemukan (tidak di-fallback).")
            sid_terbaru = cari_sesi_terbaru(PROCESSED_DIR)
            if sid_terbaru is None:
                raise FileNotFoundError(f"File {peny_csv} tidak ditemukan.")
            print(f"[WARN] Sesi {sid} tidak ada, fallback ke sesi {sid_terbaru}.")
            sid = sid_terbaru

    peny_csv = PROCESSED_DIR / f"sesi_{sid}_penyimpangan.csv"
    peny_json = PROCESSED_DIR / f"sesi_{sid}_penyimpangan.json"
    pola_json = PROCESSED_DIR / f"sesi_{sid}_pola.json"
    return peny_csv, peny_json, pola_json, sid


def format_nilai(val: Any, default: str = "n/a") -> str:
    if val is None or val == "":
        return default
    if isinstance(val, float):
        return f"{val:.3f}"
    return str(val)


def buat_html_interaktif(
    out_html: Path,
    sid: int,
    df: pd.DataFrame,
    rentang_list: List[Dict[str, Any]],
    narasi_text: str,
    session_hours: float,
) -> None:
    labels = df["waktu_tercatat"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist() if len(df) > 0 else []

    def col_series(name: str) -> List[Optional[float]]:
        if len(df) == 0 or name not in df.columns:
            return []
        return [None if pd.isna(v) else float(v) for v in df[name]]

    series = {
        "pm25": col_series("pm25"),
        "pm10": col_series("pm10"),
        "suhu": col_series("suhu"),
        "kelembaban": col_series("kelembaban"),
        "barometer": col_series("barometer"),
    }

    shading_boxes = []
    for r in rentang_list:
        t0 = pd.to_datetime(r.get("mulai"), errors="coerce")
        t1 = pd.to_datetime(r.get("selesai"), errors="coerce")
        if pd.notna(t0) and pd.notna(t1):
            shading_boxes.append({
                "mulai": t0.strftime("%Y-%m-%d %H:%M:%S"),
                "selesai": t1.strftime("%Y-%m-%d %H:%M:%S"),
                "event_id": r.get("event_id"),
                "pm25_puncak": r.get("pm25_puncak"),
            })

    safe_narasi = html.escape(narasi_text)
    content = f"""<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Sesi {sid} — Grafik Korelasi Interaktif</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-zoom@2.0.1/dist/chartjs-plugin-zoom.min.js"></script>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #f8fafc; color: #0f172a; }}
    .head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }}
    .toolbar {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    button {{ padding: 6px 12px; border: 1px solid #cbd5e1; background: #fff; border-radius: 6px; cursor: pointer; font-size: 13px; }}
    button:hover {{ background: #f1f5f9; }}
    .card {{ background: #fff; padding: 16px; border-radius: 10px; border: 1px solid #e2e8f0; margin-bottom: 14px; }}
    .hint {{ font-size: 12px; color: #475569; margin-top: 8px; }}
    pre {{ margin: 0; white-space: pre-wrap; font-size: 13px; line-height: 1.45; }}
    .events {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }}
    .badge {{ background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; padding: 4px 8px; border-radius: 6px; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="head">
    <div>
      <h2 style="margin:0;">Sesi {sid} — Analisis Korelasi & Penyimpangan (n={len(df)} titik)</h2>
      <div class="hint">Drag horizontal untuk geser (pan) • Scroll/pinch untuk zoom • Klik legenda untuk sembunyikan parameter</div>
    </div>
    <div class="toolbar">
      <button onclick="chart.resetZoom()">Reset Zoom</button>
      <button onclick="zoomWindow({session_hours})">Fokus {int(session_hours)} Jam</button>
    </div>
  </div>

  <div class="card">
    <canvas id="chartCanvas" height="115"></canvas>
    <div class="events" id="eventBadges"></div>
  </div>

  <div class="card">
    <h3 style="margin-top:0;">Ringkasan & Narasi Insight</h3>
    <pre>{safe_narasi}</pre>
  </div>

  <script>
    const labels = {json.dumps(labels)};
    const s = {json.dumps(series)};
    const boxes = {json.dumps(shading_boxes)};

    const shadingPlugin = {{
      id: 'shadingPlugin',
      beforeDatasetsDraw(chart) {{
        const {{ ctx, chartArea, scales }} = chart;
        if (!chartArea || !scales.x) return;
        ctx.save();
        for (const b of boxes) {{
          const x0 = scales.x.getPixelForValue(b.mulai);
          const x1 = scales.x.getPixelForValue(b.selesai);
          if (Number.isFinite(x0) && Number.isFinite(x1)) {{
            ctx.fillStyle = 'rgba(254, 202, 202, 0.40)';
            const left = Math.max(chartArea.left, Math.min(x0, x1));
            const width = Math.min(chartArea.right, Math.max(x0, x1)) - left;
            if (width > 0) {{
              ctx.fillRect(left, chartArea.top, width, chartArea.bottom - chartArea.top);
            }}
          }}
        }}
        ctx.restore();
      }}
    }};

    const chart = new Chart(document.getElementById('chartCanvas'), {{
      type: 'line',
      data: {{
        labels,
        datasets: [
          {{ label: 'PM2.5 (µg/m³)', data: s.pm25, yAxisID: 'yPm', borderColor: '#dc2626', borderWidth: 1.8, pointRadius: 0, tension: 0.15 }},
          {{ label: 'PM10 (µg/m³)', data: s.pm10, yAxisID: 'yPm', borderColor: '#ea580c', borderWidth: 1.4, pointRadius: 0, tension: 0.15 }},
          {{ label: 'Suhu (°C)', data: s.suhu, yAxisID: 'yEnv', borderColor: '#d97706', borderWidth: 1.4, borderDash: [5, 4], pointRadius: 0 }},
          {{ label: 'Kelembaban (%RH)', data: s.kelembaban, yAxisID: 'yEnv', borderColor: '#0284c7', borderWidth: 1.4, borderDash: [2, 3], pointRadius: 0 }},
          {{ label: 'Barometer', data: s.barometer, yAxisID: 'yBaro', borderColor: '#4f46e5', borderWidth: 1.3, pointRadius: 0 }}
        ]
      }},
      options: {{
        animation: false,
        interaction: {{ mode: 'index', intersect: false }},
        plugins: {{
          zoom: {{
            pan: {{ enabled: true, mode: 'x' }},
            zoom: {{ wheel: {{ enabled: true }}, pinch: {{ enabled: true }}, mode: 'x' }}
          }}
        }},
        scales: {{
          yPm: {{ type: 'linear', position: 'left', title: {{ display: true, text: 'PM (µg/m³)' }} }},
          yEnv: {{ type: 'linear', position: 'right', grid: {{ drawOnChartArea: false }}, title: {{ display: true, text: '°C / %RH' }} }},
          yBaro: {{ type: 'linear', position: 'right', display: false, grid: {{ drawOnChartArea: false }} }}
        }}
      }},
      plugins: [shadingPlugin]
    }});

    function zoomWindow(hours) {{
      if (!labels.length) return;
      const startIdx = 0;
      const t0 = new Date(labels[0].replace(' ', 'T')).getTime();
      const targetEnd = t0 + hours * 3600 * 1000;
      let endIdx = labels.length - 1;
      for (let i = 0; i < labels.length; i++) {{
        const ti = new Date(labels[i].replace(' ', 'T')).getTime();
        if (ti >= targetEnd) {{ endIdx = i; break; }}
      }}
      chart.zoomScale('x', {{ min: labels[startIdx], max: labels[endIdx] }});
    }}

    const badgeWrap = document.getElementById('eventBadges');
    for (const b of boxes.slice(0, 8)) {{
      const el = document.createElement('span');
      el.className = 'badge';
      el.textContent = `Event #${{b.event_id ?? '-'}}: ${{b.mulai}} s.d. ${{b.selesai}} (PM2.5 puncak: ${{b.pm25_puncak ?? '-'}})`;
      badgeWrap.appendChild(el);
    }}
  </script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(content, encoding="utf-8")


def proses_satu_sesi(args: argparse.Namespace, session_arg: str) -> None:
    peny_csv, peny_json, pola_json, selected_id = siapkan_file_visual_narasi(
        session_arg,
        args.gap_minutes,
        session_mode=args.session_mode,
        session_hours=args.session_hours,
        strict=args.strict,
    )
    out_png = OUTPUT_DIR / f"sesi_{selected_id}_grafik_korelasi.png"
    out_txt = OUTPUT_DIR / f"sesi_{selected_id}_narasi_insight.txt"
    out_html = OUTPUT_DIR / f"sesi_{selected_id}_grafik_korelasi.html"

    df = pd.read_csv(peny_csv)
    df["waktu_tercatat"] = pd.to_datetime(df["waktu_tercatat"], errors="coerce")
    df = df.dropna(subset=["waktu_tercatat"]).sort_values("waktu_tercatat").reset_index(drop=True)

    sid_tampil = selected_id
    if len(df) > 0 and "session_id" in df.columns and df["session_id"].notna().any():
        try:
            sid_tampil = int(df["session_id"].iloc[0])
        except (ValueError, TypeError):
            sid_tampil = selected_id

    pola_data: Dict[str, Any] = {}
    if pola_json.exists():
        loaded_pola = json.loads(pola_json.read_text(encoding="utf-8"))
        if isinstance(loaded_pola, dict):
            pola_data = loaded_pola

    rentang_list: List[Dict[str, Any]] = []
    if peny_json.exists():
        loaded_peny = json.loads(peny_json.read_text(encoding="utf-8"))
        if isinstance(loaded_peny, dict) and isinstance(loaded_peny.get("rentang_penyimpangan"), list):
            rentang_list = loaded_peny["rentang_penyimpangan"]

    rata_pm25 = float(df["pm25"].mean()) if len(df) > 0 and "pm25" in df.columns else 0.0
    maks_suhu = float(df["suhu"].max()) if len(df) > 0 and "suhu" in df.columns else 0.0
    maks_rh = float(df["kelembaban"].max()) if len(df) > 0 and "kelembaban" in df.columns else 0.0
    rata_baro = float(df["barometer"].mean()) if len(df) > 0 and "barometer" in df.columns else 0.0

    fig, ax1 = plt.subplots(figsize=(15, 7.5))
    fig.patch.set_facecolor("#F8FAFC")
    ax1.set_facecolor("#FFFFFF")

    t_start = df["waktu_tercatat"].min() if len(df) > 0 else None
    t_end = df["waktu_tercatat"].max() if len(df) > 0 else None
    durasi_jam = ((t_end - t_start).total_seconds() / 3600.0) if (t_start is not None and t_end is not None) else 0.0

    fig.suptitle(
        f"Analisis Korelasi & Penyimpangan Multi-Parameter — Sesi {sid_tampil} (n={len(df)} titik, durasi {durasi_jam:.1f} jam)\n"
        f"Rata-rata PM2.5: {rata_pm25:.1f} µg/m³  |  Suhu Maks: {maks_suhu:.1f} °C  |  "
        f"Kelembaban Maks: {maks_rh:.0f}% RH  |  Barometer Rata-rata: {rata_baro:.1f}",
        fontsize=11,
        fontweight="bold",
        y=0.97,
    )

    if len(df) > 0:
        if "pm25" in df.columns:
            ax1.plot(df["waktu_tercatat"], df["pm25"], color="#DC2626", lw=1.6, label="PM2.5 (µg/m³)")
        if "pm10" in df.columns:
            ax1.plot(df["waktu_tercatat"], df["pm10"], color="#EA580C", lw=1.2, alpha=0.85, label="PM10 (µg/m³)")
        ax1.set_xlim(t_start, max(t_end, t_start + pd.Timedelta(minutes=5)))
        ax1.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=10))

    ax1.axhline(55.0, color="#DC2626", lw=1.0, ls=":", alpha=0.7, label="Acuan PM2.5 24j (55 µg/m³)")
    ax1.axhline(75.0, color="#EA580C", lw=1.0, ls=":", alpha=0.7, label="Acuan PM10 24j (75 µg/m³)")
    ax1.set_ylabel("Konsentrasi Partikulat (µg/m³)", color="#991B1B", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#991B1B")
    ax1.set_xlabel("Waktu Tercatat (Rentang Penuh Sesi)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %H:%M"))
    ax1.grid(alpha=0.25)

    ax_rh = ax1.twinx()
    if len(df) > 0:
        if "suhu" in df.columns:
            ax_rh.plot(df["waktu_tercatat"], df["suhu"], color="#D97706", lw=1.3, ls="--", alpha=0.9, label="Suhu (°C)")
        if "kelembaban" in df.columns:
            ax_rh.plot(df["waktu_tercatat"], df["kelembaban"], color="#0284C7", lw=1.2, ls="-.", alpha=0.85, label="Kelembaban (%RH)")
    ax_rh.set_ylabel("Suhu (°C) / Kelembaban (%RH)", color="#0F172A", fontweight="bold")

    ax_baro = ax1.twinx()
    ax_baro.spines["right"].set_position(("axes", 1.08))
    if len(df) > 0 and "barometer" in df.columns:
        ax_baro.plot(df["waktu_tercatat"], df["barometer"], color="#4F46E5", lw=1.2, alpha=0.75, label="Barometer")
    ax_baro.set_ylabel("Barometer", color="#4F46E5", fontweight="bold")
    ax_baro.tick_params(axis="y", labelcolor="#4F46E5")

    arsir_pertama = True
    for r in rentang_list:
        t0 = pd.to_datetime(r.get("mulai"), errors="coerce")
        t1 = pd.to_datetime(r.get("selesai"), errors="coerce")
        if pd.notna(t0) and pd.notna(t1):
            ax1.axvspan(t0, t1, color="#FEE2E2", alpha=0.5, label="Rentang Penyimpangan" if arsir_pertama else "_nolegend_")
            arsir_pertama = False

    handles, labels = ax1.get_legend_handles_labels()
    h2, l2 = ax_rh.get_legend_handles_labels()
    h3, l3 = ax_baro.get_legend_handles_labels()
    if handles or h2 or h3:
        ax1.legend(handles + h2 + h3, labels + l2 + l3, loc="upper left", ncol=3, frameon=True, fontsize=8.5)

    top_events = sorted(rentang_list, key=lambda x: x.get("pm25_puncak", 0), reverse=True)[:3]
    for idx, r in enumerate(top_events):
        t_peak = pd.to_datetime(r.get("selesai"), errors="coerce")
        if pd.notna(t_peak) and "pm25_puncak" in r:
            ax1.annotate(
                f"#{r.get('event_id')}: PM2.5 {r.get('pm25_puncak')} | PM10 {r.get('pm10_puncak')}\n"
                f"T {r.get('suhu_saat_puncak')}°C, RH {r.get('kelembaban_saat_puncak')}%",
                xy=(t_peak, r.get("pm25_puncak")),
                xytext=(0, 14 + idx * 24),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#F59E0B", lw=0.8),
            )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=[0, 0, 0.93, 0.91])
    plt.savefig(out_png, dpi=150)
    plt.close()

    pola = pola_data.get("pola_kebiasaan", {}) if isinstance(pola_data.get("pola_kebiasaan"), dict) else {}
    r_pm = format_nilai(pola.get("pm25_vs_pm10_spearman"))
    r_sr = format_nilai(pola.get("suhu_vs_kelembaban_spearman"))
    r_lag1 = format_nilai(pola.get("pm25_vs_lag1_spearman"))
    total_menyimpang = int(df["is_menyimpang"].sum()) if len(df) > 0 and "is_menyimpang" in df.columns else 0

    lines = [
        f"RINGKASAN ANALISIS PARAMETER & PENYIMPANGAN — SESI {sid_tampil}",
        "=" * 58,
        f"Rentang waktu : {t_start} s.d. {t_end} ({durasi_jam:.1f} jam, n={len(df)})",
        f"Mode sesi     : {args.session_mode} ({args.session_hours:.0f} jam) | Batas jeda: {args.gap_minutes:.0f} menit",
        "",
        "1. Pola Kebiasaan Sesi",
        f"   - PM2.5 vs PM10 (Spearman): {r_pm}",
        f"   - Suhu vs Kelembaban (Spearman): {r_sr}",
        f"   - PM2.5 lag-1 (Spearman): {r_lag1}",
        "",
        "2. Temuan Penyimpangan",
    ]
    if rentang_list:
        lines.append(f"   - {len(rentang_list)} rentang penyimpangan (total {total_menyimpang} titik).")
        for r in top_events:
            lines.append(
                f"   - Event #{r.get('event_id')} ({r.get('mulai')} s.d. {r.get('selesai')}): "
                f"PM2.5 {r.get('pm25_puncak')} µg/m³, PM10 {r.get('pm10_puncak')} µg/m³, "
                f"Suhu {r.get('suhu_saat_puncak')}°C, RH {r.get('kelembaban_saat_puncak')}%, Baro {r.get('barometer_saat_puncak')}."
            )
    else:
        lines.append("   - Tidak ditemukan lonjakan/penyimpangan menonjol.")

    lines.extend([
        "",
        "3. Acuan Pembanding & Catatan",
        "   - Acuan 24 jam: PP No. 22 Tahun 2021 Lampiran VII (PM2.5 = 55 µg/m³, PM10 = 75 µg/m³).",
        "   - Informasi pendukung pemantauan berbasis sensor, bukan uji resmi laboratorium.",
    ])

    narasi_text = "\n".join(lines)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(narasi_text, encoding="utf-8")

    buat_html_interaktif(out_html, sid_tampil, df, rentang_list, narasi_text, args.session_hours)
    print(f"[OK] Sesi {sid_tampil}: PNG, TXT, HTML tersimpan.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tahap 8 & 9: Visualisasi (.png/.html) & narasi per sesi.")
    parser.add_argument("--session", type=str, default="latest")
    parser.add_argument("--all-sessions", action="store_true", help="Proses semua sesi dari awal sampai terakhir.")
    parser.add_argument("--strict", action="store_true", help="Jangan fallback ke sesi terbaru jika sesi tidak ada.")
    parser.add_argument("--gap-minutes", type=float, default=180.0)
    parser.add_argument("--session-mode", type=str, choices=["window24h", "calendar24h", "gap"], default="window24h")
    parser.add_argument("--session-hours", type=float, default=24.0)
    args = parser.parse_args()

    if args.all_sessions:
        sids = daftar_semua_sesi(PROCESSED_DIR)
        if not sids:
            raise FileNotFoundError(f"Tidak ada file sesi di {PROCESSED_DIR}")
        print(f"Memproses {len(sids)} sesi: {sids[0]} s.d. {sids[-1]}")
        for sid in sids:
            try:
                proses_satu_sesi(args, str(sid))
            except Exception as exc:
                print(f"[ERR] Sesi {sid}: {exc}")
        return

    proses_satu_sesi(args, args.session)


if __name__ == "__main__":
    main()