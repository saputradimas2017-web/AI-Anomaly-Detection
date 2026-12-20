
import sqlite3
from pathlib import Path

# Lokasi database
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "sensor_history.db"


def koneksi_database():
    return sqlite3.connect(DB_PATH)


def buat_tabel():
    with koneksi_database() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sensor_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                waktu_tercatat TEXT NOT NULL,
                suhu REAL NOT NULL,
                kelembaban REAL NOT NULL,
                pm10 REAL NOT NULL,
                pm25 REAL NOT NULL,
                barometer REAL NOT NULL
            )
        """)


def simpan_data(data):
    with koneksi_database() as conn:
        conn.execute("""
            INSERT INTO sensor_history (
                waktu_tercatat,
                suhu,
                kelembaban,
                pm10,
                pm25,
                barometer
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            data["waktu_tercatat"],
            data["suhu"],
            data["kelembaban"],
            data["pm10"],
            data["pm25"],
            data["barometer"]
        ))


def ambil_riwayat(limit=100):
    with koneksi_database() as conn:
        conn.row_factory = sqlite3.Row

        hasil = conn.execute("""
            SELECT *
            FROM sensor_history
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in reversed(hasil)]
def ambil_semua_riwayat():
    """
    Mengambil seluruh riwayat sensor
    berdasarkan urutan waktu penyimpanan.
    """

    with koneksi_database() as conn:
        conn.row_factory = sqlite3.Row

        hasil = conn.execute("""
            SELECT *
            FROM sensor_history
            ORDER BY id ASC
        """).fetchall()

        return [dict(row) for row in hasil]