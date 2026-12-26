"""Tiny SQLite audit log: every loop round and every human decision is saved."""
from __future__ import annotations

import json
import os
import sqlite3
import time

DB_PATH = os.getenv("RF_DB", "recruitflow.db")


def _conn():
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, "
        "kind TEXT, subject TEXT, detail TEXT)"
    )
    return con


def log(kind: str, subject: str = "", detail: dict | str = "") -> None:
    if not isinstance(detail, str):
        detail = json.dumps(detail, ensure_ascii=False)
    with _conn() as con:
        con.execute(
            "INSERT INTO events (ts, kind, subject, detail) VALUES (?,?,?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), kind, subject, detail[:4000]),
        )


def recent(n: int = 50) -> list[tuple]:
    with _conn() as con:
        return con.execute(
            "SELECT ts, kind, subject, detail FROM events ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
