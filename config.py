import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

# Пути
DB_PATH = os.getenv("DB_PATH", "data/factory.db")
CACHE_PATH = os.getenv("CACHE_PATH", "data/llm_cache.json")
ENABLE_LLM_CACHE = os.getenv("ENABLE_LLM_CACHE", "0") == "1"

# Якорь «текущего момента» — конец последней завершённой смены (60 дней истории до него)
AS_OF = datetime(2026, 12, 8, 20, 0, 0)  # Конец дневной смены 08.12.2026
HISTORY_DAYS = 60

# Настройки локальной Ollama (единые для Parser и Reporter -> модель не перезагружается)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11435")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")
OLLAMA_OPTIONS: dict[str, Any] = {
    "temperature": 0.0,
    "seed": 42,
    "num_ctx": 4096,
    **({"num_thread": int(os.environ["OLLAMA_NUM_THREAD"])} if "OLLAMA_NUM_THREAD" in os.environ else {}),
}
OLLAMA_KEEP_ALIVE = "24h"

# Пороги бизнес-логики (Блок 2)
STRONG_LAG_THRESHOLD_PCT = -10.0  # Порог «сильно отстаёт от плана»
HIGH_DEFECT_THRESHOLD_PCT = 8.0  # Порог повышенного брака
DOWNTIME_CAUSE_SHARE = 0.50  # Потери от простоя >= 50% разрыва -> причина «простой»

# Справочник цеха (единый источник правды)
MACHINES_META: list[dict[str, Any]] = [
    {"machine_id": "S-101", "workshop": "Участок А", "line": "Линия А", "rate_per_hour": 100},
    {"machine_id": "S-102", "workshop": "Участок А", "line": "Линия А", "rate_per_hour": 100},
    {"machine_id": "S-103", "workshop": "Участок А", "line": "Линия Б", "rate_per_hour": 90},
    {"machine_id": "S-201", "workshop": "Участок Б", "line": "Линия В", "rate_per_hour": 110},
    {"machine_id": "S-202", "workshop": "Участок Б", "line": "Линия В", "rate_per_hour": 110},
    {"machine_id": "S-301", "workshop": "Участок В", "line": "Линия Г", "rate_per_hour": 80},
]
VALID_MACHINE_IDS: list[str] = [str(m["machine_id"]) for m in MACHINES_META]
VALID_WORKSHOPS: list[str] = sorted({str(m["workshop"]) for m in MACHINES_META})
VALID_LINES: list[str] = sorted({str(m["line"]) for m in MACHINES_META})

REQUIRED_DB_SCHEMA: dict[str, set[str]] = {
    "machines": {"machine_id", "workshop", "line", "rate_per_hour"},
    "shifts": {"shift_id", "work_date", "shift_type", "start_ts", "end_ts"},
    "orders": {"order_id", "status"},
    "production_hourly": {
        "shift_id",
        "machine_id",
        "order_id",
        "timestamp",
        "plan_qty",
        "fact_qty",
        "defect_qty",
        "run_minutes",
    },
    "downtimes": {
        "event_group_id",
        "shift_id",
        "machine_id",
        "hour_ts",
        "start_ts",
        "end_ts",
        "duration_min",
        "reason",
    },
    "incidents": {"shift_id", "machine_id"},
}


def get_active_db_path() -> str:
    env_db = os.environ.get("BI_DB_PATH", "").strip()
    return env_db if env_db else DB_PATH


def validate_sqlite_db(db_path: str | Path) -> tuple[bool, str]:
    p = Path(db_path)
    if not p.is_file():
        return False, f"Файл БД не найден: {p}"
    try:
        conn = sqlite3.connect(p)
    except sqlite3.Error as exc:
        return False, f"Не удалось открыть SQLite: {exc}"
    try:
        cur = conn.cursor()
        tables = {r[0] for r in cur.execute('SELECT name FROM sqlite_master WHERE type="table"').fetchall()}
        missing_t = sorted(set(REQUIRED_DB_SCHEMA) - tables)
        if missing_t:
            return False, f"Отсутствуют таблицы: {', '.join(missing_t)}"
        for tbl, req_cols in REQUIRED_DB_SCHEMA.items():
            cols = {r[1] for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()}
            miss_c = sorted(req_cols - cols)
            if miss_c:
                return False, f"В таблице {tbl} отсутствуют колонки: {', '.join(miss_c)}"
        m_cnt = int(cur.execute("SELECT COUNT(*) FROM machines").fetchone()[0])
        s_cnt = int(cur.execute("SELECT COUNT(*) FROM shifts").fetchone()[0])
        if m_cnt == 0 or s_cnt == 0:
            return False, "Таблицы machines и shifts не должны быть пустыми."
        return True, f"OK ({s_cnt} смен, {m_cnt} станков)"
    except sqlite3.Error as exc:
        return False, f"Ошибка проверки схемы БД: {exc}"
    finally:
        conn.close()


def load_db_catalog_meta(db_path: str | Path | None = None) -> dict[str, Any]:
    p = Path(db_path) if db_path is not None else Path(get_active_db_path())
    fallback: dict[str, Any] = {
        "machines_meta": list(MACHINES_META),
        "machine_ids": list(VALID_MACHINE_IDS),
        "workshops": list(VALID_WORKSHOPS),
        "lines": list(VALID_LINES),
        "as_of": AS_OF,
    }
    if not p.is_file():
        return fallback
    try:
        conn = sqlite3.connect(p)
        cur = conn.cursor()
        rows = cur.execute(
            "SELECT machine_id, workshop, line, rate_per_hour FROM machines ORDER BY machine_id"
        ).fetchall()
        max_ts = cur.execute("SELECT MAX(end_ts) FROM shifts").fetchone()[0]
        conn.close()
        if not rows:
            return fallback
        meta_rows: list[dict[str, Any]] = [
            {"machine_id": str(r[0]), "workshop": str(r[1]), "line": str(r[2]), "rate_per_hour": int(r[3])}
            for r in rows
        ]
        as_of_dt = datetime.fromisoformat(str(max_ts)) if max_ts else AS_OF
        return {
            "machines_meta": meta_rows,
            "machine_ids": sorted({m["machine_id"] for m in meta_rows}),
            "workshops": sorted({m["workshop"] for m in meta_rows}),
            "lines": sorted({m["line"] for m in meta_rows}),
            "as_of": as_of_dt,
        }
    except Exception:
        return fallback
