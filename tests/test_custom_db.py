import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DB_PATH, load_db_catalog_meta, validate_sqlite_db
from core.analytics import AnalyticsEngine, FactoryDataStore
from core.llm_parser import ShiftCatalog
from core.pre_parser import pre_parse
from schemas import QuerySpec


def _copy_row_with_overrides(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    table: str,
    overrides: dict[str, Any],
) -> None:
    src.row_factory = sqlite3.Row
    raw = src.execute(f"SELECT * FROM {table} LIMIT 1").fetchone()
    assert raw is not None
    row = dict(raw)
    for k, v in overrides.items():
        if k in row:
            row[k] = v
    cols = list(row.keys())
    placeholders = ", ".join("?" for _ in cols)
    dst.execute(
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders})",
        [row[c] for c in cols],
    )


def test_validate_default_and_invalid_sqlite_db(tmp_path: Path) -> None:
    ok_def, _ = validate_sqlite_db(DB_PATH)
    assert ok_def is True

    bad_db = tmp_path / "broken.db"
    conn = sqlite3.connect(bad_db)
    conn.execute("CREATE TABLE machines (machine_id TEXT)")
    conn.commit()
    conn.close()

    ok_bad, msg_bad = validate_sqlite_db(bad_db)
    assert ok_bad is False
    assert "Отсутствуют таблицы" in msg_bad


def test_custom_db_dynamic_machines_and_anchor(tmp_path: Path, monkeypatch) -> None:
    src = sqlite3.connect(DB_PATH)
    ddls = [
        r[0]
        for r in src.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        if r[0]
    ]

    custom = tmp_path / "custom.db"
    conn = sqlite3.connect(custom)
    for ddl in ddls:
        conn.execute(ddl)

    _copy_row_with_overrides(
        src,
        conn,
        "machines",
        {
            "machine_id": "S-777",
            "workshop": "Участок А",
            "line": "Линия А",
            "rate_per_hour": 100,
        },
    )
    _copy_row_with_overrides(
        src,
        conn,
        "shifts",
        {
            "shift_id": 1,
            "work_date": "2028-05-10",
            "shift_type": "day",
            "start_ts": "2028-05-10 08:00:00",
            "end_ts": "2028-05-10 20:00:00",
        },
    )
    _copy_row_with_overrides(
        src,
        conn,
        "orders",
        {"order_id": "ORD-1", "status": "active"},
    )
    _copy_row_with_overrides(
        src,
        conn,
        "production_hourly",
        {
            "shift_id": 1,
            "machine_id": "S-777",
            "order_id": "ORD-1",
            "timestamp": "2028-05-10 08:00:00",
            "plan_qty": 100,
            "fact_qty": 95,
            "defect_qty": 2,
            "run_minutes": 60,
        },
    )
    conn.commit()
    conn.close()
    src.close()

    ok, _ = validate_sqlite_db(custom)
    assert ok is True

    monkeypatch.setenv("BI_DB_PATH", str(custom))
    meta = load_db_catalog_meta()
    assert meta["machine_ids"] == ["S-777"]
    assert meta["as_of"].year == 2028

    parsed = pre_parse("Покажи выпуск на станке S-777")
    assert parsed.machines == ["S-777"]

    cat = ShiftCatalog()
    sids = cat.resolve_new_window("shift", 1, "all")
    assert sids == [1]

    res = AnalyticsEngine(store=FactoryDataStore()).execute(
        QuerySpec(intent="plan_fact", base_shift_ids=sids, active_shift_ids=sids)
    )
    assert res.has_data is True
    assert res.kpi_summary["fact_qty"] == 95
