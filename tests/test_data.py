import os
import sqlite3
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATH, DOWNTIME_CAUSE_SHARE
from data.generate_data import generate_database


@pytest.fixture(scope="session")
def db_conn():
    if not os.path.exists(DB_PATH):
        generate_database(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    yield conn
    conn.close()


def test_grid_completeness_and_no_nulls(db_conn):
    prod = pd.read_sql("SELECT * FROM production_hourly", db_conn)
    assert len(prod) == 8640, f"Ожидалось 8640 строк, получено {len(prod)}"
    assert not prod.isna().any().any(), "Обнаружены NULL/NaN в production_hourly"
    assert prod.duplicated(subset=["machine_id", "timestamp"]).sum() == 0
    assert (prod["plan_qty"] > 0).all()
    assert (prod["run_minutes"].between(0, 60)).all()


def test_shifts_integrity(db_conn):
    shifts = pd.read_sql("SELECT * FROM shifts ORDER BY shift_id", db_conn)
    prod = pd.read_sql("SELECT shift_id, timestamp, machine_id FROM production_hourly", db_conn)

    assert len(shifts) == 120
    # Каждая смена = 12 часов * 6 станков = 72 строки
    counts = prod.groupby("shift_id").size()
    assert (counts == 72).all(), "У каждой смены должно быть ровно 72 записи (12 ч * 6 станков)"

    # Проверка ночных смен: 12 уникальных часов, work_date == дате начала смены
    night_shifts = shifts[shifts["shift_type"] == "night"]
    for _, row in night_shifts.iterrows():
        assert row["start_ts"].startswith(row["work_date"])
        assert row["start_ts"].endswith("20:00:00")
        assert row["end_ts"].endswith("08:00:00")


def test_downtimes_match_run_minutes_exactly(db_conn):
    prod = pd.read_sql("SELECT machine_id, timestamp, run_minutes FROM production_hourly", db_conn)
    dt = pd.read_sql("SELECT machine_id, hour_ts, duration_min FROM downtimes", db_conn)

    dt_agg = dt.groupby(["machine_id", "hour_ts"], as_index=False)["duration_min"].sum()
    merged = prod.merge(
        dt_agg, left_on=["machine_id", "timestamp"], right_on=["machine_id", "hour_ts"], how="left"
    )
    merged["duration_min"] = merged["duration_min"].fillna(0).astype(int)

    mismatch = merged[merged["run_minutes"] != (60 - merged["duration_min"])]
    assert len(mismatch) == 0, f"Расхождение run_minutes и downtimes в {len(mismatch)} строках"


def test_incidents_foreign_keys_and_alignment(db_conn):
    inc = pd.read_sql("SELECT * FROM incidents", db_conn)
    dt = pd.read_sql("SELECT downtime_id, shift_id, machine_id, event_group_id FROM downtimes", db_conn)
    assert len(inc) > 0

    joined = inc.merge(dt, on="downtime_id", suffixes=("_inc", "_dt"), how="left")
    assert not joined["shift_id_dt"].isna().any(), "Инцидент ссылается на несуществующий downtime_id"
    assert (joined["shift_id_inc"] == joined["shift_id_dt"]).all()
    assert (joined["machine_id_inc"] == joined["machine_id_dt"]).all()
    assert (joined["event_group_id_inc"] == joined["event_group_id_dt"]).all()


def test_seeded_scenarios_in_last_5_shifts(db_conn):
    """Проверка точных сценариев из ТЗ в последних 5 сменах (shift_id 116..120)."""
    prod = pd.read_sql(
        """
        SELECT p.*, m.workshop, m.line, m.rate_per_hour
        FROM production_hourly p
        JOIN machines m ON p.machine_id = m.machine_id
        WHERE p.shift_id BETWEEN 116 AND 120
        """,
        db_conn,
    )
    dt = pd.read_sql(
        """
        SELECT d.*, m.workshop, m.line, m.rate_per_hour
        FROM downtimes d
        JOIN machines m ON d.machine_id = m.machine_id
        WHERE d.shift_id BETWEEN 116 AND 120
        """,
        db_conn,
    )

    # 1. Окно, смена 2 (shift_id=117), Участок А: -28%, брак 16%, причина — простой
    s2 = prod[(prod["shift_id"] == 117) & (prod["workshop"] == "Участок А")]
    plan2, fact2, def2 = s2["plan_qty"].sum(), s2["fact_qty"].sum(), s2["defect_qty"].sum()
    dev2 = (fact2 - plan2) / plan2 * 100
    dr2 = def2 / (fact2 + def2) * 100
    assert -28.5 <= dev2 <= -27.5, f"Смена 2 Участок А dev={dev2:.2f}%"
    assert 15.5 <= dr2 <= 16.5, f"Смена 2 Участок А defect_rate={dr2:.2f}%"

    dt2 = dt[(dt["shift_id"] == 117) & (dt["workshop"] == "Участок А")]
    loss2 = (dt2["duration_min"] * dt2["rate_per_hour"] / 60.0).sum()
    assert loss2 / (plan2 - fact2) >= DOWNTIME_CAUSE_SHARE

    # 2. Окно, смена 3 (shift_id=118), S-102: -22%, брак 14%, простой 45 мин 14:00-14:45
    s3 = prod[(prod["shift_id"] == 118) & (prod["machine_id"] == "S-102")]
    plan3, fact3, def3 = s3["plan_qty"].sum(), s3["fact_qty"].sum(), s3["defect_qty"].sum()
    dev3 = (fact3 - plan3) / plan3 * 100
    dr3 = def3 / (fact3 + def3) * 100
    assert -22.5 <= dev3 <= -21.5, f"Смена 3 S-102 dev={dev3:.2f}%"
    assert 13.5 <= dr3 <= 14.5, f"Смена 3 S-102 defect_rate={dr3:.2f}%"

    dt3_star = dt[
        (dt["shift_id"] == 118)
        & (dt["machine_id"] == "S-102")
        & (dt["start_ts"] == "2026-12-07 14:00:00")
        & (dt["duration_min"] == 45)
    ]
    assert len(dt3_star) == 1, "Отсутствует эталонный простой S-102 14:00-14:45 (45 мин)"

    dt3_all = dt[(dt["shift_id"] == 118) & (dt["machine_id"] == "S-102")]
    loss3 = (dt3_all["duration_min"] * dt3_all["rate_per_hour"] / 60.0).sum()
    assert loss3 / (plan3 - fact3) >= DOWNTIME_CAUSE_SHARE

    # Линия А в 14:00-15:59 в смене 3: брак ~18%
    line_a_14_15 = prod[
        (prod["shift_id"] == 118)
        & (prod["line"] == "Линия А")
        & (prod["timestamp"].isin(["2026-12-07 14:00:00", "2026-12-07 15:00:00"]))
    ]
    dr_la = (
        line_a_14_15["defect_qty"].sum()
        / (line_a_14_15["fact_qty"].sum() + line_a_14_15["defect_qty"].sum())
        * 100
    )
    assert 17.5 <= dr_la <= 18.5, f"Смена 3 Линия А 14-15ч defect_rate={dr_la:.2f}%"

    # 3. Окно, смена 4 (shift_id=119), Участок Б: -23%, брак 13%, причина — простой
    s4 = prod[(prod["shift_id"] == 119) & (prod["workshop"] == "Участок Б")]
    plan4, fact4, def4 = s4["plan_qty"].sum(), s4["fact_qty"].sum(), s4["defect_qty"].sum()
    dev4 = (fact4 - plan4) / plan4 * 100
    dr4 = def4 / (fact4 + def4) * 100
    assert -23.5 <= dev4 <= -22.5, f"Смена 4 Участок Б dev={dev4:.2f}%"
    assert 12.5 <= dr4 <= 13.5, f"Смена 4 Участок Б defect_rate={dr4:.2f}%"

    dt4 = dt[(dt["shift_id"] == 119) & (dt["workshop"] == "Участок Б")]
    loss4 = (dt4["duration_min"] * dt4["rate_per_hour"] / 60.0).sum()
    assert loss4 / (plan4 - fact4) >= DOWNTIME_CAUSE_SHARE
