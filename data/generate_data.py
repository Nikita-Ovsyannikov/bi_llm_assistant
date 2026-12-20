import os
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

# Позволяет запускать скрипт как `python data/generate_data.py` из корня проекта
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import AS_OF, DB_PATH, HISTORY_DAYS, MACHINES_META

DEFECT_REASONS = [
    ("износ инструмента", 0.35),
    ("сбой подачи материала", 0.30),
    ("ошибка оператора", 0.20),
    ("перегрев привода", 0.15),
]

UNPLANNED_DOWNTIME_REASONS = [
    (
        "сбой подачи материала",
        "Заедание податчика конвейера",
        "Проверить привод конвейера и датчики подачи материала",
        0.35,
    ),
    (
        "поломка шпинделя",
        "Повышенная вибрация и останов шпинделя",
        "Провести диагностику подшипников и балансировку шпинделя",
        0.20,
    ),
    (
        "ожидание заготовок",
        "Задержка подвоза заготовок с заготовительного участка",
        "Скорректировать график внутрицеховой логистики и буфер запасов",
        0.25,
    ),
    (
        "перегрев привода",
        "Срабатывание тепловой защиты главного привода",
        "Проверить систему охлаждения и очистить фильтры шкафа управления",
        0.20,
    ),
]

PLANNED_DOWNTIME_REASONS = [
    (
        "плановая наладка",
        "Переналадка оснастки под новую партию",
        "Оптимизировать время быстрой переналадки (SMED)",
        0.60,
    ),
    (
        "плановое ТО",
        "Регламентное техническое обслуживание узлов",
        "Соблюдать график ППР, замечаний нет",
        0.40,
    ),
]

PRODUCTS_BY_MACHINE = {
    "S-101": "Корпус редуктора КР-12",
    "S-102": "Вал приводной ВП-45",
    "S-103": "Фланец переходной ФП-08",
    "S-201": "Кронштейн силовой КС-30",
    "S-202": "Втулка направляющая ВН-19",
    "S-301": "Крышка защитная КЗ-04",
}


def init_db(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA foreign_keys = OFF;
        DROP TABLE IF EXISTS incidents;
        DROP TABLE IF EXISTS downtimes;
        DROP TABLE IF EXISTS production_hourly;
        DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS shifts;
        DROP TABLE IF EXISTS machines;
        PRAGMA foreign_keys = ON;

        CREATE TABLE machines (
            machine_id TEXT PRIMARY KEY,
            workshop TEXT NOT NULL,
            line TEXT NOT NULL,
            rate_per_hour INTEGER NOT NULL
        );

        CREATE TABLE shifts (
            shift_id INTEGER PRIMARY KEY,
            work_date TEXT NOT NULL,
            shift_no_in_day INTEGER NOT NULL,
            shift_type TEXT NOT NULL CHECK (shift_type IN ('day', 'night')),
            start_ts TEXT NOT NULL,
            end_ts TEXT NOT NULL
        );

        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            machine_id TEXT NOT NULL REFERENCES machines(machine_id),
            product_name TEXT NOT NULL,
            target_qty INTEGER NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('active', 'completed')),
            start_date TEXT NOT NULL
        );

        CREATE TABLE production_hourly (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            shift_id INTEGER NOT NULL REFERENCES shifts(shift_id),
            timestamp TEXT NOT NULL,
            machine_id TEXT NOT NULL REFERENCES machines(machine_id),
            order_id TEXT NOT NULL REFERENCES orders(order_id),
            plan_qty INTEGER NOT NULL,
            fact_qty INTEGER NOT NULL,
            defect_qty INTEGER NOT NULL,
            defect_reason TEXT NOT NULL,
            run_minutes INTEGER NOT NULL CHECK (run_minutes >= 0 AND run_minutes <= 60),
            UNIQUE (machine_id, timestamp)
        );

        CREATE TABLE downtimes (
            downtime_id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_group_id INTEGER NOT NULL,
            shift_id INTEGER NOT NULL REFERENCES shifts(shift_id),
            machine_id TEXT NOT NULL REFERENCES machines(machine_id),
            hour_ts TEXT NOT NULL,
            start_ts TEXT NOT NULL,
            end_ts TEXT NOT NULL,
            duration_min INTEGER NOT NULL CHECK (duration_min > 0 AND duration_min <= 60),
            reason TEXT NOT NULL,
            is_planned INTEGER NOT NULL CHECK (is_planned IN (0, 1))
        );

        CREATE TABLE incidents (
            incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
            shift_id INTEGER NOT NULL REFERENCES shifts(shift_id),
            downtime_id INTEGER NOT NULL REFERENCES downtimes(downtime_id),
            event_group_id INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            machine_id TEXT NOT NULL REFERENCES machines(machine_id),
            severity TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high')),
            description TEXT NOT NULL,
            recommended_action TEXT NOT NULL
        );

        CREATE INDEX idx_prod_shift ON production_hourly(shift_id);
        CREATE INDEX idx_prod_ts ON production_hourly(timestamp);
        CREATE INDEX idx_dt_shift ON downtimes(shift_id);
        CREATE INDEX idx_dt_group ON downtimes(event_group_id);
        CREATE INDEX idx_inc_shift ON incidents(shift_id);
        """
    )
    conn.commit()


def build_shifts() -> tuple[list[dict], dict[datetime, int]]:
    """Генерирует ровно HISTORY_DAYS * 2 смен по 12 часов до AS_OF."""
    start_dt = AS_OF - timedelta(days=HISTORY_DAYS)
    total_shifts = HISTORY_DAYS * 2
    shifts = []
    hour_to_shift: dict[datetime, int] = {}

    for i in range(total_shifts):
        shift_id = i + 1
        s_start = start_dt + timedelta(hours=12 * i)
        s_end = s_start + timedelta(hours=12)
        if s_start.hour == 8:
            shift_type = "day"
            shift_no_in_day = 1
        else:
            shift_type = "night"
            shift_no_in_day = 2

        shifts.append(
            {
                "shift_id": shift_id,
                "work_date": s_start.strftime("%Y-%m-%d"),
                "shift_no_in_day": shift_no_in_day,
                "shift_type": shift_type,
                "start_ts": s_start.strftime("%Y-%m-%d %H:%M:%S"),
                "end_ts": s_end.strftime("%Y-%m-%d %H:%M:%S"),
                "_start_dt": s_start,
                "_end_dt": s_end,
            }
        )
        for h in range(12):
            hour_to_shift[s_start + timedelta(hours=h)] = shift_id

    return shifts, hour_to_shift


def build_orders(shifts: list[dict]) -> tuple[list[dict], dict[tuple[str, int], str]]:
    """
    Создаёт заказы по станкам: 3 завершённых исторических и 1 активный.
    На S-103 и S-301 завершение предыдущего заказа попадает в начало последних 5 смен,
    чтобы фильтр completed/active был осмысленным даже на коротком окне.
    """
    orders = []
    shift_order_map: dict[tuple[str, int], str] = {}
    order_seq = 1

    for m in MACHINES_META:
        mid = m["machine_id"]
        rate = m["rate_per_hour"]
        # Границы смен для 4 заказов (суммарно 120 смен)
        if mid in ("S-103", "S-301"):
            splits = [
                (1, 40, "completed"),
                (41, 80, "completed"),
                (81, 117, "completed"),
                (118, 120, "active"),
            ]
        else:
            splits = [
                (1, 40, "completed"),
                (41, 80, "completed"),
                (81, 112, "completed"),
                (113, 120, "active"),
            ]

        for s_from, s_to, status in splits:
            oid = f"ORD-2026-{order_seq:03d}"
            order_seq += 1
            start_date = shifts[s_from - 1]["work_date"]
            target_qty = (s_to - s_from + 1) * 12 * rate
            orders.append(
                {
                    "order_id": oid,
                    "machine_id": mid,
                    "product_name": PRODUCTS_BY_MACHINE[mid],
                    "target_qty": target_qty,
                    "status": status,
                    "start_date": start_date,
                }
            )
            for sid in range(s_from, s_to + 1):
                shift_order_map[(mid, sid)] = oid

    return orders, shift_order_map


def slice_event_by_hour(
    event_group_id: int,
    machine_id: str,
    start_dt: datetime,
    end_dt: datetime,
    reason: str,
    is_planned: int,
    hour_to_shift: dict[datetime, int],
) -> list[dict]:
    """
    Режет произвольный интервал простоя строго по границам часов (и, следовательно, смен).
    Все фрагменты одного физического события получают общий event_group_id.
    """
    slices = []
    cur = start_dt
    while cur < end_dt:
        hour_floor = cur.replace(minute=0, second=0, microsecond=0)
        next_hour = hour_floor + timedelta(hours=1)
        seg_end = min(end_dt, next_hour)
        dur = int((seg_end - cur).total_seconds() // 60)
        if dur > 0 and hour_floor in hour_to_shift:
            slices.append(
                {
                    "event_group_id": event_group_id,
                    "shift_id": hour_to_shift[hour_floor],
                    "machine_id": machine_id,
                    "hour_ts": hour_floor.strftime("%Y-%m-%d %H:%M:%S"),
                    "start_ts": cur.strftime("%Y-%m-%d %H:%M:%S"),
                    "end_ts": seg_end.strftime("%Y-%m-%d %H:%M:%S"),
                    "duration_min": dur,
                    "reason": reason,
                    "is_planned": is_planned,
                    "_hour_dt": hour_floor,
                }
            )
        cur = seg_end
    return slices


def allocate_integer_totals(weights: list[float], total: int) -> list[int]:
    """Детерминированно распределяет целое число total пропорционально весам без потери суммы."""
    if total <= 0:
        return [0] * len(weights)
    w_sum = sum(weights)
    if w_sum <= 0:
        weights = [1.0] * len(weights)
        w_sum = float(len(weights))
    raw = [total * (w / w_sum) for w in weights]
    floored = [int(x) for x in raw]
    remainder = total - sum(floored)
    frac_indices = sorted(range(len(weights)), key=lambda idx: raw[idx] - floored[idx], reverse=True)
    for idx in frac_indices[:remainder]:
        floored[idx] += 1
    return floored


def generate_database(db_path: str = DB_PATH) -> None:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    rng = np.random.default_rng(42)

    shifts, hour_to_shift = build_shifts()
    orders, shift_order_map = build_orders(shifts)

    # Защищённые пары (shift_id, machine_id), для которых сценарии из ТЗ задаются вручную
    # Последние 5 смен (окно 1..5): shift_id 116..120
    # 117 (окно 2, 06.12 ночь): Участок А (S-101, S-102, S-103) -> -28%, брак 16%
    # 118 (окно 3, 07.12 день): Линия А (S-101, S-102) -> S-102 -22%, брак 14%, простой 45м 14:00-14:45, Линия А 14-15ч брак 18%
    # 119 (окно 4, 07.12 ночь): Участок Б (S-201, S-202) -> -23%, брак 13%
    protected_shift_machines = {
        (117, "S-101"),
        (117, "S-102"),
        (117, "S-103"),
        (118, "S-101"),
        (118, "S-102"),
        (119, "S-201"),
        (119, "S-202"),
    }

    # 1. Генерируем фоновые простои (включая кросс-часовые и кросс-сменные)
    downtime_slices: list[dict] = []
    incident_specs: list[dict] = []  # Привязаны к event_group_id
    used_minutes_per_hour: dict[tuple[str, datetime], int] = defaultdict(int)
    event_group_seq = 1

    def try_add_event(
        machine_id: str,
        start_dt: datetime,
        duration_min: int,
        reason: str,
        is_planned: int,
        severity: str | None = None,
        description: str | None = None,
        recommended_action: str | None = None,
        force: bool = False,
    ) -> bool:
        nonlocal event_group_seq
        end_dt = start_dt + timedelta(minutes=duration_min)
        candidate_slices = slice_event_by_hour(
            event_group_seq, machine_id, start_dt, end_dt, reason, is_planned, hour_to_shift
        )
        if not candidate_slices:
            return False

        # Не допускаем попадания фоновых событий в защищённые смены-сценарии и переполнения > 60 мин/час
        for sl in candidate_slices:
            if not force and (sl["shift_id"], machine_id) in protected_shift_machines:
                return False
            if used_minutes_per_hour[(machine_id, sl["_hour_dt"])] + sl["duration_min"] > 60:
                return False

        for sl in candidate_slices:
            used_minutes_per_hour[(machine_id, sl["_hour_dt"])] += sl["duration_min"]
            downtime_slices.append(sl)

        if severity and description and recommended_action:
            first_sl = candidate_slices[0]
            incident_specs.append(
                {
                    "event_group_id": event_group_seq,
                    "shift_id": first_sl["shift_id"],
                    "timestamp": first_sl["start_ts"],
                    "machine_id": machine_id,
                    "severity": severity,
                    "description": description,
                    "recommended_action": recommended_action,
                }
            )

        event_group_seq += 1
        return True

    # Специально добавляем пару кросс-часовых и кросс-сменных простоев в историю для проверки граничных условий
    try_add_event(
        "S-101",
        datetime(2026, 12, 1, 14, 20),
        45,
        "сбой подачи материала",
        0,
        "medium",
        "Кратковременное заедание питателя на стыке часов (14:20–15:05)",
        "Проверить натяжение цепи податчика",
    )
    try_add_event(
        "S-201",
        datetime(2026, 12, 3, 19, 40),
        45,
        "поломка шпинделя",
        0,
        "high",
        "Аварийный останов шпинделя на пересменке (19:40–20:25)",
        "Выполнить внеплановую замену подшипникового узла",
    )

    # Фоновые случайные простои по всем 120 сменам
    unplanned_probs = [x[3] for x in UNPLANNED_DOWNTIME_REASONS]
    planned_probs = [x[3] for x in PLANNED_DOWNTIME_REASONS]

    for s in shifts:
        sid = s["shift_id"]
        s_start = s["_start_dt"]
        for m in MACHINES_META:
            mid = m["machine_id"]
            if (sid, mid) in protected_shift_machines:
                continue

            # Вероятность простоя в смене: ночью чуть выше (0.20), днём ниже (0.14)
            p_event = 0.20 if s["shift_type"] == "night" else 0.14
            if rng.random() < p_event:
                is_planned = 1 if rng.random() < 0.30 else 0
                offset_h = int(rng.integers(0, 11))
                offset_m = int(rng.choice([0, 10, 15, 20, 30, 40, 45]))
                dur = int(rng.choice([15, 20, 25, 30, 35, 40, 45, 50]))
                ev_start = s_start + timedelta(hours=offset_h, minutes=offset_m)

                if is_planned:
                    idx = int(rng.choice(len(PLANNED_DOWNTIME_REASONS), p=planned_probs))
                    reason, desc, action, _ = PLANNED_DOWNTIME_REASONS[idx]
                    try_add_event(mid, ev_start, dur, reason, 1)
                else:
                    idx = int(rng.choice(len(UNPLANNED_DOWNTIME_REASONS), p=unplanned_probs))
                    reason, desc, action, _ = UNPLANNED_DOWNTIME_REASONS[idx]
                    sev = "high" if dur >= 40 else ("medium" if dur >= 25 else "low")
                    try_add_event(
                        mid,
                        ev_start,
                        dur,
                        reason,
                        0,
                        severity=sev,
                        description=f"{desc} на станке {mid} ({dur} мин)",
                        recommended_action=action,
                    )

    # 2. Зашиваем эталонные простои для сценариев ТЗ в последних 5 сменах
    # Смена 117 (окно 2, 06.12 ночь) — Участок А (-28%, брак 16%)
    seeded_117 = [
        (
            "S-101",
            datetime(2026, 12, 6, 22, 0),
            55,
            "сбой подачи материала",
            "high",
            "Сбой подачи заготовок на участке А (станок S-101, 55 мин)",
            "Проверить загрузку персонала, работу конвейера и перераспределить активные заказы",
        ),
        (
            "S-101",
            datetime(2026, 12, 7, 2, 0),
            55,
            "перегрев привода",
            "high",
            "Повторный останов S-101 по перегреву главного привода (55 мин)",
            "Проверить систему охлаждения привода S-101 и очистить фильтры",
        ),
        (
            "S-102",
            datetime(2026, 12, 6, 23, 0),
            55,
            "сбой подачи материала",
            "high",
            "Остановка станка S-102 из-за затора на подающем лотке (55 мин)",
            "Проверить датчики подачи материала и журнал инцидентов линии А",
        ),
        (
            "S-102",
            datetime(2026, 12, 7, 3, 0),
            50,
            "ожидание заготовок",
            "medium",
            "Простой S-102 из-за задержки подвоза заготовок в ночную смену (50 мин)",
            "Увеличить межоперационный задел перед ночной сменой",
        ),
        (
            "S-103",
            datetime(2026, 12, 7, 1, 0),
            50,
            "поломка шпинделя",
            "high",
            "Аварийная остановка S-103 для подтяжки узла шпинделя (50 мин)",
            "Провести внеплановую ревизию шпиндельного узла S-103",
        ),
        (
            "S-103",
            datetime(2026, 12, 7, 4, 0),
            45,
            "ожидание заготовок",
            "medium",
            "Простой S-103 в ожидании оснастки и заготовок (45 мин)",
            "Проверить планирование переналадок на участке А",
        ),
    ]
    for mid, dt, dur, reason, sev, desc, act in seeded_117:
        assert try_add_event(mid, dt, dur, reason, 0, sev, desc, act, force=True)

    # Смена 118 (окно 3, 07.12 день) — станок S-102 (-22%, брак 14%, простой 45 мин 14:00–14:45)
    seeded_118 = [
        (
            "S-102",
            datetime(2026, 12, 7, 10, 20),
            35,
            "сбой подачи материала",
            "medium",
            "Кратковременный сбой подачи материала на станке S-102 (35 мин)",
            "Проверить выравнивание направляющих конвейера линии А",
        ),
        (
            "S-102",
            datetime(2026, 12, 7, 14, 0),
            45,
            "сбой подачи материала",
            "high",
            "В интервале 14:00–14:45 зафиксирован простой станка S-102 (45 мин); сбой подачи материала на линии А",
            "Проверить работу конвейера, датчики подачи материала и журнал инцидентов",
        ),
    ]
    for mid, dt, dur, reason, sev, desc, act in seeded_118:
        assert try_add_event(mid, dt, dur, reason, 0, sev, desc, act, force=True)

    # Смена 119 (окно 4, 07.12 ночь) — Участок Б (-23%, брак 13%)
    seeded_119 = [
        (
            "S-201",
            datetime(2026, 12, 7, 22, 0),
            50,
            "поломка шпинделя",
            "high",
            "Остановка станка S-201 на участке Б из-за перегрузки шпинделя (50 мин)",
            "Проверить состояние шпинделя S-201 и рассмотреть перераспределение заказов участка Б",
        ),
        (
            "S-201",
            datetime(2026, 12, 8, 3, 0),
            40,
            "перегрев привода",
            "medium",
            "Срабатывание тепловой защиты привода S-201 в ночную смену (40 мин)",
            "Проверить охлаждение привода и нагрузку на станке S-201",
        ),
        (
            "S-202",
            datetime(2026, 12, 8, 0, 0),
            45,
            "сбой подачи материала",
            "high",
            "Сбой подачи заготовок на станке S-202 (45 мин)",
            "Проверить подающий механизм линии В и загрузку операторов",
        ),
        (
            "S-202",
            datetime(2026, 12, 8, 4, 0),
            35,
            "ожидание заготовок",
            "medium",
            "Задержка обеспечения заготовками на участке Б (S-202, 35 мин)",
            "Проверить график подачи заготовок в ночную смену",
        ),
    ]
    for mid, dt, dur, reason, sev, desc, act in seeded_119:
        assert try_add_event(mid, dt, dur, reason, 0, sev, desc, act, force=True)

    # 3. Генерируем почасовую сетку production_hourly (строго 8 640 строк)
    defect_names = [x[0] for x in DEFECT_REASONS]
    defect_probs = [x[1] for x in DEFECT_REASONS]
    prod_rows: list[dict] = []

    # Вспомогательный словарь для точных сценариев по сменам 117, 118, 119
    # Формат: (shift_id, machine_id) -> {"fact_total": int, "defect_total": int, "defect_reason": str, "fixed_hours": {hour: (fact, defect)}}
    seeded_prod_targets = {
        # Смена 117 (окно 2, Участок А): сумма plan=3480, fact=2506 (-27.99%), defect=477 (15.99%)
        (117, "S-101"): {
            "fact_total": 864,
            "defect_total": 165,
            "defect_reason": "сбой подачи материала",
            "fixed_hours": {},
        },
        (117, "S-102"): {
            "fact_total": 864,
            "defect_total": 164,
            "defect_reason": "сбой подачи материала",
            "fixed_hours": {},
        },
        (117, "S-103"): {
            "fact_total": 778,
            "defect_total": 148,
            "defect_reason": "износ инструмента",
            "fixed_hours": {},
        },
        # Смена 118 (окно 3, Линия А): S-102 fact=936 (-22.0%), defect=152 (13.97%); Линия А в 14-15ч defect_rate=18.04%
        (118, "S-102"): {
            "fact_total": 936,
            "defect_total": 152,
            "defect_reason": "сбой подачи материала",
            "fixed_hours": {14: (20, 5), 15: (79, 17)},
        },
        (118, "S-101"): {
            "fact_total": 1152,
            "defect_total": 62,
            "defect_reason": "сбой подачи материала",
            "fixed_hours": {14: (78, 17), 15: (82, 18)},
        },
        # Смена 119 (окно 4, Участок Б): сумма plan=2640, fact=2033 (-22.99%), defect=304 (13.01%)
        (119, "S-201"): {
            "fact_total": 1016,
            "defect_total": 152,
            "defect_reason": "износ инструмента",
            "fixed_hours": {},
        },
        (119, "S-202"): {
            "fact_total": 1017,
            "defect_total": 152,
            "defect_reason": "сбой подачи материала",
            "fixed_hours": {},
        },
    }

    for s in shifts:
        sid = s["shift_id"]
        s_start = s["_start_dt"]
        shift_hours = [s_start + timedelta(hours=h) for h in range(12)]
        is_night = s["shift_type"] == "night"

        for m in MACHINES_META:
            mid = m["machine_id"]
            rate = m["rate_per_hour"]
            oid = shift_order_map[(mid, sid)]
            run_mins = [60 - used_minutes_per_hour[(mid, hdt)] for hdt in shift_hours]

            if (sid, mid) in seeded_prod_targets:
                cfg = seeded_prod_targets[(sid, mid)]
                fixed = cfg["fixed_hours"]
                rem_fact = cfg["fact_total"] - sum(v[0] for v in fixed.values())
                rem_def = cfg["defect_total"] - sum(v[1] for v in fixed.values())

                free_indices = [i for i, hdt in enumerate(shift_hours) if hdt.hour not in fixed]
                free_weights = [max(run_mins[i], 1) for i in free_indices]
                alloc_fact = allocate_integer_totals(free_weights, rem_fact)
                alloc_def = allocate_integer_totals(free_weights, rem_def)

                free_pos = 0
                for i, hdt in enumerate(shift_hours):
                    if hdt.hour in fixed:
                        f_qty, d_qty = fixed[hdt.hour]
                    else:
                        f_qty, d_qty = alloc_fact[free_pos], alloc_def[free_pos]
                        free_pos += 1
                    d_reason = cfg["defect_reason"] if d_qty > 0 else "none"
                    prod_rows.append(
                        {
                            "shift_id": sid,
                            "timestamp": hdt.strftime("%Y-%m-%d %H:%M:%S"),
                            "machine_id": mid,
                            "order_id": oid,
                            "plan_qty": rate,
                            "fact_qty": f_qty,
                            "defect_qty": d_qty,
                            "defect_reason": d_reason,
                            "run_minutes": run_mins[i],
                        }
                    )
            else:
                # Обычная фоновая генерация (реалистичный шум + небольшое снижение эффективности ночью)
                eff_mean = 0.965 if is_night else 0.995
                def_mean = 0.042 if is_night else 0.030

                for i, hdt in enumerate(shift_hours):
                    rm = run_mins[i]
                    if rm == 0:
                        f_qty, d_qty, d_reason = 0, 0, "none"
                    else:
                        # Базовый выпуск пропорционален фактическому времени работы
                        eff = float(np.clip(rng.normal(eff_mean, 0.035), 0.82, 1.06))
                        total_prod = max(0, round(rate * (rm / 60.0) * eff))
                        def_rate = float(np.clip(rng.normal(def_mean, 0.015), 0.0, 0.14))
                        # Если в этом часе был незапланированный простой — брак чуть выше (эффект перезапуска)
                        if rm < 60:
                            def_rate = min(0.20, def_rate + 0.035)
                        d_qty = round(total_prod * def_rate)
                        f_qty = max(0, total_prod - d_qty)
                        d_reason = str(rng.choice(defect_names, p=defect_probs)) if d_qty > 0 else "none"

                    prod_rows.append(
                        {
                            "shift_id": sid,
                            "timestamp": hdt.strftime("%Y-%m-%d %H:%M:%S"),
                            "machine_id": mid,
                            "order_id": oid,
                            "plan_qty": rate,
                            "fact_qty": f_qty,
                            "defect_qty": d_qty,
                            "defect_reason": d_reason,
                            "run_minutes": rm,
                        }
                    )

    # 4. Записываем всё в SQLite
    conn = sqlite3.connect(db_path)
    init_db(conn)
    cur = conn.cursor()

    cur.executemany(
        "INSERT INTO machines (machine_id, workshop, line, rate_per_hour) VALUES (:machine_id, :workshop, :line, :rate_per_hour)",
        MACHINES_META,
    )
    cur.executemany(
        "INSERT INTO shifts (shift_id, work_date, shift_no_in_day, shift_type, start_ts, end_ts) VALUES (:shift_id, :work_date, :shift_no_in_day, :shift_type, :start_ts, :end_ts)",
        shifts,
    )
    cur.executemany(
        "INSERT INTO orders (order_id, machine_id, product_name, target_qty, status, start_date) VALUES (:order_id, :machine_id, :product_name, :target_qty, :status, :start_date)",
        orders,
    )
    cur.executemany(
        """
        INSERT INTO production_hourly
            (shift_id, timestamp, machine_id, order_id, plan_qty, fact_qty, defect_qty, defect_reason, run_minutes)
        VALUES
            (:shift_id, :timestamp, :machine_id, :order_id, :plan_qty, :fact_qty, :defect_qty, :defect_reason, :run_minutes)
        """,
        prod_rows,
    )

    # Вставляем простои и запоминаем первый downtime_id для каждого event_group_id
    group_to_first_dt_id: dict[int, int] = {}
    for sl in downtime_slices:
        cur.execute(
            """
            INSERT INTO downtimes
                (event_group_id, shift_id, machine_id, hour_ts, start_ts, end_ts, duration_min, reason, is_planned)
            VALUES
                (:event_group_id, :shift_id, :machine_id, :hour_ts, :start_ts, :end_ts, :duration_min, :reason, :is_planned)
            """,
            sl,
        )
        dt_id = cur.lastrowid
        if sl["event_group_id"] not in group_to_first_dt_id:
            group_to_first_dt_id[sl["event_group_id"]] = dt_id

    for inc in incident_specs:
        inc["downtime_id"] = group_to_first_dt_id[inc["event_group_id"]]
        cur.execute(
            """
            INSERT INTO incidents
                (shift_id, downtime_id, event_group_id, timestamp, machine_id, severity, description, recommended_action)
            VALUES
                (:shift_id, :downtime_id, :event_group_id, :timestamp, :machine_id, :severity, :description, :recommended_action)
            """,
            inc,
        )

    conn.commit()
    conn.close()
    print(
        f"OK: База {db_path} создана -> "
        f"shifts={len(shifts)}, orders={len(orders)}, "
        f"production_hourly={len(prod_rows)}, downtimes={len(downtime_slices)}, incidents={len(incident_specs)}"
    )


if __name__ == "__main__":
    generate_database()
