from datetime import datetime, timedelta

import pandas as pd
import plotly.graph_objects as go

from config import HIGH_DEFECT_THRESHOLD_PCT, STRONG_LAG_THRESHOLD_PCT
from schemas import AnalyticsResult

COLOR_PLAN = "#CBD5E1"
COLOR_OK = "#16A34A"
COLOR_WARN = "#F59E0B"
COLOR_BAD = "#DC2626"
COLOR_PRIMARY = "#2563EB"
COLOR_PREV = "#64748B"
COLOR_ROLLING = "#7C3AED"


def _apply_common_layout(fig: go.Figure, title: str, yaxis_title: str, height: int = 390) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 15}},
        template="plotly_white",
        height=height,
        margin={"l": 45, "r": 20, "t": 55, "b": 65},
        yaxis_title=yaxis_title,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        hovermode="x unified",
    )
    return fig


def build_plan_fact_bar(result: AnalyticsResult) -> go.Figure | None:
    """Столбчатый график План / Факт с подсветкой отклонений (+ серия прошлого периода при prev_week)."""
    spec = result.query_spec

    # Режим сравнения с прошлым периодом (вторая серия факта)
    if spec.compare_with == "prev_week" and result.comparison_available and result.comparison_rows:
        df = pd.DataFrame(result.comparison_rows)
        if df.empty or "label" not in df.columns:
            return None

        colors = []
        texts = []
        for dev in df["plan_dev_pct"]:
            if pd.isna(dev):
                colors.append(COLOR_PRIMARY)
                texts.append("н/д")
            else:
                colors.append(
                    COLOR_BAD if dev <= STRONG_LAG_THRESHOLD_PCT else (COLOR_WARN if dev < 0 else COLOR_OK)
                )
                texts.append(f"{dev:+.1f}%")

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="План",
                x=df["label"],
                y=df["plan_qty"],
                marker_color=COLOR_PLAN,
                hovertemplate="План: %{y:,.0f} шт.<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Факт (тек. период)",
                x=df["label"],
                y=df["fact_qty"],
                marker_color=colors,
                text=texts,
                textposition="outside",
                hovertemplate="Факт (тек.): %{y:,.0f} шт. (%{text})<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Факт (пред. период)",
                x=df["label"],
                y=df["fact_qty_prev"],
                marker_color=COLOR_PREV,
                hovertemplate="Факт (пред.): %{y:,.0f} шт.<extra></extra>",
            )
        )
        fig.update_layout(barmode="group", xaxis_tickangle=-20)
        offset = result.kpi_summary.get("comparison_offset_days", 7)
        return _apply_common_layout(
            fig, f"План / Факт в сравнении с предыдущим периодом (−{offset} дн.)", "Выпуск, шт."
        )

    # Обычный режим план/факт
    if not result.table_rows:
        return None
    df = pd.DataFrame(result.table_rows)
    if not {"label", "plan_qty", "fact_qty", "plan_dev_pct"}.issubset(df.columns):
        return None

    # Ограничиваем 16 столбцами, чтобы подписи на оси X оставались читаемыми
    df_plot = df.head(16).copy()
    colors = []
    texts = []
    for dev in df_plot["plan_dev_pct"]:
        if pd.isna(dev):
            colors.append(COLOR_PRIMARY)
            texts.append("н/д")
        else:
            colors.append(
                COLOR_BAD if dev <= STRONG_LAG_THRESHOLD_PCT else (COLOR_WARN if dev < 0 else COLOR_OK)
            )
            texts.append(f"{dev:+.1f}%")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="План",
            x=df_plot["label"],
            y=df_plot["plan_qty"],
            marker_color=COLOR_PLAN,
            hovertemplate="План: %{y:,.0f} шт.<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Факт",
            x=df_plot["label"],
            y=df_plot["fact_qty"],
            marker_color=colors,
            text=texts,
            textposition="outside",
            hovertemplate="Факт: %{y:,.0f} шт. (откл. %{text})<extra></extra>",
        )
    )
    fig.update_layout(barmode="group", xaxis_tickangle=-25)
    title = "План / Факт с подсветкой отклонений"
    if len(df) > len(df_plot):
        title += f" (показаны первые {len(df_plot)} из {len(df)})"
    return _apply_common_layout(fig, title, "Выпуск, шт.")


def build_hourly_line_downtime(result: AnalyticsResult) -> go.Figure | None:
    """
    Почасовая динамика по оси X = timestamp:
    - полупрозрачная зона плановых значений (от -10% до +5% плана);
    - фактический выпуск и скользящее среднее rolling(3);
    - явные разрывы линии (None) между несмежными часами/сменами;
    - отметки простоев.
    """
    if not result.hourly_rows:
        return None

    rows = sorted(result.hourly_rows, key=lambda r: r["timestamp"])

    # Вставляем разрыв (None) при скачке > 1 часа (например, фильтр «только ночные смены»)
    xs: list[datetime | None] = []
    fact_y: list[float | None] = []
    plan_y: list[float | None] = []
    plan_low_y: list[float | None] = []
    plan_high_y: list[float | None] = []
    roll_y: list[float | None] = []

    dt_x: list[datetime] = []
    dt_y: list[float] = []
    dt_hover: list[str] = []

    prev_dt: datetime | None = None
    low_factor = 1.0 + (STRONG_LAG_THRESHOLD_PCT / 100.0)  # 0.90

    for r in rows:
        cur_dt = datetime.strptime(r["timestamp"], "%Y-%m-%d %H:%M:%S")
        if prev_dt is not None and (cur_dt - prev_dt) > timedelta(hours=1):
            gap_dt = prev_dt + timedelta(minutes=30)
            xs.append(gap_dt)
            fact_y.append(None)
            plan_y.append(None)
            plan_low_y.append(None)
            plan_high_y.append(None)
            roll_y.append(None)

        p_val = float(r["plan_qty"])
        f_val = float(r["fact_qty"])
        xs.append(cur_dt)
        fact_y.append(f_val)
        plan_y.append(p_val)
        plan_low_y.append(round(p_val * low_factor, 1))
        plan_high_y.append(round(p_val * 1.05, 1))
        roll_y.append(float(r["rolling_3h_fact"]))

        if int(r.get("downtime_min", 0)) > 0:
            dt_x.append(cur_dt)
            dt_y.append(f_val)
            reason = r.get("downtime_reasons") or "простой"
            dt_hover.append(
                f"<b>Простой {r['downtime_min']} мин</b><br>"
                f"{r['shift_label']}<br>Причина: {reason}<br>Выпуск: {int(f_val)} шт."
            )

        prev_dt = cur_dt

    fig = go.Figure()

    # Зона плановых значений (верхняя и нижняя границы с заливкой)
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=plan_high_y,
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
            connectgaps=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=plan_low_y,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(34, 197, 94, 0.14)",
            name="Плановая зона (−10% … +5%)",
            hoverinfo="skip",
            connectgaps=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=plan_y,
            mode="lines",
            name="План (шт/ч)",
            line={"color": "#64748B", "width": 1.5, "dash": "dash"},
            connectgaps=False,
            hovertemplate="План: %{y:.0f} шт.<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=fact_y,
            mode="lines+markers",
            name="Фактический выпуск",
            line={"color": COLOR_PRIMARY, "width": 2.4},
            marker={"size": 5},
            connectgaps=False,
            hovertemplate="Факт: %{y:.0f} шт.<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=roll_y,
            mode="lines",
            name="Скользящее среднее (3ч)",
            line={"color": COLOR_ROLLING, "width": 1.8, "dash": "dot"},
            connectgaps=False,
            hovertemplate="Среднее 3ч: %{y:.1f} шт.<extra></extra>",
        )
    )

    if dt_x:
        fig.add_trace(
            go.Scatter(
                x=dt_x,
                y=dt_y,
                mode="markers",
                name="Часы с простоями",
                marker={
                    "color": COLOR_BAD,
                    "size": 10,
                    "symbol": "diamond",
                    "line": {"width": 1, "color": "white"},
                },
                text=dt_hover,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    # Вертикальные выделения крупных простоев (только на компактных окнах <= 96 часов, чтобы не захламлять ось)
    if len(rows) <= 96 and result.downtime_events:
        for ev in result.downtime_events[:8]:
            if ev["duration_min"] >= 30:
                x0 = datetime.strptime(ev["start_ts"], "%Y-%m-%d %H:%M:%S")
                x1 = datetime.strptime(ev["end_ts"], "%Y-%m-%d %H:%M:%S")
                fig.add_vrect(
                    x0=x0,
                    x1=x1,
                    fillcolor="rgba(220, 38, 38, 0.14)",
                    line_width=1,
                    line_color="rgba(220, 38, 38, 0.45)",
                    annotation_text=f"{ev['machine_id']} ({ev['duration_min']}м)",
                    annotation_position="top left",
                    annotation_font_size=10,
                )

    fig.update_xaxes(title_text="Время (timestamp)", tickformat="%d.%m %H:%M")
    return _apply_common_layout(
        fig, "Почасовая динамика выпуска, плановая зона и простои", "Выпуск, шт/ч", height=420
    )


def build_defect_rate_bar(result: AnalyticsResult) -> go.Figure | None:
    """Доля брака (%) с пороговой линией либо структура брака по причинам."""
    if not result.table_rows:
        return None
    df = pd.DataFrame(result.table_rows)

    # Режим 1: структура брака по причинам
    if result.query_spec.group_by == ["defect_reason"] and "defect_share_pct" in df.columns:
        df_plot = df.sort_values("defect_share_pct", ascending=True)
        texts = [
            f"{s:.1f}% ({int(q)} шт.)" for s, q in zip(df_plot["defect_share_pct"], df_plot["defect_qty"])
        ]
        fig = go.Figure(
            go.Bar(
                y=df_plot["defect_reason"],
                x=df_plot["defect_share_pct"],
                orientation="h",
                marker_color=COLOR_BAD,
                text=texts,
                textposition="outside",
                hovertemplate="%{y}: %{x:.1f}% от всего брака<extra></extra>",
            )
        )
        fig.update_layout(xaxis_title="Доля от общего объёма брака, %", hovermode="y unified")
        return _apply_common_layout(fig, "Структура брака по причинам", "")

    # Режим 2: доля брака (%) по сущностям
    if not {"label", "defect_rate_pct"}.issubset(df.columns):
        return None
    df_plot = df.head(16).copy()
    colors = []
    texts = []
    ys = []
    for val in df_plot["defect_rate_pct"]:
        if pd.isna(val):
            ys.append(0.0)
            colors.append(COLOR_PLAN)
            texts.append("н/д")
        else:
            v = float(val)
            ys.append(v)
            colors.append(
                COLOR_BAD if v >= HIGH_DEFECT_THRESHOLD_PCT else (COLOR_WARN if v >= 5.0 else COLOR_PRIMARY)
            )
            texts.append(f"{v:.1f}%")

    fig = go.Figure(
        go.Bar(
            x=df_plot["label"],
            y=ys,
            marker_color=colors,
            text=texts,
            textposition="outside",
            name="Доля брака",
            hovertemplate="%{x}<br>Доля брака: %{text}<extra></extra>",
        )
    )
    fig.add_hline(
        y=HIGH_DEFECT_THRESHOLD_PCT,
        line_dash="dash",
        line_color=COLOR_BAD,
        annotation_text=f"Порог {HIGH_DEFECT_THRESHOLD_PCT:.0f}%",
        annotation_position="top right",
    )
    fig.update_layout(xaxis_tickangle=-25)
    return _apply_common_layout(fig, "Доля брака (%)", "Доля брака, %")


def build_utilization_bar(result: AnalyticsResult) -> go.Figure | None:
    """Загрузка оборудования (%) с выделением недогруженных позиций."""
    df = pd.DataFrame(result.table_rows) if result.table_rows else pd.DataFrame()

    # Если запрос был про журнал простоев (в table_rows события, а не utilization_pct),
    # строим график загрузки по сменам из hourly_rows
    if df.empty or not {"label", "utilization_pct"}.issubset(df.columns):
        if not result.hourly_rows:
            return None
        hdf = pd.DataFrame(result.hourly_rows)
        df_plot = (
            hdf.groupby("shift_label", as_index=False)["utilization_pct"]
            .mean()
            .round(1)
            .rename(columns={"shift_label": "label"})
        )
    else:
        df_plot = df.head(16).copy()

    colors = []
    texts = []
    ys = []
    for val in df_plot["utilization_pct"]:
        if pd.isna(val):
            ys.append(0.0)
            colors.append(COLOR_PLAN)
            texts.append("н/д")
        else:
            v = float(val)
            ys.append(v)
            colors.append(COLOR_BAD if v < 75.0 else (COLOR_WARN if v < 85.0 else COLOR_OK))
            texts.append(f"{v:.1f}%")

    fig = go.Figure(
        go.Bar(
            x=df_plot["label"],
            y=ys,
            marker_color=colors,
            text=texts,
            textposition="outside",
            name="Загрузка",
            hovertemplate="%{x}<br>Загрузка: %{text}<extra></extra>",
        )
    )
    fig.add_hline(
        y=85.0,
        line_dash="dash",
        line_color=COLOR_OK,
        annotation_text="Целевой уровень 85%",
        annotation_position="top right",
    )
    fig.update_layout(xaxis_tickangle=-25, yaxis_range=[0, 108])
    return _apply_common_layout(fig, "Загрузка оборудования (%)", "Загрузка, %")


def build_charts(result: AnalyticsResult) -> list[tuple[str, go.Figure]]:
    """Собирает 1–2 графика строго по списку result.recommended_charts."""
    builders = {
        "plan_fact_bar": build_plan_fact_bar,
        "hourly_line_downtime": build_hourly_line_downtime,
        "defect_rate_bar": build_defect_rate_bar,
        "utilization_bar": build_utilization_bar,
    }
    figures: list[tuple[str, go.Figure]] = []
    for chart_key in result.recommended_charts[:2]:
        fn = builders.get(chart_key)
        if fn is None:
            continue
        fig = fn(result)
        if fig is not None:
            figures.append((chart_key, fig))
    return figures
