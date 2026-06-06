from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

SEASON_COLUMNS = {"봄": "계절_봄", "여름": "계절_여름", "가을": "계절_가을", "겨울": "계절_겨울"}
SITE_DUMMIES = {
    "haepyeong": "예측지점_낙동강(해평)",
    "gangjeong": "예측지점_강정고령",
    "chilseo": "예측지점_칠서",
}


def season_from_month(month: int) -> str:
    if month in (12, 1, 2): return "겨울"
    if month in (3, 4, 5): return "봄"
    if month in (6, 7, 8, 9): return "여름"
    return "가을"


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def set_feature(row: pd.Series, feature: str, value: Any) -> None:
    """노트북의 최종 전처리 규칙에 맞춰 원본값, log1p, 결측 indicator를 함께 갱신한다."""
    if feature not in row.index:
        return
    number = finite_number(value)
    is_missing = number is None
    if not is_missing:
        row[feature] = number
        log_col = f"{feature}_log1p"
        if log_col in row.index:
            row[log_col] = float(np.log1p(max(number, 0.0)))
    for suffix in ("_결측여부", "_원자료결측", "_원자료값없음", "_분석중"):
        flag = f"{feature}{suffix}"
        if flag in row.index:
            row[flag] = 1 if is_missing else 0


def apply_values(row: pd.Series, values: dict[str, float]) -> None:
    for feature, value in values.items():
        set_feature(row, feature, value)


def apply_calendar_and_site(row: pd.Series, site_key: str, base_date: pd.Timestamp) -> None:
    if "연도" in row.index: row["연도"] = int(base_date.year)
    if "월" in row.index: row["월"] = int(base_date.month)
    season = season_from_month(int(base_date.month))
    for name, col in SEASON_COLUMNS.items():
        if col in row.index: row[col] = 1 if name == season else 0
    for key, col in SITE_DUMMIES.items():
        if col in row.index: row[col] = 1 if key == site_key else 0


def finalize_input(row: pd.Series, feature_columns: list[str]) -> pd.DataFrame:
    """노트북 final_preprocessing의 train 중앙값 대체 및 학습 컬럼 정렬을 재현한다."""
    medians_path = MODEL_DIR / "numeric_medians.json"
    medians = json.loads(medians_path.read_text(encoding="utf-8")) if medians_path.exists() else {}
    values: list[float] = []
    for col in feature_columns:
        value = finite_number(row.get(col))
        if value is None:
            value = finite_number(medians.get(col))
        values.append(0.0 if value is None else value)
    return pd.DataFrame([values], columns=feature_columns)


def flow_features_from_daily(
    station_daily: pd.DataFrame,
    site_key: str,
    anchor_date: pd.Timestamp,
) -> dict[str, float]:
    """노트북 flow_data_preprocessing과 같은 log1p→관측소 z-score→지점 평균→lag/rolling 처리."""
    stats_path = MODEL_DIR / "flow_station_stats.json"
    if not stats_path.exists() or station_daily.empty:
        return {}
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    candidate_map = {
        "chilseo": ["함안군(계내리)", "창녕군(청암리)"],
        "gangjeong": ["대구시(사문진교)", "대구시(강창교)", "고령군(고령교)"],
        "haepyeong": ["칠곡군(호국의다리)", "구미시(구미대교)", "성주군(성주대교)"],
    }
    df = station_daily.copy()
    df["날짜"] = pd.to_datetime(df["날짜"], errors="coerce")
    df["유량"] = pd.to_numeric(df["유량"], errors="coerce")
    df = df[df["관측소"].isin(candidate_map[site_key]) & (df["날짜"] <= anchor_date)].dropna(subset=["날짜", "유량"])
    if df.empty: return {}
    def z(row):
        s = stats.get(str(row["관측소"]))
        if not s or not s.get("std"): return np.nan
        return (np.log1p(max(float(row["유량"]), 0.0)) - float(s["mean"])) / float(s["std"])
    df["유량_z"] = df.apply(z, axis=1)
    daily = df.groupby("날짜", as_index=False).agg(
        유량지수=("유량_z", "mean"),
        유량_후보관측소수=("관측소", "nunique"),
        유량_평균유량=("유량", "mean"),
        유량_중앙값유량=("유량", "median"),
        유량_최대유량=("유량", "max"),
        유량_최소유량=("유량", "min"),
    ).sort_values("날짜")
    if daily.empty: return {}
    for lag in (1, 3, 7, 14): daily[f"유량지수_lag{lag}"] = daily["유량지수"].shift(lag)
    for window in (3, 7, 14):
        daily[f"유량지수_{window}일평균"] = daily["유량지수"].rolling(window, min_periods=1).mean()
        daily[f"유량지수_{window}일최대"] = daily["유량지수"].rolling(window, min_periods=1).max()
    last = daily.iloc[-1]
    return {col: float(last[col]) for col in daily.columns if col != "날짜" and pd.notna(last[col])}
