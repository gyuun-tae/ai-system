from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

from data_sources import (  # noqa: E402 - .env를 먼저 읽은 뒤 공급자 설정을 불러옵니다.
    SITE_CONFIG,
    DataResult,
    SourceStatus,
    fetch_algae_water,
    fetch_nutrients,
    fetch_weather,
    now_kst,
    today_kst,
)

MODEL_DIR = BASE_DIR / "model"
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = MODEL_DIR / "algae_extra_trees.joblib"
FEATURE_PATH = MODEL_DIR / "feature_columns.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
FULL_DATA_PATH = DATA_DIR / "C_plus_current_algae_full_train_test.csv"

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

MODEL = joblib.load(MODEL_PATH)
FEATURE_COLUMNS: list[str] = json.loads(FEATURE_PATH.read_text(encoding="utf-8"))
MODEL_METRICS: dict[str, Any] = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
FULL_DATA = pd.read_csv(FULL_DATA_PATH, parse_dates=["조사일"])

SITE_NAME_TO_KEY = {
    "해평": "haepyeong",
    "낙동강(해평)": "haepyeong",
    "강정고령": "gangjeong",
    "칠서": "chilseo",
}

FRONTEND_FEATURE_MAP = {
    "water_temp_C": "수질_수온_C",
    "chl_a_mg_m3": "수질_Chl_a_mg_m3",
    "do_mg_L": "수질_DO_mg_L",
    "turbidity": "수질_탁도",
    "current_harmful_cyanobacteria_cells_mL": "유해남조류세포수_cells_mL",
    "microcystis_cells_mL": "Microcystis_cells_mL",
    "anabaena_cells_mL": "Anabaena_cells_mL",
    "oscillatoria_cells_mL": "Oscillatoria_cells_mL",
    "aphanizomenon_cells_mL": "Aphanizomenon_cells_mL",
    "air_temp_C": "기상_평균기온_C",
    "rainfall_mm": "기상_일강수량_mm",
    "sunshine_hours": "기상_합계일조시간_hr",
    "solar_radiation_MJ_m2": "기상_합계일사량_MJ_m2",
}

SEASON_COLUMNS = {
    "봄": "계절_봄",
    "여름": "계절_여름",
    "가을": "계절_가을",
    "겨울": "계절_겨울",
}


def _finite_number(value: Any, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 값이 숫자가 아닙니다.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} 값이 유한한 숫자가 아닙니다.")
    return number


def _site_key(value: str) -> str:
    key = value.strip()
    if key in SITE_CONFIG:
        return key
    if key in SITE_NAME_TO_KEY:
        return SITE_NAME_TO_KEY[key]
    raise ValueError("지점은 haepyeong, gangjeong, chilseo 중 하나여야 합니다.")


def _reference_row(site_key: str) -> pd.Series:
    dummy = SITE_CONFIG[site_key]["dummy"]
    rows = FULL_DATA[FULL_DATA[dummy] == 1].sort_values("조사일")
    if rows.empty:
        raise ValueError("해당 지점의 기준 데이터가 없습니다.")
    return rows.iloc[-1].copy()


def _season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "겨울"
    if month in (3, 4, 5):
        return "봄"
    if month in (6, 7, 8, 9):
        return "여름"
    return "가을"


def _risk_from_cells(cells: float) -> dict[str, str]:
    # 프로젝트 UI용 구간이며 법정 조류경보 발령기준과는 별개입니다.
    if cells < 1_000:
        return {"label": "정상", "class_name": "normal"}
    if cells < 3_000:
        return {"label": "관심", "class_name": "watch"}
    if cells < 10_000:
        return {"label": "경계", "class_name": "warning"}
    return {"label": "위험", "class_name": "danger"}


def _set_feature(row: pd.Series, feature: str, value: Any) -> None:
    if feature not in row.index or value is None:
        return
    number = float(value)
    if not math.isfinite(number):
        return
    row[feature] = number
    missing_flag = f"{feature}_결측여부"
    if missing_flag in row.index:
        row[missing_flag] = 0


def _apply_values(row: pd.Series, values: dict[str, float]) -> None:
    for feature, value in values.items():
        _set_feature(row, feature, value)


def _fallback_water_result(row: pd.Series) -> DataResult:
    fields = [
        "수질_수온_C",
        "수질_pH",
        "수질_DO_mg_L",
        "수질_투명도",
        "수질_탁도",
        "수질_Chl_a_mg_m3",
        "유해남조류세포수_cells_mL",
        "Microcystis_cells_mL",
        "Anabaena_cells_mL",
        "Oscillatoria_cells_mL",
        "Aphanizomenon_cells_mL",
    ]
    values = {field: float(row[field]) for field in fields if field in row.index and pd.notna(row[field])}
    observed = pd.Timestamp(row["조사일"]).date().isoformat()
    return DataResult(
        values=values,
        status=SourceStatus(
            name="프로젝트 학습 데이터",
            mode="fallback",
            observed_date=observed,
            updated_at=None,
            message="조류경보제 API 키/호출 URL 미설정 또는 호출 실패로 최신 저장값 사용",
            live=False,
        ),
    )


def _fallback_reference_status(row: pd.Series, name: str, message: str) -> SourceStatus:
    return SourceStatus(
        name=name,
        mode="fallback",
        observed_date=pd.Timestamp(row["조사일"]).date().isoformat(),
        message=message,
        live=False,
    )


def _collect_site_data(site_key: str) -> tuple[pd.Series, dict[str, SourceStatus], date]:
    row = _reference_row(site_key)
    sources: dict[str, SourceStatus] = {}

    # 1) 수질·남조류: 공공데이터 API가 설정되면 최신값, 아니면 학습 데이터 최신행
    try:
        water_result = fetch_algae_water(site_key)
    except Exception as exc:
        water_result = None
        water_error = str(exc)
    else:
        water_error = ""
    if water_result is None:
        water_result = _fallback_water_result(row)
        if water_error:
            water_result.status.message += f" · API 오류: {water_error}"
    _apply_values(row, water_result.values)
    sources["water"] = water_result.status

    # 예측 기준일은 현재 날짜이며, 각 입력값의 실제 관측일은 sources로 별도 표시합니다.
    as_of_date = today_kst()

    # 2) 기상: 기본은 키가 필요 없는 좌표 기반 최신 일자료, KMA 설정 시 ASOS 우선
    try:
        weather_result = fetch_weather(site_key, as_of_date)
        _apply_values(row, weather_result.values)
        sources["weather"] = weather_result.status
    except Exception as exc:
        sources["weather"] = _fallback_reference_status(
            row,
            "프로젝트 학습 데이터",
            f"기상 API 호출 실패로 저장값 사용: {exc}",
        )

    # 3) TN/TP: URL 템플릿이 설정된 경우 최신값을 반영
    try:
        nutrient_result = fetch_nutrients(site_key)
    except Exception as exc:
        nutrient_result = None
        nutrient_error = str(exc)
    else:
        nutrient_error = ""
    if nutrient_result is not None:
        _apply_values(row, nutrient_result.values)
        sources["nutrients"] = nutrient_result.status
    else:
        message = "TN/TP API 미설정으로 지점별 최신 저장값 사용"
        if nutrient_error:
            message += f" · API 오류: {nutrient_error}"
        sources["nutrients"] = _fallback_reference_status(row, "프로젝트 학습 데이터", message)

    # 유량은 학습 당시의 표준화 지수 정의를 그대로 유지하기 위해 저장값을 사용합니다.
    # 실제 WAMIS 원자료를 연결하려면 관측소별 학습 평균·표준편차로 같은 지수를 재계산해야 합니다.
    sources["flow"] = _fallback_reference_status(
        row,
        "프로젝트 학습 데이터",
        "유량지수의 학습 기준을 보존하기 위해 지점별 최신 저장값 사용",
    )

    row["연도"] = as_of_date.year
    row["월"] = as_of_date.month
    season = _season_from_month(as_of_date.month)
    for name, column in SEASON_COLUMNS.items():
        row[column] = 1 if name == season else 0
    for config in SITE_CONFIG.values():
        row[config["dummy"]] = 1 if config["dummy"] == SITE_CONFIG[site_key]["dummy"] else 0
    return row, sources, as_of_date


def _prepare_model_input(row: pd.Series) -> pd.DataFrame:
    values: list[float] = []
    for column in FEATURE_COLUMNS:
        value = row.get(column, 0)
        if pd.isna(value):
            value = 0
        values.append(float(value))
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)


def _prediction_interval(x: pd.DataFrame) -> tuple[float, float]:
    x_array = x.to_numpy(dtype=float)
    tree_log_predictions = np.array(
        [max(float(tree.predict(x_array)[0]), 0.0) for tree in MODEL.estimators_],
        dtype=float,
    )
    low = max(float(np.expm1(np.quantile(tree_log_predictions, 0.10))), 0.0)
    high = max(float(np.expm1(np.quantile(tree_log_predictions, 0.90))), 0.0)
    return low, high


def _build_text(predicted: float, current: float, row: pd.Series, risk: dict[str, str]) -> tuple[str, str]:
    if current <= 0:
        trend = "현재값과 직접 비교하기 어렵지만"
    elif predicted >= current * 1.25:
        trend = "현재 관측값보다 증가할 가능성이 있으며"
    elif predicted <= current * 0.75:
        trend = "현재 관측값보다 감소할 가능성이 있으나"
    else:
        trend = "현재와 비슷한 수준이 이어질 가능성이 있으며"

    factors: list[str] = []
    if float(row.get("수질_수온_C", 0)) >= 25:
        factors.append("높은 수온")
    if float(row.get("수질_Chl_a_mg_m3", 0)) >= 20:
        factors.append("높은 클로로필-a")
    if current >= 3_000:
        factors.append("높은 현재 세포수")
    if float(row.get("기상_합계일조시간_hr", 0)) >= 7:
        factors.append("긴 일조시간")
    if float(row.get("기상_일강수량_mm", 0)) <= 1:
        factors.append("적은 강수량")
    factor_text = ", ".join(factors[:3]) if factors else "현재 수질·기상 조건"

    summary = (
        f"AI 모델은 최신 공개자료와 저장 보조변수를 결합해 7일 후 세포수를 약 {predicted:,.0f} cells/mL로 예측했습니다. "
        f"{trend}, {factor_text}이(가) 주요 판단 요인으로 작용했습니다. "
        f"화면 위험 단계는 프로젝트 기준 {risk['label']}입니다."
    )
    action_by_class = {
        "normal": "기본 모니터링을 유지하고 다음 공식 관측값과 예측 변화를 확인합니다.",
        "watch": "수질 관측 주기를 유지하면서 수온·클로로필-a·현재 세포수의 추가 상승 여부를 확인합니다.",
        "warning": "조류 모니터링을 강화하고 정수장 약품 및 취수 대응 절차를 사전 점검합니다.",
        "danger": "즉시 집중 모니터링을 실시하고 정수처리 강화와 관계 기관 대응 체계를 가동합니다.",
    }
    return summary, action_by_class[risk["class_name"]]


def _num(row: pd.Series, key: str, digits: int = 2) -> float:
    value = row.get(key, 0)
    if pd.isna(value):
        return 0.0
    return round(float(value), digits)


def _build_site_response(site_key: str) -> dict[str, Any]:
    row, sources, as_of_date = _collect_site_data(site_key)
    x = _prepare_model_input(row)
    prediction_log = max(float(MODEL.predict(x)[0]), 0.0)
    predicted_cells = max(float(np.expm1(prediction_log)), 0.0)
    low_cells, high_cells = _prediction_interval(x)
    current_cells = _num(row, "유해남조류세포수_cells_mL", 0)
    risk = _risk_from_cells(predicted_cells)
    summary, action = _build_text(predicted_cells, current_cells, row, risk)
    site = SITE_CONFIG[site_key]
    season = _season_from_month(as_of_date.month)

    live_count = sum(status.live for status in sources.values())
    total_count = len(sources)
    if live_count == total_count:
        mode = "live"
    elif live_count > 0:
        mode = "hybrid"
    else:
        mode = "fallback"

    return {
        "site": site["label"],
        "site_key": site_key,
        "location": site["location"],
        "weather_station": site["weather_station"],
        "as_of_date": as_of_date.isoformat(),
        "target_date": (as_of_date + timedelta(days=7)).isoformat(),
        "mode": mode,
        "current": {
            "observed_date": sources["water"].observed_date,
            "cells": round(current_cells),
            "water_temp": _num(row, "수질_수온_C", 2),
            "ph": _num(row, "수질_pH", 2),
            "do": _num(row, "수질_DO_mg_L", 2),
            "transparency": _num(row, "수질_투명도", 2),
            "turbidity": _num(row, "수질_탁도", 2),
            "chla": _num(row, "수질_Chl_a_mg_m3", 2),
            "microcystis": _num(row, "Microcystis_cells_mL", 0),
            "anabaena": _num(row, "Anabaena_cells_mL", 0),
            "oscillatoria": _num(row, "Oscillatoria_cells_mL", 0),
            "aphanizomenon": _num(row, "Aphanizomenon_cells_mL", 0),
        },
        "weather": {
            "observed_date": sources["weather"].observed_date,
            "air_temp": _num(row, "기상_평균기온_C", 2),
            "rain": _num(row, "기상_일강수량_mm", 2),
            "sunshine": _num(row, "기상_합계일조시간_hr", 2),
            "solar": _num(row, "기상_합계일사량_MJ_m2", 3),
            "season": season,
        },
        "prediction": {
            "cells": round(predicted_cells),
            "log1p": prediction_log,
            "interval_low": round(low_cells),
            "interval_high": round(high_cells),
            "interval_note": "트리별 예측값의 10~90% 범위이며 공식 신뢰구간은 아닙니다.",
        },
        "risk": risk,
        "summary": summary,
        "action": action,
        "sources": {name: status.as_dict() for name, status in sources.items()},
        "model": {
            "name": MODEL_METRICS["model"],
            "n_features": MODEL_METRICS["n_features"],
            "r2_log": MODEL_METRICS["r2_log"],
            "data_mode": mode,
        },
        "server_time": now_kst().isoformat(timespec="seconds"),
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model": MODEL_METRICS["model"],
            "features": len(FEATURE_COLUMNS),
            "server_time": now_kst().isoformat(timespec="seconds"),
        }
    )


@app.get("/api/model-info")
def model_info():
    return jsonify(MODEL_METRICS)


@app.get("/api/site/<site_key>")
def site_latest(site_key: str):
    try:
        return jsonify(_build_site_response(_site_key(site_key)))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Latest site prediction failed")
        return jsonify({"error": "최신자료 수집 또는 예측 중 오류가 발생했습니다.", "detail": str(exc)}), 500


@app.post("/api/predict")
def manual_predict():
    """기존 수동 입력 방식도 유지합니다. HTML 기본 화면은 /api/site/<key>를 사용합니다."""
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            raise ValueError("JSON 요청 본문이 필요합니다.")
        site_key = _site_key(str(payload.get("site", "")))
        row = _reference_row(site_key)
        features = payload.get("features") or {}
        if not isinstance(features, dict):
            raise ValueError("features는 JSON 객체여야 합니다.")
        for front_name, model_name in FRONTEND_FEATURE_MAP.items():
            if front_name in features:
                _set_feature(row, model_name, _finite_number(features[front_name], front_name))
        date_text = str(payload.get("observed_date", today_kst().isoformat()))
        observed = datetime.strptime(date_text, "%Y-%m-%d").date()
        row["연도"] = observed.year
        row["월"] = observed.month
        season = str(features.get("season") or _season_from_month(observed.month))
        for name, column in SEASON_COLUMNS.items():
            row[column] = 1 if name == season else 0
        for config in SITE_CONFIG.values():
            row[config["dummy"]] = 1 if config["dummy"] == SITE_CONFIG[site_key]["dummy"] else 0
        x = _prepare_model_input(row)
        prediction_log = max(float(MODEL.predict(x)[0]), 0.0)
        cells = max(float(np.expm1(prediction_log)), 0.0)
        low, high = _prediction_interval(x)
        risk = _risk_from_cells(cells)
        summary, action = _build_text(cells, float(row["유해남조류세포수_cells_mL"]), row, risk)
        return jsonify(
            {
                "site": SITE_CONFIG[site_key]["label"],
                "site_key": site_key,
                "observed_date": observed.isoformat(),
                "target_date": (observed + timedelta(days=7)).isoformat(),
                "prediction": {
                    "cells": round(cells),
                    "log1p": prediction_log,
                    "interval_low": round(low),
                    "interval_high": round(high),
                },
                "risk": risk,
                "summary": summary,
                "action": action,
                "mode": "manual",
            }
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Manual prediction failed")
        return jsonify({"error": "예측 처리 중 오류가 발생했습니다.", "detail": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
