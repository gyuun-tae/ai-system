from __future__ import annotations

import json
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Iterable
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import requests

KST = ZoneInfo("Asia/Seoul")
DEFAULT_TIMEOUT = float(os.getenv("API_TIMEOUT_SECONDS", "15"))


@dataclass
class SourceStatus:
    name: str
    mode: str
    observed_date: str | None = None
    updated_at: str | None = None
    message: str = ""
    live: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "observed_date": self.observed_date,
            "updated_at": self.updated_at,
            "message": self.message,
            "live": self.live,
        }


@dataclass
class DataResult:
    values: dict[str, float] = field(default_factory=dict)
    status: SourceStatus = field(default_factory=lambda: SourceStatus("unknown", "fallback"))


SITE_CONFIG: dict[str, dict[str, Any]] = {
    "haepyeong": {
        "label": "해평",
        "dataset_label": "낙동강(해평)",
        "dummy": "예측지점_낙동강(해평)",
        "location": "경북 구미시 해평면 일대",
        "weather_station": "구미",
        "asos_station_id": "279",
        "lat": 36.198,
        "lon": 128.391,
        "aliases": ["해평", "낙동강(해평)", "낙동강 해평", "구미보"],
        "api_site_code_env": "ALGAE_SITE_CODE_HAEPYEONG",
        "nutrient_site_code_env": "NUTRIENT_SITE_CODE_HAEPYEONG",
    },
    "gangjeong": {
        "label": "강정고령",
        "dataset_label": "강정고령",
        "dummy": "예측지점_강정고령",
        "location": "대구 달성군 - 경북 고령군 사이",
        "weather_station": "대구",
        "asos_station_id": "143",
        "lat": 35.841,
        "lon": 128.463,
        "aliases": ["강정고령", "강정·고령", "강정 고령", "강정고령보"],
        "api_site_code_env": "ALGAE_SITE_CODE_GANGJEONG",
        "nutrient_site_code_env": "NUTRIENT_SITE_CODE_GANGJEONG",
    },
    "chilseo": {
        "label": "칠서",
        "dataset_label": "칠서",
        "dummy": "예측지점_칠서",
        "location": "경남 함안군 칠서면 일대",
        "weather_station": "의령군",
        # 의령군은 ASOS가 아닌 관측망일 수 있어 기본 실시간 공급자는 좌표 기반 Open-Meteo입니다.
        "asos_station_id": os.getenv("KMA_ASOS_STATION_CHILSEO", "155"),
        "lat": 35.372,
        "lon": 128.482,
        "aliases": ["칠서", "칠서취수장", "함안 칠서"],
        "api_site_code_env": "ALGAE_SITE_CODE_CHILSEO",
        "nutrient_site_code_env": "NUTRIENT_SITE_CODE_CHILSEO",
    },
}


def now_kst() -> datetime:
    return datetime.now(KST)


def today_kst() -> date:
    return now_kst().date()


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.number)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip().replace(",", "")
    if not text or text.lower() in {"none", "null", "nan", "-", "--"}:
        return None
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        number = float(match.group())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _normalise_key(value: str) -> str:
    return re.sub(r"[^0-9a-z가-힣]", "", value.lower())


def _parse_date(value: Any) -> date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    digits = re.sub(r"\D", "", text)
    candidates = [text]
    if len(digits) >= 8:
        candidates.insert(0, digits[:8])
    for candidate in candidates:
        for fmt in ("%Y%m%d", "%Y-%m-%d", "%Y.%m.%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(candidate, fmt).date()
            except ValueError:
                continue
    return None


def _request_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    response = requests.get(
        url,
        params=params,
        timeout=DEFAULT_TIMEOUT,
        headers={"User-Agent": "Nakdong-Algae-AI/1.0"},
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("API 응답이 JSON 객체가 아닙니다.")
    return payload


def _request_text(url: str) -> str:
    response = requests.get(
        url,
        timeout=DEFAULT_TIMEOUT,
        headers={"User-Agent": "Nakdong-Algae-AI/1.0"},
    )
    response.raise_for_status()
    return response.text


def _records_from_json(payload: Any) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, list):
            dict_items = [item for item in node if isinstance(item, dict)]
            if dict_items:
                results.extend(dict_items)
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            # 단일 관측 레코드처럼 보이면 포함합니다.
            scalar_count = sum(not isinstance(v, (dict, list)) for v in node.values())
            if scalar_count >= 3:
                results.append(node)
            for value in node.values():
                walk(value)

    walk(payload)
    # 중복 객체 제거
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in results:
        signature = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
        if signature not in seen:
            seen.add(signature)
            unique.append(record)
    return unique


def _records_from_xml(text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(text)
    candidates: list[ET.Element] = []
    for element in root.iter():
        tag = element.tag.split("}")[-1].lower()
        if tag in {"item", "row", "record", "data", "result"} and list(element):
            candidates.append(element)
    if not candidates:
        candidates = [element for element in root.iter() if len(list(element)) >= 3]

    records: list[dict[str, Any]] = []
    for element in candidates:
        record: dict[str, Any] = {}
        for child in list(element):
            if list(child):
                continue
            key = child.tag.split("}")[-1]
            record[key] = (child.text or "").strip()
        if record:
            records.append(record)
    return records


def _records_from_response(text: str) -> list[dict[str, Any]]:
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        return _records_from_json(json.loads(text))
    return _records_from_xml(text)


def _find_value(record: dict[str, Any], aliases: Iterable[str]) -> Any:
    normalised = {_normalise_key(str(k)): v for k, v in record.items()}
    for alias in aliases:
        key = _normalise_key(alias)
        if key in normalised:
            return normalised[key]
    # 완전 일치가 없을 때 포함 관계를 한 번 더 확인합니다.
    for alias in aliases:
        key = _normalise_key(alias)
        for candidate, value in normalised.items():
            if key and (key in candidate or candidate in key):
                return value
    return None


def _record_matches_site(record: dict[str, Any], site: dict[str, Any]) -> bool:
    site_value = _find_value(
        record,
        ["지점명", "측정소명", "관측소명", "채수위치", "siteName", "ptNm", "stationName", "wqmnName"],
    )
    if site_value is None:
        return True
    normalised_site = _normalise_key(str(site_value))
    return any(_normalise_key(alias) in normalised_site or normalised_site in _normalise_key(alias) for alias in site["aliases"])


def _format_url_template(template: str, site: dict[str, Any], *, start_date: date, end_date: date, code_env: str) -> str:
    service_key = os.getenv("DATA_GO_KR_SERVICE_KEY", "").strip()
    site_code = os.getenv(code_env, "").strip()
    values = {
        "service_key": service_key,
        "service_key_encoded": quote(service_key, safe="%"),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "start_ymd": start_date.strftime("%Y%m%d"),
        "end_ymd": end_date.strftime("%Y%m%d"),
        "site_code": site_code,
        "site_name": quote(site["label"]),
        "dataset_site_name": quote(site["dataset_label"]),
    }
    try:
        return template.format(**values)
    except KeyError as exc:
        raise ValueError(f"API URL 템플릿의 치환 이름이 잘못되었습니다: {exc}") from exc


def fetch_algae_water(site_key: str) -> DataResult | None:
    """환경부 조류경보제 API를 호출합니다.

    공공데이터포털의 Swagger에서 확인한 호출 URL 전체를 ALGAE_API_URL_TEMPLATE에 넣습니다.
    서비스별 파라미터 이름이 달라질 수 있어 URL 템플릿 방식으로 구성했습니다.
    """
    template = os.getenv("ALGAE_API_URL_TEMPLATE", "").strip()
    service_key = os.getenv("DATA_GO_KR_SERVICE_KEY", "").strip()
    if not template or not service_key:
        return None

    site = SITE_CONFIG[site_key]
    end = today_kst()
    start = end - timedelta(days=int(os.getenv("ALGAE_LOOKBACK_DAYS", "120")))
    url = _format_url_template(template, site, start_date=start, end_date=end, code_env=site["api_site_code_env"])
    text = _request_text(url)
    records = [record for record in _records_from_response(text) if _record_matches_site(record, site)]
    if not records:
        raise ValueError("조류경보제 API에서 해당 지점의 관측자료를 찾지 못했습니다.")

    date_aliases = ["조사일", "측정일", "채수일", "측정일자", "측정년월일", "obsrDe", "mesureDe", "ymd", "date"]
    dated: list[tuple[date, dict[str, Any]]] = []
    for record in records:
        observed = _parse_date(_find_value(record, date_aliases))
        if observed:
            dated.append((observed, record))
    if dated:
        observed_date, record = max(dated, key=lambda pair: pair[0])
    else:
        observed_date, record = end, records[0]

    alias_map: dict[str, list[str]] = {
        "수질_수온_C": ["수온", "waterTemp", "wtemp", "wt", "temp"],
        "수질_pH": ["pH", "ph"],
        "수질_투명도": ["투명도", "transparency", "secchi"],
        "수질_탁도": ["탁도", "turbidity", "turb"],
        "수질_Chl_a_mg_m3": ["클로로필-a", "클로로필a", "chl-a", "chla", "chlorophyll"],
        "유해남조류세포수_cells_mL": ["유해남조류세포수", "남조류세포수", "cells", "cellCnt", "cyanobacteria"],
        "수질_DO_mg_L": ["용존산소", "DO", "dissolvedOxygen"],
        "Microcystis_cells_mL": ["Microcystis", "마이크로시스티스"],
        "Anabaena_cells_mL": ["Anabaena", "아나베나", "Dolichospermum"],
        "Oscillatoria_cells_mL": ["Oscillatoria", "오실라토리아"],
        "Aphanizomenon_cells_mL": ["Aphanizomenon", "아파니조메논"],
    }
    values: dict[str, float] = {}
    for model_field, aliases in alias_map.items():
        number = _to_float(_find_value(record, aliases))
        if number is not None:
            values[model_field] = number
    if not values:
        raise ValueError("조류경보제 API 응답의 수질 필드를 해석하지 못했습니다.")

    return DataResult(
        values=values,
        status=SourceStatus(
            name="국립환경과학원 조류경보제",
            mode="api",
            observed_date=observed_date.isoformat(),
            updated_at=now_kst().isoformat(timespec="seconds"),
            message="공공데이터포털 최신 공개 관측자료",
            live=True,
        ),
    )


def _rolling(values: list[float | None], days: int, *, operation: str) -> float | None:
    clean = [float(value) for value in values[-days:] if value is not None and math.isfinite(float(value))]
    if not clean:
        return None
    if operation == "sum":
        return float(sum(clean))
    return float(sum(clean) / len(clean))


def _weather_features(
    dates: list[str],
    temperatures: list[Any],
    rainfalls: list[Any],
    sunshine_hours: list[Any],
    solar: list[Any],
) -> tuple[dict[str, float], str]:
    rows: list[tuple[str, float | None, float | None, float | None, float | None]] = []
    for row in zip(dates, temperatures, rainfalls, sunshine_hours, solar, strict=False):
        rows.append((row[0], _to_float(row[1]), _to_float(row[2]), _to_float(row[3]), _to_float(row[4])))
    usable = [row for row in rows if any(value is not None for value in row[1:])]
    if not usable:
        raise ValueError("기상 API에 사용할 수 있는 일자료가 없습니다.")
    latest = usable[-1]
    temp_values = [row[1] for row in usable]
    rain_values = [row[2] for row in usable]
    sun_values = [row[3] for row in usable]
    solar_values = [row[4] for row in usable]

    values: dict[str, float] = {}
    direct = {
        "기상_평균기온_C": latest[1],
        "기상_일강수량_mm": latest[2],
        "기상_합계일조시간_hr": latest[3],
        "기상_합계일사량_MJ_m2": latest[4],
    }
    for key, value in direct.items():
        if value is not None:
            values[key] = float(value)
    for days in (3, 7, 14):
        calculations = {
            f"기상_평균기온_{days}일평균_C": _rolling(temp_values, days, operation="mean"),
            f"기상_강수량_{days}일누적_mm": _rolling(rain_values, days, operation="sum"),
            f"기상_일조시간_{days}일평균_hr": _rolling(sun_values, days, operation="mean"),
            f"기상_일사량_{days}일평균_MJ_m2": _rolling(solar_values, days, operation="mean"),
        }
        for key, value in calculations.items():
            if value is not None:
                values[key] = value
    return values, latest[0]


def fetch_open_meteo_weather(site_key: str, anchor_date: date | None = None) -> DataResult:
    site = SITE_CONFIG[site_key]
    end = min(anchor_date or today_kst(), today_kst())
    start = end - timedelta(days=20)
    # 최근 92일 이내면 forecast API가 past weather를 함께 제공하며, 더 오래된 날짜는 archive API를 사용합니다.
    endpoint = (
        "https://api.open-meteo.com/v1/forecast"
        if (today_kst() - end).days <= 90
        else "https://archive-api.open-meteo.com/v1/archive"
    )
    params = {
        "latitude": site["lat"],
        "longitude": site["lon"],
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": "temperature_2m_mean,precipitation_sum,sunshine_duration,shortwave_radiation_sum",
        "timezone": "Asia/Seoul",
    }
    payload = _request_json(endpoint, params)
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise ValueError("Open-Meteo 응답에 daily 자료가 없습니다.")
    sunshine_seconds = daily.get("sunshine_duration") or []
    sunshine_hours = [None if value is None else float(value) / 3600 for value in sunshine_seconds]
    values, observed_date = _weather_features(
        list(daily.get("time") or []),
        list(daily.get("temperature_2m_mean") or []),
        list(daily.get("precipitation_sum") or []),
        sunshine_hours,
        list(daily.get("shortwave_radiation_sum") or []),
    )
    return DataResult(
        values=values,
        status=SourceStatus(
            name="Open-Meteo 좌표 기반 기상",
            mode="api",
            observed_date=observed_date,
            updated_at=now_kst().isoformat(timespec="seconds"),
            message="최근 일자료와 3·7·14일 파생변수를 자동 계산",
            live=True,
        ),
    )


def fetch_kma_asos_weather(site_key: str, anchor_date: date | None = None) -> DataResult:
    service_key = os.getenv("KMA_SERVICE_KEY", "").strip() or os.getenv("DATA_GO_KR_SERVICE_KEY", "").strip()
    if not service_key:
        raise ValueError("KMA_SERVICE_KEY가 설정되지 않았습니다.")
    site = SITE_CONFIG[site_key]
    # 공식 일자료는 전일(D-1)까지 제공됩니다.
    end = min(anchor_date or today_kst(), today_kst() - timedelta(days=1))
    start = end - timedelta(days=20)
    params = {
        "serviceKey": service_key,
        "pageNo": 1,
        "numOfRows": 100,
        "dataType": "JSON",
        "dataCd": "ASOS",
        "dateCd": "DAY",
        "startDt": start.strftime("%Y%m%d"),
        "endDt": end.strftime("%Y%m%d"),
        "stnIds": site["asos_station_id"],
    }
    payload = _request_json("https://apis.data.go.kr/1360000/AsosDalyInfoService/getWthrDataList", params)
    body = (((payload.get("response") or {}).get("body") or {}))
    items = (body.get("items") or {}).get("item") or []
    if isinstance(items, dict):
        items = [items]
    if not items:
        raise ValueError("기상청 ASOS API에서 관측자료를 받지 못했습니다.")
    items = sorted(items, key=lambda item: str(item.get("tm", "")))
    values, observed_date = _weather_features(
        [str(item.get("tm", "")) for item in items],
        [item.get("avgTa") for item in items],
        [item.get("sumRn") for item in items],
        [item.get("sumSsHr") for item in items],
        [item.get("sumGsr") for item in items],
    )
    return DataResult(
        values=values,
        status=SourceStatus(
            name=f"기상청 ASOS ({site['weather_station']})",
            mode="api",
            observed_date=observed_date,
            updated_at=now_kst().isoformat(timespec="seconds"),
            message="공공데이터포털 ASOS 일자료",
            live=True,
        ),
    )


def fetch_weather(site_key: str, anchor_date: date | None = None) -> DataResult:
    provider = os.getenv("WEATHER_PROVIDER", "open_meteo").strip().lower()
    if provider == "kma":
        try:
            return fetch_kma_asos_weather(site_key, anchor_date)
        except Exception as exc:
            result = fetch_open_meteo_weather(site_key, anchor_date)
            result.status.message += f" · 기상청 호출 실패로 대체 사용: {exc}"
            return result
    return fetch_open_meteo_weather(site_key, anchor_date)


def fetch_nutrients(site_key: str, anchor_date: date | None = None) -> DataResult | None:
    """선택적 TN/TP API 연결.

    NUTRIENT_API_URL_TEMPLATE에 호출 URL 전체를 넣으면 JSON/XML에서 최신 TN·TP를 찾아 반영합니다.
    """
    template = os.getenv("NUTRIENT_API_URL_TEMPLATE", "").strip()
    service_key = os.getenv("DATA_GO_KR_SERVICE_KEY", "").strip()
    if not template or not service_key:
        return None
    site = SITE_CONFIG[site_key]
    end = min(anchor_date or today_kst(), today_kst())
    start = end - timedelta(days=int(os.getenv("NUTRIENT_LOOKBACK_DAYS", "365")))
    url = _format_url_template(template, site, start_date=start, end_date=end, code_env=site["nutrient_site_code_env"])
    records = [record for record in _records_from_response(_request_text(url)) if _record_matches_site(record, site)]
    if not records:
        raise ValueError("TN/TP API에서 해당 지점 자료를 찾지 못했습니다.")
    date_aliases = ["조사일", "측정일", "측정일자", "date", "ymd", "wmyr"]
    dated_records = []
    for candidate in records:
        candidate_date = _parse_date(_find_value(candidate, date_aliases))
        if candidate_date and candidate_date <= end:
            dated_records.append((candidate_date, candidate))
    if not dated_records:
        raise ValueError("기준일 이전 TN/TP 자료를 찾지 못했습니다.")
    observed, record = max(dated_records, key=lambda pair: pair[0])
    if (end - observed).days > 14:
        raise ValueError("기준일 이전 14일 이내 TN/TP 자료가 없습니다.")
    values: dict[str, float] = {}
    field_aliases = {
        "TN_mg_L": ["TN", "총질소", "totalNitrogen"],
        "TP_mg_L": ["TP", "총인", "totalPhosphorus"],
        "TNTP_DO_mg_L": ["DO", "용존산소"],
        "TNTP_BOD_mg_L": ["BOD"],
        "TNTP_COD_mg_L": ["COD"],
        "TNTP_SS_mg_L": ["SS", "부유물질"],
        "TNTP_TOC_mg_L": ["TOC"],
        "TNTP_수온_C": ["수온", "waterTemp"],
        "TNTP_수위_m": ["수위", "waterLevel"],
    }
    for field, aliases in field_aliases.items():
        number = _to_float(_find_value(record, aliases))
        if number is not None:
            values[field] = number
    if not values:
        raise ValueError("TN/TP API 응답 필드를 해석하지 못했습니다.")
    return DataResult(
        values=values,
        status=SourceStatus(
            name="수질측정망 TN/TP",
            mode="api",
            observed_date=observed.isoformat() if observed else None,
            updated_at=now_kst().isoformat(timespec="seconds"),
            message="설정된 수질 API의 최신 관측자료",
            live=True,
        ),
    )
