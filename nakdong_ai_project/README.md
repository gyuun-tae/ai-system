# 낙동강 유해남조류 1주일 조기 예측 AI — 최신자료 연동판

이 프로젝트는 기존 Extra Trees 회귀 모델과 HTML 대시보드를 유지하면서, 서버가 최신 공개자료를 가져와 모델 입력값에 반영하도록 수정한 버전입니다.

## 데이터 연결 방식

| 항목 | 기본 동작 | API 설정 후 |
|---|---|---|
| 기온·강수·일조·일사 | Open-Meteo 좌표 기반 최신 일자료 자동 연결 | `WEATHER_PROVIDER=kma`로 기상청 ASOS 사용 가능 |
| 수온·pH·탁도·Chl-a·유해남조류 | 프로젝트 CSV의 지점별 최신 저장값 | 국립환경과학원 조류경보제 API 최신 공개 관측값 |
| TN·TP | 프로젝트 CSV의 지점별 최신 저장값 | 설정한 수질측정망 API 최신값 |
| 유량지수 | 프로젝트 CSV의 지점별 최신 저장값 | 현재는 학습 당시 표준화 정의를 유지하기 위해 저장값 사용 |

수질과 남조류는 현장에서 채수·분석한 뒤 공개되므로 초 단위 센서값이 아니라 **가장 최근 공개된 공식 관측값**입니다.

---

## 1. 바로 실행하기

압축을 풀고 프로젝트 폴더의 `setup_and_run.bat`을 더블클릭합니다.

또는 VS Code 터미널에서:

```powershell
cd "프로젝트가_있는_경로\nakdong_ai_project"
cmd /c setup_and_run.bat
```

서버가 실행되면 브라우저에서 아래 주소로 접속합니다.

```text
http://127.0.0.1:5000
```

`setup_and_run.bat`은 다음 작업을 자동으로 수행합니다.

1. `.venv` 생성
2. `.env.example`을 `.env`로 복사
3. 필요한 라이브러리 설치
4. Flask 서버 실행

기본 상태에서도 Open-Meteo 기상자료는 인터넷만 연결되어 있으면 자동으로 갱신됩니다.

---

## 2. 환경부 조류경보제 API 연결하기

### 준비

1. 공공데이터포털에서 **국립환경과학원 조류경보제 조회서비스** 활용신청
2. 일반 인증키의 **Decoding 키** 확인
3. 해당 API의 Swagger 화면에서 실제 호출 URL 확인

### `.env` 수정

프로젝트 폴더의 `.env`를 열어 다음 값을 입력합니다.

```env
DATA_GO_KR_SERVICE_KEY=발급받은_Decoding_인증키

ALGAE_API_URL_TEMPLATE=Swagger에서_확인한_호출_URL_전체
ALGAE_SITE_CODE_HAEPYEONG=해평_지점코드
ALGAE_SITE_CODE_GANGJEONG=강정고령_지점코드
ALGAE_SITE_CODE_CHILSEO=칠서_지점코드
```

URL 안에서 날짜·키·지점코드는 다음 치환값을 사용할 수 있습니다.

```text
{service_key}
{service_key_encoded}
{start_date}   예: 2026-05-01
{end_date}     예: 2026-06-06
{start_ymd}    예: 20260501
{end_ymd}      예: 20260606
{site_code}
{site_name}
{dataset_site_name}
```

예시는 형식만 보여주는 것이며, 실제 경로와 파라미터 이름은 Swagger가 생성한 호출 URL에 맞춰야 합니다.

```env
ALGAE_API_URL_TEMPLATE=https://apis.data.go.kr/실제서비스/실제기능?serviceKey={service_key_encoded}&startDate={start_ymd}&endDate={end_ymd}&siteCode={site_code}
```

API를 설정하지 않거나 호출에 실패하면 서버가 중단되지 않고 CSV 최신 저장값으로 자동 전환됩니다. 화면 상단에는 실제 사용 중인 자료 출처와 관측일이 표시됩니다.

---

## 3. 기상청 ASOS로 변경하기

공공데이터포털에서 **기상청 지상(종관, ASOS) 일자료 조회서비스**를 신청한 후 `.env`를 다음처럼 수정합니다.

```env
WEATHER_PROVIDER=kma
KMA_SERVICE_KEY=발급받은_Decoding_인증키
```

기상청 호출이 실패하면 Open-Meteo로 자동 전환됩니다.

---

## 4. TN/TP API 연결하기

수질측정망 API의 Swagger 호출 URL을 확인한 후 `.env`에 입력합니다.

```env
NUTRIENT_API_URL_TEMPLATE=실제_호출_URL_템플릿
NUTRIENT_SITE_CODE_HAEPYEONG=해평과_연결할_수질측정망코드
NUTRIENT_SITE_CODE_GANGJEONG=강정고령과_연결할_수질측정망코드
NUTRIENT_SITE_CODE_CHILSEO=칠서와_연결할_수질측정망코드
```

응답의 TN, TP, DO, BOD, COD, SS, TOC, 수온, 수위 중 확인되는 항목을 자동 반영합니다.

---

## 5. 새 API 구조

### 최신자료 수집 + 예측

```http
GET /api/site/haepyeong
GET /api/site/gangjeong
GET /api/site/chilseo
```

응답 예시:

```json
{
  "site": "해평",
  "mode": "hybrid",
  "as_of_date": "2026-06-06",
  "target_date": "2026-06-13",
  "current": {
    "observed_date": "2026-06-01",
    "cells": 1120,
    "water_temp": 23.0
  },
  "weather": {
    "observed_date": "2026-06-06",
    "air_temp": 25.4,
    "rain": 0.0
  },
  "prediction": {
    "cells": 2341,
    "interval_low": 236,
    "interval_high": 28047
  },
  "sources": {
    "water": {"name": "국립환경과학원 조류경보제", "live": true},
    "weather": {"name": "Open-Meteo 좌표 기반 기상", "live": true},
    "flow": {"name": "프로젝트 학습 데이터", "live": false}
  }
}
```

### 기존 수동 입력 예측

기존 `POST /api/predict`도 남겨 두었습니다. 다만 현재 HTML은 `GET /api/site/<지점>`을 사용합니다.

---

## 6. 화면에서 확인할 부분

- **전체 최신 API**: 수질·기상·보조자료가 모두 API
- **최신 API + 저장 보조변수**: 일부 최신 API, 일부 학습 데이터 보완
- **저장 데이터**: 외부 API 호출이 모두 실패하거나 설정되지 않음

상단의 `↻ 새로고침` 버튼을 누르면 해당 지점의 API를 다시 호출하고 예측을 갱신합니다.

---

## 7. 중요한 한계

현재 모델은 115개 입력변수로 학습되었습니다. 모든 변수를 동일한 시각에 제공하는 단일 실시간 API는 없으므로, 이 프로젝트는 각 기관의 **가장 최근 공개자료**를 결합합니다.

특히 유량지수는 여러 관측소 유량을 `log1p → 관측소별 z-score → 지점별 평균`으로 만든 학습용 변수입니다. WAMIS 원유량을 단순히 넣으면 학습 당시 정의와 달라지므로 현재 버전에서는 저장된 유량지수를 유지합니다. 완전한 실시간 유량 연결을 하려면 학습 때 사용한 관측소별 평균·표준편차와 관측소 매핑표가 추가로 필요합니다.
