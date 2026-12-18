# 미국 ETF 분·시간봉 수집 (SOXX · SOXL)

`autotrader intraday` 는 미국 ETF의 **1분 ~ 1시간 단위 시세(OHLCV, 종가 포함)** 를 받아 종목·간격·소스별 파일로 저장합니다.
기본 종목은 SOXX(반도체 지수 ETF)와 SOXL(반도체 3배 레버리지 ETF)이고, `--symbols` 로 아무 미국 종목이나 받을 수 있습니다.

## 1. 빠른 시작

```bash
pip install -e .                                   # 처음 한 번
autotrader intraday --interval 1h                  # SOXX·SOXL 1시간봉, 최근 2년(Yahoo) → data/intraday/
autotrader intraday --interval 10m                 # 10분봉, 최근 60일(Yahoo 5분봉 2개씩 묶음)
autotrader intraday --interval 1m                  # 1분봉, 최근 30일(Yahoo)
autotrader intraday --interval 1m --close-only     # 종가 열만 저장
autotrader intraday --interval 5m --no-rth         # 5분봉, 프리·애프터마켓 포함(최근 60일)

# Alpaca(무료 계정 키 필요): 2016년경부터의 시간봉
autotrader intraday --source alpaca --interval 1h --start 2016-01-01

# Alpha Vantage(유료 플랜 키): 2016년 이전 시간봉(SOXX 2001-07~, SOXL 2010-03~)
autotrader intraday --source alphavantage --interval 1h --end 2015-12-31 --av-rpm 75
```

저장소에는 2026-12-10 장 마감까지 받은 파일이 들어 있습니다.

| 파일 | 기간 | 봉 개수 |
|---|---|---:|
| **`data/intraday/SOXX_1m_alpaca.csv`** | **2025-12-18 ~ 2026-12-17 (251거래일, 결측 0)** — 매일 자동 추가 | 97,530 |
| **`data/intraday/SOXL_1m_alpaca.csv`** | **2025-12-18 ~ 2026-12-17 (251거래일, 결측 0)** — 매일 자동 추가 | 97,530 |
| **`data/intraday/SOXX_1h_alpaca.csv`** | **2016-01-04 ~ 2026-12-17 (2,756거래일, 결측 0)** — 매일 자동 추가 | 19,226 |
| **`data/intraday/SOXL_1h_alpaca.csv`** | **2016-01-04 ~ 2026-12-17 (2,756거래일, 결측 0)** — 매일 자동 추가 | 19,226 |
| `data/intraday/SOXX_1h_yahoo.csv` | 2024-12-11 ~ 2026-12-10 (501거래일) | 3,478 |
| `data/intraday/SOXL_1h_yahoo.csv` | 2024-12-11 ~ 2026-12-10 (501거래일) | 3,477 |
| `data/intraday/SOXX_10m_yahoo.csv` | 2026-10-12 ~ 2026-12-10 (43거래일) | 1,659 |
| `data/intraday/SOXL_10m_yahoo.csv` | 2026-10-12 ~ 2026-12-10 (43거래일) | 1,658 |
| `data/intraday/SOXX_1m_yahoo.csv` | 2026-11-11 ~ 2026-12-10 (21거래일) | 8,010 |
| `data/intraday/SOXL_1m_yahoo.csv` | 2026-11-11 ~ 2026-12-10 (21거래일) | 7,996 |

### 시간봉을 길게(10~25년) 받으려면

| 구간 | 소스 | 비용·시간 |
|---|---|---|
| 최근 2년 | Yahoo | 키 불필요, 즉시 |
| **2016 ~ 현재** | **Alpaca** | 무료 키, 종목당 1~2분 |
| **상장일 ~ 2015** (SOXX 2001-07~, SOXL 2010-03~) | **Alpha Vantage** | **유료 플랜 필요**(무료 키는 과거 달 조회가 막힘, 2026-12 확인). 한 달치 = 1회 요청, SOXX 174개월 + SOXL 70개월 = 244회 → 분당 75회 플랜이면 몇 분 |

- **SOXL 은 2010-03-11 상장**이라 어떤 소스로도 그 이전 데이터는 없습니다(SOXX 는 2001-07-13 상장).
- Yahoo 는 730일보다 오래된 1시간봉 요청을 거부합니다(확인함).
- Alpaca 시간봉과 Yahoo 시간봉이 겹치는 2년(약 3,480개)을 비교하면 종가 차이 중앙값 0.003% 이하, 99%가 0.05% 이내였습니다.
  큰 차이는 Yahoo 쪽 결측일(2026-01-30)뿐이라, 겹치는 구간은 Alpaca 파일을 쓰는 것이 낫습니다.

## 2. 데이터 소스 비교

| 소스 | 준비물 | 1분봉 | 10분봉 | 1시간봉 | 특징 |
|---|---|---|---|---|---|
| **Yahoo Finance** (기본) | 없음 | 최근 **30일** | 최근 60일 | 최근 **730일** | 2·5·15·30분봉도 최근 60일. 비공식 엔드포인트라 예고 없이 바뀌거나 막힐 수 있음(개인 연구용) |
| **Alpaca** | 무료 계정 API 키 | **2016년경~** | 2016년경~ | 2016년경~ | 무료(Basic) 플랜도 최근 15분을 뺀 SIP(전 거래소 통합) 과거 시세를 유료와 똑같이 제공. 분당 200회 |
| **Alpha Vantage** | **유료 플랜** 키(무료 키는 최근 데이터만) | **2000-01~** | 2000-01~ | 2000-01~ | 한 요청 = 한 종목·한 달치. 받은 달은 건너뛰고 이어받기 |
| **TradingView** | 유료 플랜(Essential 이상)의 차트 데이터 내보내기 | 차트에 불러온 만큼 | 〃 | 〃 | 공식 시세 API가 없음 → 내보낸 CSV를 같은 형식으로 변환 |

- **긴 분봉 이력이 필요하면 Alpaca** 가 사실상 유일한 무료 경로입니다. Yahoo 1분봉은 30일까지만 주므로,
  같은 명령을 주기적으로 실행하면 기존 파일에 합쳐 이력이 계속 쌓입니다(아래 5절).
- TradingView 비공식 라이브러리(tvDatafeed 등 웹소켓 방식)는 약관 위반 소지가 있고 5,000봉 제한이 있어 넣지 않았습니다.

## 3. 파일 형식

```
datetime,datetime_kst,open,high,low,close,volume
2026-12-10 09:30:00,2026-12-10 23:30:00,34.44,37.35,32.87,33.47,166900073
```

- `datetime`: **뉴욕 현지시각, 봉 시작 시각**. `datetime_kst`: 같은 순간의 **한국 시각**
  (뉴욕이 표준시인 11~3월은 +14시간, 서머타임인 3~11월은 +13시간). 둘 다 엑셀에서 날짜·시각으로 바로 인식됩니다.
- 예전 파일의 `2026-12-10 09:30:00-05:00` 처럼 붙어 있던 `-05:00` 은 틀린 값이 아니라 **UTC(세계 표준시)와의 시차**였습니다
  (뉴욕 표준시 = UTC−5시간, 서머타임 = UTC−4시간). 엑셀이 날짜로 인식하지 못해 지금 형식으로 바꿨고, `load_bars` 는 두 형식 모두 읽습니다.
- 1시간봉은 **09:30 기준 칸**입니다: 09:30, 10:30, …, 14:30, **15:30(마지막 30분)** → 정규장 하루 7개, 조기폐장일 4개.
  Alpaca 기본 1시간봉은 정시(09:00 봉에 프리마켓 30분 포함) 기준이라, 정규장 모드에서는 30분봉을 받아 같은 칸으로 다시 묶습니다.
- 가격은 **주식분할 반영, 배당 미반영**입니다(Yahoo 기준에 Alpaca는 `--adjustment split`, Alpha Vantage는
  원가격을 받아 Yahoo 분할 이력으로 직접 맞춤 — 세 소스를 이어 붙여도 같은 기준).
  SOXX는 2024-03-07·2026-11-05 에 3:1, SOXL은 2015-05-20 에 4:1, 2021-03-02 에 15:1 분할이 있었고 모두 반영돼 있습니다.
  그래서 SOXL 2015년 이전 가격은 당시 실제 거래가격 ÷ 60 으로 보입니다.
- 10분봉은 Yahoo 5분봉 두 개를 09:30 기준 칸으로 묶은 것입니다(1분봉을 묶은 값과 종가·고가·거래량이 모두 일치함을 확인).
- 마지막 1시간봉의 종가는 15:59대 마지막 체결가라, 공식 종가(16:00 종가 단일가)와 보통 0.5% 이내로 다릅니다(급등락일은 더 클 수 있음).
- 진행 중인(아직 끝나지 않은) 봉은 저장하지 않습니다.
- 읽기: `from autotrader.data.intraday import load_bars; df = load_bars("data/intraday/SOXL_1h_yahoo.csv")`

## 4. 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--source` | `yahoo` | `yahoo` · `alpaca` · `alphavantage` · `tradingview` |
| `--symbols` | `SOXX SOXL` | 여러 종목 공백 구분 |
| `--interval` | `1h` | `1m 2m 5m 10m 15m 30m 1h` (Alpaca·Alpha Vantage는 2m 없음) |
| `--start` / `--end` | 소스가 주는 최대 구간 / 현재 | 뉴욕 시각 `YYYY-MM-DD[ HH:MM]`. 날짜만 준 `--end` 는 그날 포함 |
| `--rth` / `--no-rth` | `--rth` | 정규장(09:30~16:00, 조기폐장일 13:00)만 / 프리·애프터마켓 포함 |
| `--feed` | `sip` | Alpaca: `sip`(통합시세) · `iex`(IEX 한 곳, 거래량이 작게 잡힘) |
| `--adjustment` | `split` | Alpaca: `raw` · `split` · `dividend` · `all` |
| `--av-rpm` | `5` | Alpha Vantage 분당 요청 수(유료 플랜이면 75 등으로 올림) |
| `--format` | `csv` | `csv` · `parquet`(용량 약 절반, 읽기 빠름 — 긴 분봉 권장) |
| `--close-only` | 꺼짐 | 종가 열만 저장 |
| `--no-merge` | 꺼짐 | 기존 파일과 합치지 않고 덮어쓰기 |
| `--out` | `data/intraday` | 저장 폴더. 파일명은 `{종목}_{간격}_{소스}.{형식}` |

실행 결과에는 정규장 기준으로 **빠진 봉 수**가 함께 나옵니다. Yahoo 원천 데이터에는 조기폐장일 마지막 30분(12:30 봉)이
비어 있고, 2026-01-30·02-02 처럼 하루 대부분이 빠진 날도 있습니다(재요청해도 같음). 빈칸을 채우려면 같은 기간을 Alpaca로 받으세요.

## 5. Alpaca 준비

1. [alpaca.markets](https://alpaca.markets) 가입 → 대시보드 **API Keys** 에서 키 발급(Paper 계정 키로도 시세 조회 가능).
2. `.env` 에 입력:
   ```
   APCA_API_KEY_ID=...
   APCA_API_SECRET_KEY=...
   ```
3. 수집:
   ```bash
   autotrader intraday --source alpaca --interval 1m --start 2016-01-01 --format parquet   # 종목당 수 분
   autotrader intraday --source alpaca --interval 1h --start 2016-01-01                    # 09:30 기준 시간봉
   ```
- 1분봉 10년치는 종목당 약 100만 행입니다. CSV로는 60MB 안팎이라 `--format parquet` 을 권장하며,
  `data/intraday/*_alpaca.*` 는 `.gitignore` 로 커밋에서 제외됩니다.
- 무료 플랜은 최근 15분 SIP 시세를 조회할 수 없어 종료 시각을 자동으로 16분 전으로 당깁니다.
  그래도 403 오류가 나면 `--feed iex` 로 받을 수 있습니다(단, IEX 한 거래소의 체결만 집계됨).

## 6. Alpha Vantage (2016년 이전 시간봉)

1. **무료 키로는 안 됩니다.** 2026-12 에 무료 키로 시험하니 과거 달(`month`) 조회는 옵션을 줄여도
   "This is a premium endpoint"(유료 전용)로 거절됐습니다. 무료 키로는 최근 데이터만 받을 수 있어 Alpaca 가 낫습니다.
2. [유료 플랜](https://www.alphavantage.co/premium/)(분당 75회 플랜이 월 약 50달러로 알려져 있음, 가입 전 확인) 키를 `.env` 의
   `ALPHAVANTAGE_API_KEY` 에 넣고 수집(2015년까지만 받고 2016년 이후는 Alpaca 로):
   ```bash
   autotrader intraday --source alphavantage --interval 1h --end 2015-12-31 --av-rpm 75
   ```
- 한 요청에 한 종목·한 달치를 받습니다(정규장 30분봉 → 09:30 기준 1시간봉으로 묶음). 시작은 자동으로 상장 월입니다.
- 요청 한도에 걸리면 **받은 데까지 저장하고 멈춥니다.** 같은 명령을 다시 실행하면 이미 받은 달은 건너뛰고 이어 받습니다.
  유료 전용 거절은 기다려도 풀리지 않으므로 이어받기 대신 오류로 끝납니다.
- 응답 형식·시각 기준(봉 시작 시각, 미국 동부시각)은 Alpha Vantage 공개 데모 응답으로 확인했습니다.
  유료 키로 실제 SOXX·SOXL 을 받아 보지는 못했습니다.

## 7. TradingView 내보낸 CSV 변환

1. TradingView 차트에서 종목(예: `AMEX:SOXL`)과 간격(1분 등)을 고르고, 필요한 과거까지 차트를 왼쪽으로 스크롤해 불러옵니다.
2. 차트 메뉴 → **Export chart data…** → 시간 형식 ISO 또는 UNIX 아무거나 → CSV 저장.
3. 변환:
   ```bash
   autotrader intraday --source tradingview --symbols SOXX SOXL --interval 1m \
       --file ~/Downloads/AMEX_SOXX_1.csv ~/Downloads/AMEX_SOXL_1.csv
   ```
   → `data/intraday/SOXX_1m_tradingview.csv` 등. 내보내기의 지표 열은 버리고 OHLCV만 씁니다.

## 8. 매일 자동 추가 (GitHub Actions)

`.github/workflows/intraday_update.yml` 이 **평일 22:37 UTC**(뉴욕 장 마감 1시간 반쯤 뒤, 한국 다음 날 07:37)에 실행되어
SOXX·SOXL·QQQ 의 그날 정규장 **1분봉·1시간봉과 공식 일봉**을 Alpaca 에서 받아 `data/intraday/*_alpaca.csv` 에 이어 붙이고 커밋합니다.

- 일봉(`*_1d_alpaca.csv`)의 시가·종가는 개장·마감 단일가(공식 값)입니다. 1분봉으로 묶은 하루 고가·저가는 일봉과 같지만, 종가는 마감 단일가 때문에 몇 센트 다를 수 있습니다.
- **U1 밤 알림**(예약 작업)이 다음 날 아침 이 파일을 기본 브랜치에서 읽어 전일 SOXX·QQQ 시세와 어제 SOXL 기준가 도달 시각을 씁니다. 자동 갱신이 멈추면 알림은 웹 시세표로 돌아가고 그렇게 밝힙니다.

- 휴장일에는 새 봉이 없어 커밋하지 않습니다. 며칠 실행이 빠져도 파일의 마지막 날부터 받으므로 빈틈이 생기지 않습니다(`--update`).
- 준비(한 번만):
  1. 저장소 **Settings → Secrets and variables → Actions → New repository secret** 에
     `APCA_API_KEY_ID`(Key), `APCA_API_SECRET_KEY`(Secret) 두 개를 등록합니다. 저장소가 공개여도 Secrets 값은 공개되지 않습니다.
  2. 이 워크플로 파일이 **기본 브랜치**에 있어야 스케줄이 돕니다(GitHub 규칙).
  3. 바로 확인하려면 **Actions → intraday-update → Run workflow** 로 수동 실행합니다.
- 실패하면(키 만료·재발급 등) GitHub 이 저장소 주인에게 실패 메일을 보냅니다. Alpaca 키를 재발급하면 Secrets 도 바꿔 주세요.
- 직접 실행: `autotrader intraday --source alpaca --interval 1m --update` (장중에 실행해 반쪽 날이 들어가도, 다음 실행이 그날을 다시 받아 채웁니다)

## 9. 전략 계산에서 쓰기

```python
from autotrader.data.intraday import minute_bars

m1 = minute_bars("SOXL")                                       # 저장된 1분봉 전체(뉴욕 시각 인덱스, 정규장)
m5 = minute_bars("SOXL", "2026-12-01", "2026-12-17", "5m")     # 기간 자르기 + 5분봉으로 묶기(09:30 기준)
h1 = minute_bars("SOXX", interval="1h")                        # 1분봉 → 1시간봉
```
- Alpaca 1분봉 파일을 우선 쓰고, 없으면 Yahoo 1분봉을 씁니다. 열: open, high, low, close, volume.
- 마지막 봉이 5영업일보다 오래되면 경고 로그를 남깁니다(자동 갱신이 멈췄는지 확인용).
- 2016년부터의 긴 시간봉은 `load_bars("data/intraday/SOXL_1h_alpaca.csv")`, 공식 일봉은 `load_bars("data/intraday/SOXX_1d_alpaca.csv")` 로 읽습니다.
