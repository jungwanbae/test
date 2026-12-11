# 미국 ETF 분·시간봉 수집 (SOXX · SOXL)

`autotrader intraday` 는 미국 ETF의 **1분 ~ 1시간 단위 시세와 일봉(OHLCV, 종가 포함)** 을 받아 종목·간격·소스별 파일로 저장합니다.
기본 종목은 SOXX(반도체 지수 ETF)와 SOXL(반도체 3배 레버리지 ETF)이고, `--symbols` 로 아무 미국 종목이나 받을 수 있습니다.

## 1. 빠른 시작

```bash
pip install -e .                                   # 처음 한 번
autotrader intraday --interval 1d                  # SOXX·SOXL 일봉, 상장일부터 전체(Yahoo) → data/intraday/
autotrader intraday --interval 1h                  # 1시간봉, 최근 2년(Yahoo)
autotrader intraday --interval 10m                 # 10분봉, 최근 60일(Yahoo 5분봉 2개씩 묶음)
autotrader intraday --interval 1m                  # 1분봉, 최근 30일(Yahoo)
autotrader intraday --interval 1m --close-only     # 종가 열만 저장
autotrader intraday --interval 5m --no-rth         # 5분봉, 프리·애프터마켓 포함(최근 60일)

# Alpaca(무료 계정 키 필요): 2016년경부터의 1분봉 전체
autotrader intraday --source alpaca --interval 1m --start 2016-01-01 --format parquet
```

저장소에는 2026-12-10 장 마감까지 받은 Yahoo 파일이 들어 있습니다.

| 파일 | 기간 | 봉 개수 |
|---|---|---:|
| `data/intraday/SOXX_1d_yahoo.csv` | **2001-07-13**(상장일) ~ 2026-12-10 (25.4년) | 6,391 |
| `data/intraday/SOXL_1d_yahoo.csv` | **2010-03-11**(상장일) ~ 2026-12-10 (16.7년) | 4,215 |
| `data/intraday/SOXX_1h_yahoo.csv` | 2024-12-11 ~ 2026-12-10 (501거래일) | 3,478 |
| `data/intraday/SOXL_1h_yahoo.csv` | 2024-12-11 ~ 2026-12-10 (501거래일) | 3,477 |
| `data/intraday/SOXX_10m_yahoo.csv` | 2026-10-12 ~ 2026-12-10 (43거래일) | 1,659 |
| `data/intraday/SOXL_10m_yahoo.csv` | 2026-10-12 ~ 2026-12-10 (43거래일) | 1,658 |
| `data/intraday/SOXX_1m_yahoo.csv` | 2026-11-11 ~ 2026-12-10 (21거래일) | 8,010 |
| `data/intraday/SOXL_1m_yahoo.csv` | 2026-11-11 ~ 2026-12-10 (21거래일) | 7,996 |

### 20년 이상 장기 데이터는?

- **SOXL 은 2010-03-11 상장**이라 어떤 소스로도 그 이전 데이터는 없습니다(SOXX 는 2001-07-13 상장).
- **무료·키 없이** 20년 이상 받을 수 있는 것은 **일봉뿐**입니다(위 `*_1d_yahoo.csv`). Yahoo 는 730일보다 오래된
  1시간봉 요청을 거부합니다(확인함).
- **분·시간봉 장기 이력**:
  - Alpaca(무료 키): 2016년경부터 1분·10분·1시간봉 → 약 11년. 아래 5절.
  - Alpha Vantage(키 필요): 월 단위 요청(`month=YYYY-MM`)으로 2000-01부터 1·5·15·30·60분봉을 제공한다고 문서에 나와 있으나,
    무료 키는 하루 25회라 SOXX 25년치(약 300개월) 시간봉을 받으려면 유료 플랜이 현실적입니다. 이 도구에는 아직 넣지 않았습니다.

## 2. 데이터 소스 비교

| 소스 | 준비물 | 1분봉 | 10분봉 | 1시간봉 | 일봉 | 특징 |
|---|---|---|---|---|---|---|
| **Yahoo Finance** (기본) | 없음 | 최근 **30일** | 최근 60일 | 최근 **730일** | **상장일부터** | 2·5·15·30분봉도 최근 60일. 비공식 엔드포인트라 예고 없이 바뀌거나 막힐 수 있음(개인 연구용) |
| **Alpaca** | 무료 계정 API 키 | **2016년경~** | 2016년경~ | 2016년경~ | 2016년경~ | 무료(Basic) 플랜도 최근 15분을 뺀 SIP(전 거래소 통합) 과거 시세를 유료와 똑같이 제공. 분당 200회 |
| **TradingView** | 유료 플랜(Essential 이상)의 차트 데이터 내보내기 | 차트에 불러온 만큼 | 〃 | 〃 | 〃 | 공식 시세 API가 없음 → 내보낸 CSV를 같은 형식으로 변환 |

- **긴 분봉 이력이 필요하면 Alpaca** 가 사실상 유일한 무료 경로입니다. Yahoo 1분봉은 30일까지만 주므로,
  같은 명령을 주기적으로 실행하면 기존 파일에 합쳐 이력이 계속 쌓입니다(아래 5절).
- TradingView 비공식 라이브러리(tvDatafeed 등 웹소켓 방식)는 약관 위반 소지가 있고 5,000봉 제한이 있어 넣지 않았습니다.

## 3. 파일 형식

분·시간봉:
```
datetime,datetime_kst,open,high,low,close,volume
2026-12-10 09:30:00,2026-12-10 23:30:00,34.44,37.35,32.87,33.47,166900073
```
일봉:
```
datetime,open,high,low,close,volume,adj_close
2026-12-10,34.44,37.35,30.45,30.56,342476300,30.56
```

- `datetime`: **뉴욕 현지시각, 봉 시작 시각**. `datetime_kst`: 같은 순간의 **한국 시각**
  (뉴욕이 표준시인 11~3월은 +14시간, 서머타임인 3~11월은 +13시간). 둘 다 엑셀에서 날짜·시각으로 바로 인식됩니다.
- 예전 파일의 `2026-12-10 09:30:00-05:00` 처럼 붙어 있던 `-05:00` 은 틀린 값이 아니라 **UTC(세계 표준시)와의 시차**였습니다
  (뉴욕 표준시 = UTC−5시간, 서머타임 = UTC−4시간). 엑셀이 날짜로 인식하지 못해 지금 형식으로 바꿨고, `load_bars` 는 두 형식 모두 읽습니다.
- 일봉 `adj_close` 는 분할과 **배당까지 반영한 수정종가**입니다. 장기 수익률 계산에는 `adj_close` 를 쓰세요.
- 1시간봉은 **09:30 기준 칸**입니다: 09:30, 10:30, …, 14:30, **15:30(마지막 30분)** → 정규장 하루 7개, 조기폐장일 4개.
  Alpaca 기본 1시간봉은 정시(09:00 봉에 프리마켓 30분 포함) 기준이라, 정규장 모드에서는 30분봉을 받아 같은 칸으로 다시 묶습니다.
- 가격은 **주식분할 반영, 배당 미반영**입니다(Yahoo 기준에 Alpaca도 `--adjustment split` 으로 맞춤).
  SOXX는 2024-03-07·2026-11-05 에 3:1, SOXL은 2015-05-20 에 4:1, 2021-03-02 에 15:1 분할이 있었고 모두 반영돼 있습니다.
  그래서 SOXL 상장 초기 가격이 0.6달러대로 보입니다(당시 실제 거래가격 ÷ 60).
- 10분봉은 Yahoo 5분봉 두 개를 09:30 기준 칸으로 묶은 것입니다(1분봉을 묶은 값과 종가·고가·거래량이 모두 일치함을 확인).
- 마지막 1시간봉의 종가는 15:59대 마지막 체결가라, 일봉 공식 종가(16:00 종가 단일가)와 보통 0.5% 이내로 다릅니다(급등락일은 더 클 수 있음).
- 진행 중인(아직 끝나지 않은) 봉은 저장하지 않습니다.
- 읽기: `from autotrader.data.intraday import load_bars; df = load_bars("data/intraday/SOXL_1h_yahoo.csv")`

## 4. 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--source` | `yahoo` | `yahoo` · `alpaca` · `tradingview` |
| `--symbols` | `SOXX SOXL` | 여러 종목 공백 구분 |
| `--interval` | `1h` | `1m 2m 5m 10m 15m 30m 1h 1d` (Alpaca는 2m 없음) |
| `--start` / `--end` | 소스가 주는 최대 구간 / 현재 | 뉴욕 시각 `YYYY-MM-DD[ HH:MM]`. 날짜만 준 `--end` 는 그날 포함 |
| `--rth` / `--no-rth` | `--rth` | 정규장(09:30~16:00, 조기폐장일 13:00)만 / 프리·애프터마켓 포함 |
| `--feed` | `sip` | Alpaca: `sip`(통합시세) · `iex`(IEX 한 곳, 거래량이 작게 잡힘) |
| `--adjustment` | `split` | Alpaca: `raw` · `split` · `dividend` · `all` |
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

## 6. TradingView 내보낸 CSV 변환

1. TradingView 차트에서 종목(예: `AMEX:SOXL`)과 간격(1분 등)을 고르고, 필요한 과거까지 차트를 왼쪽으로 스크롤해 불러옵니다.
2. 차트 메뉴 → **Export chart data…** → 시간 형식 ISO 또는 UNIX 아무거나 → CSV 저장.
3. 변환:
   ```bash
   autotrader intraday --source tradingview --symbols SOXX SOXL --interval 1m \
       --file ~/Downloads/AMEX_SOXX_1.csv ~/Downloads/AMEX_SOXL_1.csv
   ```
   → `data/intraday/SOXX_1m_tradingview.csv` 등. 내보내기의 지표 열은 버리고 OHLCV만 씁니다.

## 7. 1분봉 이력 쌓기(자동 실행)

Yahoo 1분봉은 30일만 남으므로 **2주에 한 번 이상** 실행하면 빈틈 없이 누적됩니다(기존 파일과 합쳐 저장).

```cron
# 매주 토요일 08:00(한국시각) — 금요일 장 마감 후
0 8 * * 6  cd /opt/autotrader && .venv/bin/autotrader intraday --interval 1m >> logs/intraday.log 2>&1
```
