"""미국 ETF 분·시간 단위 시세 수집(SOXX·SOXL 등) — Yahoo Finance · Alpaca · TradingView 내보내기 CSV.

소스별 특징
  * yahoo       : 키 불필요. 1분봉은 최근 30일(요청당 최대 8일), 2~90분봉은 최근 60일, 1시간봉은 최근 730일,
                  일봉은 상장일부터 전체(SOXX 2001-07, SOXL 2010-03). 10분봉은 5분봉 두 개를 묶어 만든다.
                  가격은 분할 반영·배당 미반영(일봉은 배당까지 반영한 adj_close 열 추가).
                  1시간봉은 09:30 기준 칸(09:30, 10:30, … 15:30=마지막 30분).
  * alpaca      : 무료 계정 API 키 필요. 2016년 이후 분봉 전체(SIP 통합시세, 최근 15분 제외).
                  adjustment=split 로 받아 야후와 같은 기준(분할 반영·배당 미반영)으로 맞춘다.
                  Alpaca 기본 1시간봉은 정시 기준(09:00 봉 = 09:00~10:00, 프리마켓 30분 포함)이라,
                  정규장(rth)에서는 30분봉을 받아 09:30 기준 1시간봉으로 다시 묶는다(야후와 같은 칸).
  * alphavantage: 유료 플랜 키 필요(무료 키는 과거 달 조회가 유료 전용으로 막힘, 2026-12 확인). 한 요청에 한 달치
                  (month=YYYY-MM, 2000-01~). 한도에 걸리면 받은 데까지 저장하고, 다시 실행하면 받은 달은 건너뛴다. 원가격(adjusted=false)을 받아 야후의 분할 이력으로 분할만 반영한다.
                  정규장 1시간봉은 30분봉을 받아 09:30 기준으로 묶는다. 봉 시각은 시작 시각(데모 응답으로 확인).
  * tradingview : 공식 시세 API 가 없어, 차트의 'Export chart data' CSV 를 읽어 같은 형식으로 변환한다.

CSV 형식: datetime(뉴욕 현지시각·봉 시작 시각), datetime_kst(같은 시각의 한국 시각), open, high, low, close, volume.
          엑셀이 날짜로 인식하도록 UTC 오프셋(-05:00 등)은 적지 않는다. 일봉은 datetime 에 날짜만 적는다.
같은 파일이 있으면 합쳐서(같은 시각은 새 값) 저장하므로, 야후 1분봉처럼 기간이 짧은 소스도
주기적으로 실행하면 이력이 계속 쌓인다.
"""
from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from autotrader.brokers.http import RateLimiter

log = logging.getLogger(__name__)

NY = "America/New_York"
COLUMNS = ["open", "high", "low", "close", "volume"]
INTERVALS = ("1m", "2m", "5m", "10m", "15m", "30m", "1h", "1d")
MINUTES = {"1m": 1, "2m": 2, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "1d": 1440}
KST = "Asia/Seoul"
RTH_OPEN, RTH_CLOSE, EARLY_CLOSE = 9 * 60 + 30, 16 * 60, 13 * 60

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
YAHOO_MAX_DAYS = {"1m": 30, "2m": 60, "5m": 60, "10m": 60, "15m": 60, "30m": 60, "1h": 730}
YAHOO_NATIVE = {"1h": "60m", "10m": "5m"}         # 야후에 없는 10분봉은 5분봉을 받아 묶는다
YAHOO_CHUNK_DAYS = {"1m": 7}                      # 1분봉은 요청당 최대 8일
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")

ALPACA_URL = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"
ALPACA_TF = {"1m": "1Min", "5m": "5Min", "10m": "10Min", "15m": "15Min", "30m": "30Min", "1h": "1Hour",
             "1d": "1Day"}
ALPACA_EARLIEST = "2016-01-01"
SIP_DELAY = pd.Timedelta(minutes=16)              # 무료 플랜은 최근 15분 SIP 데이터를 조회할 수 없음


AV_URL = "https://www.alphavantage.co/query"
AV_INTERVAL = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "60min"}


class DataSourceError(RuntimeError):
    """시세 소스 인증·한도·네트워크 오류(명령행에서는 한 줄로 출력)."""


class PartialData(DataSourceError):
    """요청 한도 등으로 중간에 멈춤 — 그때까지 받은 데이터(.data)는 저장할 수 있다."""

    def __init__(self, message: str, data: pd.DataFrame, remaining: int):
        super().__init__(message)
        self.data = data
        self.remaining = remaining


# ---------------------------------------------------------------------- 공통
def normalize_interval(interval: str) -> str:
    s = interval.strip().lower().replace("min", "m").replace("hour", "h").replace("day", "d")
    s = {"60m": "1h", "h": "1h", "d": "1d", "m": "1m"}.get(s, s)
    if s not in INTERVALS:
        raise ValueError(f"지원하지 않는 간격: {interval} (가능: {', '.join(INTERVALS)})")
    return s


def parse_time(s: str | None, *, end: bool = False) -> pd.Timestamp | None:
    """'2024-01-02' 또는 '2024-01-02 09:30'(뉴욕 시각). 날짜만 준 종료일은 그날 하루를 포함한다."""
    if s is None or s == "":
        return None
    ts = pd.Timestamp(s)
    ts = ts.tz_localize(NY) if ts.tzinfo is None else ts.tz_convert(NY)
    if end and len(str(s).strip()) <= 10:
        ts += pd.Timedelta(days=1)
    return ts


def empty_bars() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=float) for c in COLUMNS},
                        index=pd.DatetimeIndex([], tz=NY, name="datetime"))


def _finish(df: pd.DataFrame, interval: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """정렬·중복 제거·소수 정리, 진행 중인(미완성) 봉 제거."""
    if df.empty:
        return empty_bars()
    df = df[COLUMNS + (["adj_close"] if interval == "1d" and "adj_close" in df.columns else [])].copy()
    df.index.name = "datetime"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["close"])
    if interval == "1d":
        df.index = df.index.tz_convert(NY).normalize()
        df = df[~df.index.duplicated(keep="last")]
    else:
        df = df[df.index.second == 0]                       # 진행 중 시세(초 단위 시각) 행 제거
    now = now if now is not None else pd.Timestamp.now(tz=NY)
    start = df.index
    ends = start + pd.Timedelta(minutes=MINUTES[interval])
    if interval != "1d":   # 15:30 1시간봉은 16:00 에 끝난다(장 마감에서 자름)
        close = start.normalize() + pd.Timedelta(minutes=RTH_CLOSE)
        ends = ends.where(~((start < close) & (ends > close)), close)
    df = df[ends <= now]
    px = [c for c in ("open", "high", "low", "close", "adj_close") if c in df.columns]
    df[px] = df[px].astype(float).round(4)
    df["volume"] = df["volume"].fillna(0).astype("int64")
    return df


def is_early_close(d: date) -> bool:
    """NYSE 13:00 조기폐장일: 추수감사절 다음 날, 평일(월~목) 7/3·12/24. (금요일이면 휴장일이 된다)"""
    if d.month == 11 and d.weekday() == 4 and 23 <= d.day <= 29:
        return True
    return (d.month, d.day) in ((7, 3), (12, 24)) and d.weekday() <= 3


def filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    """정규장(09:30~16:00, 조기폐장일 13:00) 시작 시각의 봉만 남긴다."""
    if df.empty:
        return df
    local = df.index.tz_convert(NY)
    mins = np.asarray(local.hour * 60 + local.minute)
    days = local.normalize()
    early = [d for d in days.unique() if is_early_close(d.date())]
    close = np.where(days.isin(early), EARLY_CLOSE, RTH_CLOSE)
    mask = (mins >= RTH_OPEN) & (mins < close) & (np.asarray(local.weekday) < 5)
    return df[mask]


def resample_rth(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """정규장 봉을 09:30 기준 칸으로 묶는다(예: 60분 → 09:30, 10:30, …, 15:30=마지막 30분)."""
    if df.empty:
        return df
    local = df.index.tz_convert(NY)
    offset = (np.asarray(local.hour * 60 + local.minute) - RTH_OPEN) // minutes * minutes + RTH_OPEN
    bucket = local.normalize() + pd.to_timedelta(offset, unit="min")
    out = df.groupby(bucket).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    out.index = pd.DatetimeIndex(out.index, name="datetime")
    return out


def _session(session=None):
    if session is not None:
        return session
    s = requests.Session()
    s.headers["User-Agent"] = UA
    return s


def _get(session, url: str, *, params: dict, headers: dict | None = None, retries: int = 4,
         ok_statuses: tuple[int, ...] = (200,)):
    """429·5xx·연결 오류는 지수 백오프로 재시도. ok_statuses 외 상태는 그대로 돌려준다."""
    for attempt in range(retries + 1):
        try:
            r = session.get(url, params=params, headers=headers or {}, timeout=30)
        except requests.RequestException as e:
            if attempt == retries:
                raise DataSourceError(f"네트워크 오류({url.split('/')[2]}): {e}") from e
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            if attempt == retries:
                raise DataSourceError(f"HTTP {r.status_code} ({url.split('/')[2]}): {r.text[:200]}")
            time.sleep(2 ** attempt * (5 if r.status_code == 429 else 1))
            continue
        return r
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------- Yahoo
def parse_yahoo_chart(payload: dict) -> pd.DataFrame:
    chart = payload.get("chart") or {}
    if chart.get("error"):
        err = chart["error"]
        raise DataSourceError(f"Yahoo: {err.get('code')} {err.get('description')}")
    res = (chart.get("result") or [None])[0]
    if not res or not res.get("timestamp"):
        return empty_bars()
    q = (res.get("indicators", {}).get("quote") or [{}])[0]
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(NY)
    n = len(idx)
    df = pd.DataFrame({c: pd.to_numeric(pd.Series(q.get(c) or [None] * n), errors="coerce").values
                       for c in COLUMNS}, index=pd.DatetimeIndex(idx, name="datetime"))
    adj = (res.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose")
    if adj:   # 일봉: 분할·배당 모두 반영한 수정종가
        df["adj_close"] = pd.to_numeric(pd.Series(adj), errors="coerce").values
    # 응답 끝에 붙는 '현재가' 행(regularMarketTime)이 같은 시각의 실제 봉을 덮지 않도록 첫 값을 쓴다
    return df[~df.index.duplicated(keep="first")]


def fetch_yahoo(symbol: str, interval: str, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                *, rth: bool = True, session=None, now: pd.Timestamp | None = None) -> pd.DataFrame:
    interval = normalize_interval(interval)
    now = now if now is not None else pd.Timestamp.now(tz=NY)
    end = min(end, now) if end is not None else now
    max_days = YAHOO_MAX_DAYS.get(interval)
    if max_days is not None:
        earliest = now - pd.Timedelta(days=max_days) + pd.Timedelta(hours=1)   # 경계(정확히 N일 전)는 거부됨
        if start is None or start < earliest:
            if start is not None:
                log.warning("Yahoo %s 는 최근 %d일만 제공 → 시작을 %s 로 조정", interval, max_days, earliest.date())
            start = earliest
    elif start is None:
        start = pd.Timestamp("1990-01-01", tz=NY)
    if start >= end:
        return empty_bars()

    s = _session(session)
    limiter = RateLimiter(1.0)
    chunk = pd.Timedelta(days=YAHOO_CHUNK_DAYS.get(interval, 100_000))
    frames, t0 = [], start
    while t0 < end:
        t1 = min(t0 + chunk, end)
        limiter.acquire()
        r = _get(s, YAHOO_URL.format(symbol=symbol.upper()), headers={"User-Agent": UA}, params={
            "period1": int(t0.timestamp()), "period2": int(t1.timestamp()),
            "interval": YAHOO_NATIVE.get(interval, interval),
            "includePrePost": "false" if rth else "true", "events": "div,splits"})
        try:
            payload = r.json()
        except ValueError:
            raise DataSourceError(f"Yahoo HTTP {r.status_code}: {r.text[:200]}") from None
        part = parse_yahoo_chart(payload)
        if r.status_code != 200 and part.empty:
            raise DataSourceError(f"Yahoo HTTP {r.status_code}: {r.text[:200]}")
        if interval != "1d":   # 요청 구간 밖 행(응답 끝에 붙는 다른 날짜의 '현재가' 행) 제거
            part = part[(part.index >= t0) & (part.index < t1)]
        frames.append(part)
        t0 = t1
    df = pd.concat(frames) if frames else empty_bars()
    if rth and interval != "1d":
        df = filter_rth(df)
    if interval == "10m":
        df = resample_rth(df.dropna(subset=["close"]), 10)
    return _finish(df, interval, now)


# ---------------------------------------------------------------------- Alpaca
def parse_alpaca_bars(bars: list[dict]) -> pd.DataFrame:
    if not bars:
        return empty_bars()
    d = pd.DataFrame(bars)
    idx = pd.to_datetime(d["t"], utc=True).dt.tz_convert(NY)
    return pd.DataFrame({"open": d["o"].values, "high": d["h"].values, "low": d["l"].values,
                         "close": d["c"].values, "volume": d["v"].values},
                        index=pd.DatetimeIndex(idx, name="datetime"))


def fetch_alpaca(symbol: str, interval: str, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                 *, key_id: str = "", secret: str = "", feed: str = "sip", adjustment: str = "split", rth: bool = True,
                 session=None, now: pd.Timestamp | None = None) -> pd.DataFrame:
    interval = normalize_interval(interval)
    if interval not in ALPACA_TF:
        raise ValueError(f"Alpaca 는 {interval} 간격을 지원하지 않습니다(가능: {', '.join(ALPACA_TF)})")
    if not key_id or not secret:   # 키를 네트워크 단(프록시 Basic 인증)에서 넣는 환경이면 헤더 없이 보낸다
        log.info("Alpaca 키 환경변수가 없어 인증 헤더 없이 요청합니다")
    now = now if now is not None else pd.Timestamp.now(tz=NY)
    start = start if start is not None else pd.Timestamp(ALPACA_EARLIEST, tz=NY)
    end = min(end, now) if end is not None else now
    if feed == "sip":
        end = min(end, now - SIP_DELAY)
    if start >= end:
        return empty_bars()

    # 정규장 1시간봉은 30분봉 → 09:30 기준 재집계(정시 기준 1Hour 봉에는 프리마켓이 섞임)
    base = "30m" if (interval == "1h" and rth) else interval
    s = _session(session)
    limiter = RateLimiter(3.0)                     # 무료 플랜 분당 200회 한도 아래
    headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret} if key_id and secret else {}
    params = {"timeframe": ALPACA_TF[base], "start": start.tz_convert("UTC").isoformat().replace("+00:00", "Z"),
              "end": end.tz_convert("UTC").isoformat().replace("+00:00", "Z"), "limit": 10000,
              "adjustment": adjustment, "feed": feed, "sort": "asc"}
    frames, pages = [], 0
    while True:
        limiter.acquire()
        r = _get(s, ALPACA_URL.format(symbol=symbol.upper()), params=params, headers=headers)
        if r.status_code != 200:
            hint = ""
            if r.status_code in (401, 403):
                hint = (" — .env 의 APCA_API_KEY_ID·APCA_API_SECRET_KEY 를 확인하세요" if key_id else
                        " — API 키가 없습니다: .env 에 APCA_API_KEY_ID·APCA_API_SECRET_KEY 를 넣으세요")
                if feed == "sip" and r.status_code == 403:
                    hint += " (무료 플랜에서 최근 SIP 시세가 막히면 --feed iex)"
            raise DataSourceError(f"Alpaca HTTP {r.status_code}: {r.text[:200]}{hint}")
        body = r.json()
        frames.append(parse_alpaca_bars(body.get("bars") or []))
        pages += 1
        if pages % 20 == 0:
            log.info("Alpaca %s %s: %d페이지 수신(~%s)", symbol, base, pages,
                     frames[-1].index[-1] if not frames[-1].empty else "-")
        token = body.get("next_page_token")
        if not token:
            break
        params = {**params, "page_token": token}
    df = pd.concat(frames) if frames else empty_bars()
    if rth and interval != "1d":
        df = filter_rth(df)
        if interval == "1h":
            df = resample_rth(df, 60)
    return _finish(df, interval, now)


# ---------------------------------------------------------------------- 분할 이력(야후)
def yahoo_splits(symbol: str, session=None) -> tuple[list[tuple[pd.Timestamp, float]], pd.Timestamp | None]:
    """[(분할 기준일(뉴욕 자정), 비율)], 상장일 — 분할 미반영 원가격을 야후와 같은 기준으로 맞출 때 쓴다."""
    r = _get(_session(session), YAHOO_URL.format(symbol=symbol.upper()), headers={"User-Agent": UA},
             params={"period1": 0, "period2": int(time.time()) + 86400, "interval": "1d", "events": "splits"})
    try:
        res = (r.json().get("chart", {}).get("result") or [None])[0] or {}
    except ValueError:
        raise DataSourceError(f"Yahoo 분할 이력 조회 실패: HTTP {r.status_code}") from None
    out = []
    for ev in (res.get("events", {}).get("splits") or {}).values():
        num, den = float(ev.get("numerator") or 0), float(ev.get("denominator") or 0)
        if num > 0 and den > 0:
            day = pd.Timestamp(int(ev["date"]), unit="s", tz="UTC").tz_convert(NY).normalize()
            out.append((day, num / den))
    first = res.get("meta", {}).get("firstTradeDate")
    listed = pd.Timestamp(int(first), unit="s", tz="UTC").tz_convert(NY).normalize() if first else None
    return sorted(out), listed


def apply_splits(df: pd.DataFrame, splits: list[tuple[pd.Timestamp, float]]) -> pd.DataFrame:
    """분할 기준일 이전 봉의 가격 ÷ 비율, 거래량 × 비율."""
    if df.empty or not splits:
        return df
    df = df.copy()
    px = [c for c in ("open", "high", "low", "close") if c in df.columns]
    for day, ratio in splits:
        before = df.index < day
        df.loc[before, px] = df.loc[before, px] / ratio
        if "volume" in df.columns:
            df.loc[before, "volume"] = (df.loc[before, "volume"] * ratio).round()
    return df


# ---------------------------------------------------------------------- Alpha Vantage
def parse_alphavantage(payload: dict) -> pd.DataFrame:
    key = next((k for k in payload if k.startswith("Time Series")), None)
    if key is None:
        return empty_bars()
    ts = payload[key] or {}
    if not ts:
        return empty_bars()
    names = {"1. open": "open", "2. high": "high", "3. low": "low", "4. close": "close", "5. volume": "volume"}
    df = pd.DataFrame.from_dict(ts, orient="index").rename(columns=names)
    df = df[[c for c in COLUMNS if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    idx = pd.to_datetime(df.index, format="%Y-%m-%d %H:%M:%S").tz_localize(NY)   # 응답은 US/Eastern
    df.index = pd.DatetimeIndex(idx, name="datetime")
    return df.sort_index()


def fetch_alphavantage(symbol: str, interval: str, start: pd.Timestamp | None = None,
                       end: pd.Timestamp | None = None, *, apikey: str, rth: bool = True,
                       requests_per_minute: float = 5.0, skip_months: set[str] | frozenset = frozenset(),
                       session=None, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """월 단위로 받아 합친다. 하루 한도 등으로 멈추면 PartialData(그때까지 받은 데이터 포함)를 던진다."""
    interval = normalize_interval(interval)
    base = "30m" if (interval == "1h" and rth) else ("5m" if interval == "10m" else interval)
    if base not in AV_INTERVAL:
        raise ValueError(f"Alpha Vantage 는 {interval} 간격을 지원하지 않습니다(가능: 1m 5m 10m 15m 30m 1h)")
    if not apikey:
        raise DataSourceError("Alpha Vantage API 키가 없습니다: .env 에 ALPHAVANTAGE_API_KEY 를 넣으세요")
    s = _session(session)
    now = now if now is not None else pd.Timestamp.now(tz=NY)
    splits, listed = yahoo_splits(symbol, session=s)
    lo = max(x for x in (start, listed, pd.Timestamp("2000-01-01", tz=NY)) if x is not None)
    hi = min(end, now) if end is not None else now
    if lo >= hi:
        return empty_bars()
    months = [str(m) for m in pd.period_range(lo.tz_localize(None), (hi - pd.Timedelta(seconds=1)).tz_localize(None),
                                               freq="M") if str(m) not in skip_months]
    limiter = RateLimiter(requests_per_minute / 60.0)
    frames: list[pd.DataFrame] = []

    def result() -> pd.DataFrame:
        df = pd.concat(frames) if frames else empty_bars()
        df = df[(df.index >= lo) & (df.index < hi)]
        if rth:
            df = filter_rth(df)
            if interval == "1h":
                df = resample_rth(df, 60)
        if interval == "10m":
            df = resample_rth(df, 10)
        return _finish(apply_splits(df, splits), interval, now)

    for i, month in enumerate(months):
        limiter.acquire()
        r = _get(s, AV_URL, params={
            "function": "TIME_SERIES_INTRADAY", "symbol": symbol.upper(), "interval": AV_INTERVAL[base],
            "month": month, "outputsize": "full", "adjusted": "false",
            "extended_hours": "false" if rth else "true", "datatype": "json", "apikey": apikey})
        try:
            body = r.json()
        except ValueError:
            raise DataSourceError(f"Alpha Vantage HTTP {r.status_code}: {r.text[:200]}") from None
        if "Error Message" in body:
            raise DataSourceError(f"Alpha Vantage {month}: {body['Error Message'][:200]}")
        part = parse_alphavantage(body)
        if part.empty and ("Information" in body or "Note" in body):   # 하루·분당 한도, 유료 전용 기능 안내
            msg = str(body.get("Information") or body.get("Note"))[:300]
            if "premium" in msg.lower() and not frames:   # 기다려도 풀리지 않음 → 이어받기 안내 대신 오류
                raise DataSourceError("Alpha Vantage: 무료 키로는 과거 달(month) 분·시간봉 조회가 막혀 있습니다(유료 전용 — "
                                      "2026-12 확인). 유료 플랜 키로 --av-rpm 75 등을 주고 실행하세요")
            raise PartialData(f"Alpha Vantage 가 {month} 에서 멈춤: {msg}", result(), len(months) - i)
        frames.append(part)
        log.info("Alpha Vantage %s %s %s: %d개", symbol, AV_INTERVAL[base], month, len(part))
    return result()


# ---------------------------------------------------------------------- TradingView
def read_tradingview_csv(path: str | Path, interval: str) -> pd.DataFrame:
    """TradingView 차트 'Export chart data' CSV(time 이 UNIX 초 또는 ISO 시각)를 표준 형식으로."""
    interval = normalize_interval(interval)
    raw = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in raw.columns}
    tcol = next((cols[k] for k in ("time", "datetime", "date") if k in cols), None)
    if tcol is None or "close" not in cols:
        raise DataSourceError(f"TradingView CSV 형식이 아닙니다(time·close 열 필요): {path}")
    t = raw[tcol]
    if pd.api.types.is_numeric_dtype(t):
        idx = pd.to_datetime(t, unit="s", utc=True)
    else:
        idx = pd.to_datetime(t, utc=True, format="ISO8601")
    df = pd.DataFrame({c: pd.to_numeric(raw[cols[c]], errors="coerce").values if c in cols else np.nan
                       for c in COLUMNS}, index=pd.DatetimeIndex(idx.dt.tz_convert(NY), name="datetime"))
    return _finish(df, interval, pd.Timestamp.now(tz=NY) + pd.Timedelta(days=1))


def missing_bars(df: pd.DataFrame, interval: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """정규장 기준 기대 봉 수보다 적은 거래일(오늘 제외): [expected, actual, missing].

    1분봉은 거래가 없는 분이 봉 없이 빠지기도 해(특히 Alpaca IEX) 약간의 부족은 정상일 수 있다.
    """
    interval = normalize_interval(interval)
    cols = ["expected", "actual", "missing"]
    if df.empty or interval == "1d":
        return pd.DataFrame(columns=cols)
    step = MINUTES[interval]
    days = df.index.tz_convert(NY).normalize()
    actual = pd.Series(1, index=days).groupby(level=0).size()
    today = (now if now is not None else pd.Timestamp.now(tz=NY)).normalize()
    actual = actual[actual.index < today]
    exp = pd.Series([-(-((EARLY_CLOSE if is_early_close(d.date()) else RTH_CLOSE) - RTH_OPEN) // step)
                     for d in actual.index], index=actual.index)
    out = pd.DataFrame({"expected": exp, "actual": actual})
    out["missing"] = (out["expected"] - out["actual"]).clip(lower=0)
    return out[out["missing"] > 0]


# ---------------------------------------------------------------------- 저장
def output_path(out_dir: str | Path, symbol: str, interval: str, source: str, fmt: str = "csv") -> Path:
    return Path(out_dir) / f"{symbol.upper()}_{normalize_interval(interval)}_{source}.{fmt}"


def load_bars(path: str | Path) -> pd.DataFrame:
    """저장 파일 → 뉴욕 시각(tz) 인덱스. 예전 형식(UTC 오프셋 포함 '…-05:00')도 읽는다."""
    p = Path(path)
    if p.suffix == ".parquet":
        df = pd.read_parquet(p)
        df.index = pd.DatetimeIndex(df.index, name="datetime").tz_convert(NY)
        return df
    df = pd.read_csv(p, index_col="datetime").drop(columns=["datetime_kst"], errors="ignore")
    raw = df.index.astype(str)
    if len(raw) and raw.str.contains(r"[+-]\d{2}:?\d{2}$|Z$").any():
        idx = pd.to_datetime(raw, utc=True, format="ISO8601").tz_convert(NY)
    else:
        idx = pd.to_datetime(raw, format="ISO8601").tz_localize(NY)
    df.index = pd.DatetimeIndex(idx, name="datetime")
    return df


def to_csv_frame(df: pd.DataFrame) -> pd.DataFrame:
    """CSV 용 표: 뉴욕 현지시각(오프셋 없이) + 한국 시각 열. 일봉(모두 자정)은 날짜만."""
    idx = df.index.tz_convert(NY)
    out = df.copy()
    if len(idx) and ((idx.hour == 0) & (idx.minute == 0)).all():
        out.index = pd.Index(idx.strftime("%Y-%m-%d"), name="datetime")
        return out
    out.insert(0, "datetime_kst", idx.tz_convert(KST).strftime("%Y-%m-%d %H:%M:%S"))
    out.index = pd.Index(idx.strftime("%Y-%m-%d %H:%M:%S"), name="datetime")
    return out


def save_bars(df: pd.DataFrame, path: str | Path, *, merge: bool = True, close_only: bool = False) -> pd.DataFrame:
    """기존 파일과 합쳐(같은 시각은 새 값) 저장하고, 저장된 전체를 돌려준다."""
    p = Path(path)
    cols = ["close"] if close_only else COLUMNS + (["adj_close"] if "adj_close" in df.columns else [])
    df = df[cols]
    if merge and p.exists():
        old = load_bars(p)
        df = pd.concat([old[[c for c in cols if c in old.columns]], df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".parquet":
        df.to_parquet(p)
    else:
        to_csv_frame(df).to_csv(p)
    return df


def update_start(path: str | Path) -> pd.Timestamp | None:
    """이어받기 시작점: 저장된 마지막 봉이 있는 날의 자정(그날을 다시 받아 장중에 받은 반쪽 날도 채운다)."""
    p = Path(path)
    if not p.exists():
        return None
    df = load_bars(p)
    return None if df.empty else df.index[-1].normalize()


def minute_bars(symbol: str, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None,
                interval: str = "1m", data_dir: str | Path = "data/intraday",
                stale_days: int = 5, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """전략 계산용: 저장된 정규장 1분봉(Alpaca 우선, 없으면 Yahoo)을 불러 원하는 간격(09:30 기준 칸)으로 묶는다.

    start/end 는 뉴욕 시각('2026-12-01', '2026-12-01 10:30' 또는 Timestamp), end 는 날짜만 주면 그날 포함.
    마지막 봉이 stale_days 영업일보다 오래되면 경고를 남긴다(자동 갱신이 멈췄는지 확인용).
    """
    interval = normalize_interval(interval)
    if interval == "1d":
        raise ValueError("minute_bars 는 분·시간봉용입니다(1m~1h)")
    for src in ("alpaca", "yahoo"):
        p = output_path(data_dir, symbol, "1m", src)
        if p.exists():
            df = load_bars(p)
            break
    else:
        raise FileNotFoundError(f"{symbol.upper()} 1분봉 파일이 없습니다: {data_dir}/{symbol.upper()}_1m_alpaca.csv "
                                "(autotrader intraday --source alpaca --interval 1m --start YYYY-MM-DD)")
    lo = parse_time(start) if isinstance(start, str) else start
    hi = parse_time(end, end=True) if isinstance(end, str) else end
    if lo is not None:
        df = df[df.index >= lo]
    if hi is not None:
        df = df[df.index < hi]
    if not df.empty:
        now = now if now is not None else pd.Timestamp.now(tz=NY)
        lag = len(pd.bdate_range(df.index[-1].normalize(), now.normalize())) - 1
        if hi is None and lag > stale_days:
            log.warning("%s 1분봉 마지막이 %s (영업일 %d일 전) — 자동 갱신이 멈췄는지 확인하세요",
                        symbol.upper(), df.index[-1].date(), lag)
    if interval != "1m":
        df = resample_rth(df, MINUTES[interval])
    return df


def coverage(df: pd.DataFrame) -> str:
    if df.empty:
        return "데이터 없음"
    idx = df.index.tz_convert(NY)
    days = idx.normalize().nunique()
    fmt = "%Y-%m-%d" if ((idx.hour == 0) & (idx.minute == 0)).all() else "%Y-%m-%d %H:%M"
    return f"{len(df):,}개 봉, {days:,}거래일, {idx[0].strftime(fmt)} ~ {idx[-1].strftime(fmt)} (뉴욕 시각)"

