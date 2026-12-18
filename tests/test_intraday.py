"""분·시간봉 수집(intraday) — 네트워크 없이 가짜 응답으로 검증."""
from datetime import date

import pandas as pd
import pytest
from conftest import FakeResp, FakeSession

from autotrader.data import intraday as it

NY = it.NY
NOW = pd.Timestamp("2026-12-11 12:00", tz=NY)


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    """요청 간격 제한·재시도 대기 없이 실행."""
    class NoLimit:
        def __init__(self, *a, **k):
            pass

        def acquire(self):
            pass

    monkeypatch.setattr(it, "RateLimiter", NoLimit)
    monkeypatch.setattr(it.time, "sleep", lambda s: None)


def _ts(s: str) -> int:
    return int(pd.Timestamp(s, tz=NY).timestamp())


def _yahoo_body(times, closes, vol=100):
    n = len(times)
    return {"chart": {"result": [{"meta": {}, "timestamp": [_ts(t) for t in times], "indicators": {"quote": [{
        "open": closes, "high": [c + 0.5 if c is not None else None for c in closes],
        "low": [c - 0.5 if c is not None else None for c in closes], "close": closes, "volume": [vol] * n}]}}],
        "error": None}}


def test_normalize_interval():
    assert it.normalize_interval("60m") == "1h"
    assert it.normalize_interval("1Min") == "1m"
    assert it.normalize_interval("1Hour") == "1h"
    assert it.normalize_interval("1d") == "1d"
    assert it.normalize_interval("10min") == "10m"
    with pytest.raises(ValueError):
        it.normalize_interval("3m")


def test_parse_time_date_only_end_is_inclusive():
    assert it.parse_time("2026-12-01", end=True) == pd.Timestamp("2026-12-02", tz=NY)
    assert it.parse_time("2026-12-01 10:30") == pd.Timestamp("2026-12-01 10:30", tz=NY)
    assert it.parse_time(None) is None


def test_early_close_rules():
    assert it.is_early_close(date(2026, 11, 27))       # 추수감사절 다음 날
    assert it.is_early_close(date(2026, 12, 24))       # 목요일
    assert it.is_early_close(date(2025, 7, 3))         # 목요일
    assert not it.is_early_close(date(2026, 7, 3))     # 금요일 → 휴장(7/4 토요일 대체)
    assert not it.is_early_close(date(2021, 12, 24))   # 금요일 → 휴장
    assert not it.is_early_close(date(2026, 12, 10))


def test_filter_rth_and_early_close():
    idx = pd.DatetimeIndex(pd.to_datetime([
        "2026-12-10 09:29", "2026-12-10 09:30", "2026-12-10 15:59", "2026-12-10 16:00",
        "2026-11-27 12:59", "2026-11-27 13:00", "2026-12-12 10:00"]).tz_localize(NY))
    df = pd.DataFrame({c: 1.0 for c in it.COLUMNS}, index=idx)
    kept = [t.strftime("%m-%d %H:%M") for t in it.filter_rth(df).index]
    assert kept == ["12-10 09:30", "12-10 15:59", "11-27 12:59"]   # 토요일 12-12 제외


def test_resample_rth_aligns_to_0930():
    idx = pd.date_range("2026-12-10 09:30", "2026-12-10 15:30", freq="30min", tz=NY)
    df = pd.DataFrame({"open": range(13), "high": range(13), "low": range(13), "close": range(13),
                       "volume": [10] * 13}, index=idx, dtype=float)
    h = it.resample_rth(df, 60)
    assert [t.strftime("%H:%M") for t in h.index] == ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]
    assert h.loc["2026-12-10 09:30", "open"] == 0 and h.loc["2026-12-10 09:30", "close"] == 1
    assert h.loc["2026-12-10 09:30", "volume"] == 20
    assert h.loc["2026-12-10 15:30", "close"] == 12 and h.loc["2026-12-10 15:30", "volume"] == 10   # 마지막 30분


def test_fetch_yahoo_1m_chunks_and_drops_trailing_quote_row():
    calls = []

    def handler(method, url, kw):
        p = kw["params"]
        calls.append(p)
        assert p["interval"] == "1m" and p["includePrePost"] == "false"
        assert kw["headers"]["User-Agent"].startswith("Mozilla")
        t0 = pd.Timestamp(p["period1"], unit="s", tz="UTC").tz_convert(NY)
        day = t0.normalize() + pd.Timedelta(days=1)
        while day.weekday() >= 5:
            day += pd.Timedelta(days=1)
        d = day.strftime("%Y-%m-%d")
        # 정상 봉 2개 + NaN 봉 + 응답 끝 '현재가' 행(다른 날짜, 초 단위 시각)
        return FakeResp(200, _yahoo_body([f"{d} 09:30", f"{d} 09:31", f"{d} 09:32", "2026-12-11 11:59:30"],
                                         [10.0, 10.1, None, 99.0]))

    df = it.fetch_yahoo("soxl", "1m", session=FakeSession(handler), now=NOW)
    assert len(calls) == 5                                   # 29일 / 7일 = 5회 분할
    span = [(pd.Timestamp(p["period2"], unit="s") - pd.Timestamp(p["period1"], unit="s")).days for p in calls]
    assert max(span) <= 7
    assert 99.0 not in df["close"].values                    # '현재가' 행 제거
    assert df["close"].notna().all() and set(df.index.strftime("%H:%M")) == {"09:30", "09:31"}
    assert df["volume"].dtype == "int64"


def test_fetch_yahoo_clamps_start_and_maps_hourly():
    seen = {}

    def handler(method, url, kw):
        seen.update(kw["params"])
        return FakeResp(200, _yahoo_body(["2026-12-10 09:30", "2026-12-10 15:30", "2026-12-11 11:30"], [1.0, 2.0, 3.0]))

    df = it.fetch_yahoo("SOXX", "1h", pd.Timestamp("2015-01-01", tz=NY), session=FakeSession(handler), now=NOW)
    assert seen["interval"] == "60m"
    assert pd.Timestamp(seen["period1"], unit="s", tz="UTC") > NOW - pd.Timedelta(days=730)
    # 11:30 봉은 12:30 에 끝나므로 아직 미완성(now=12:00) → 제외
    assert list(df["close"]) == [1.0, 2.0]
    # 마지막 15:30 봉은 16:00 장 마감에 완성 → 16:05 실행 시 포함
    after_close = pd.Timestamp("2026-12-10 16:05", tz=NY)
    df = it.fetch_yahoo("SOXX", "1h", session=FakeSession(handler), now=after_close)
    assert df.index[-1] == pd.Timestamp("2026-12-10 15:30", tz=NY)


def test_fetch_yahoo_error_message():
    body = {"chart": {"result": None, "error": {"code": "Unprocessable Entity",
                                                "description": "1m data not available for startTime"}}}
    with pytest.raises(it.DataSourceError, match="1m data not available"):
        it.fetch_yahoo("SOXL", "1m", session=FakeSession(lambda *a: FakeResp(422, body)), now=NOW)


def _alpaca_bar(t, c):
    return {"t": pd.Timestamp(t, tz=NY).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "o": c, "h": c + 1, "l": c - 1, "c": c, "v": 1000, "n": 5, "vw": c}


def test_fetch_alpaca_paginates_and_builds_rth_hourly():
    pages = [
        {"bars": [_alpaca_bar("2026-12-10 09:00", 1.0), _alpaca_bar("2026-12-10 09:30", 10.0),
                  _alpaca_bar("2026-12-10 10:00", 11.0)], "symbol": "SOXL", "next_page_token": "abc"},
        {"bars": [_alpaca_bar("2026-12-10 10:30", 12.0), _alpaca_bar("2026-12-10 15:30", 15.0),
                  _alpaca_bar("2026-12-10 16:00", 99.0)], "symbol": "SOXL", "next_page_token": None},
    ]
    calls = []

    def handler(method, url, kw):
        calls.append(kw)
        assert url.endswith("/v2/stocks/SOXL/bars")
        assert kw["headers"]["APCA-API-KEY-ID"] == "kid" and kw["headers"]["APCA-API-SECRET-KEY"] == "sec"
        return FakeResp(200, pages[len(calls) - 1])

    df = it.fetch_alpaca("soxl", "1h", pd.Timestamp("2026-12-10", tz=NY), key_id="kid", secret="sec",
                         session=FakeSession(handler), now=NOW)
    p0 = calls[0]["params"]
    assert p0["timeframe"] == "30Min" and p0["adjustment"] == "split" and p0["feed"] == "sip"
    assert pd.Timestamp(p0["end"]) <= NOW - it.SIP_DELAY          # 무료 플랜: 최근 15분 SIP 제외
    assert "page_token" not in p0 and calls[1]["params"]["page_token"] == "abc"
    assert [t.strftime("%H:%M") for t in df.index] == ["09:30", "10:30", "15:30"]
    assert list(df["close"]) == [11.0, 12.0, 15.0]                 # 09:00 프리마켓·16:00 애프터 제외
    assert df.loc["2026-12-10 09:30", "volume"] == 2000


def test_fetch_alpaca_extended_hours_uses_native_hour_bars():
    seen = {}

    def handler(method, url, kw):
        seen.update(kw["params"])
        return FakeResp(200, {"bars": [_alpaca_bar("2026-12-10 08:00", 1.0)], "next_page_token": None})

    df = it.fetch_alpaca("SOXX", "1h", pd.Timestamp("2026-12-10", tz=NY), key_id="k", secret="s", rth=False,
                         feed="iex", session=FakeSession(handler), now=NOW)
    assert seen["timeframe"] == "1Hour" and seen["feed"] == "iex"
    assert len(df) == 1


def test_fetch_alpaca_auth_error_and_missing_key():
    seen = []
    no_key = FakeSession(lambda m, u, kw: seen.append(kw["headers"]) or FakeResp(401, "Authorization Required"))
    with pytest.raises(it.DataSourceError, match="API 키가 없습니다"):
        it.fetch_alpaca("SOXX", "1m", key_id="", secret="", session=no_key, now=NOW)
    assert seen == [{}]                     # 키가 없으면 인증 헤더 없이(프록시 주입 환경)
    sess = FakeSession(lambda *a: FakeResp(403, {"message": "forbidden"}))
    with pytest.raises(it.DataSourceError, match="403"):
        it.fetch_alpaca("SOXX", "1m", key_id="k", secret="s", session=sess, now=NOW)
    with pytest.raises(ValueError):
        it.fetch_alpaca("SOXX", "2m", key_id="k", secret="s", now=NOW)


def test_get_retries_on_429():
    seq = [FakeResp(429, "slow down"), FakeResp(200, {"bars": [], "next_page_token": None})]
    sess = FakeSession(lambda *a: seq.pop(0))
    df = it.fetch_alpaca("SOXX", "1m", pd.Timestamp("2026-12-10", tz=NY), key_id="k", secret="s",
                         session=sess, now=NOW)
    assert df.empty and len(sess.calls) == 2


def test_tradingview_csv_unix_and_iso(tmp_path):
    unix = tmp_path / "tv_unix.csv"
    unix.write_text("time,open,high,low,close,Volume\n"
                    f"{_ts('2026-12-10 09:30')},1,2,0.5,1.5,100\n{_ts('2026-12-10 09:31')},1.5,2,1,1.8,50\n")
    a = it.read_tradingview_csv(unix, "1m")
    assert list(a["close"]) == [1.5, 1.8] and list(a["volume"]) == [100, 50]
    assert a.index[0] == pd.Timestamp("2026-12-10 09:30", tz=NY)

    iso = tmp_path / "tv_iso.csv"
    iso.write_text("time,open,high,low,close,Plot\n2026-12-10T09:30:00-05:00,1,2,0.5,1.5,7\n")
    b = it.read_tradingview_csv(iso, "1m")
    assert b.index[0] == pd.Timestamp("2026-12-10 09:30", tz=NY) and b["volume"].iloc[0] == 0

    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    with pytest.raises(it.DataSourceError):
        it.read_tradingview_csv(bad, "1m")


def test_save_bars_merges_and_roundtrips(tmp_path):
    idx1 = pd.date_range("2026-12-09 09:30", periods=3, freq="1min", tz=NY)
    idx2 = pd.date_range("2026-12-09 09:32", periods=3, freq="1min", tz=NY)
    mk = lambda idx, c: pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1}, index=idx)  # noqa
    for fmt in ("csv", "parquet"):
        p = it.output_path(tmp_path, "soxl", "1m", "yahoo", fmt)
        assert p.name == f"SOXL_1m_yahoo.{fmt}"
        it.save_bars(mk(idx1, 1.0), p)
        out = it.save_bars(mk(idx2, 2.0), p)
        back = it.load_bars(p)
        assert len(out) == len(back) == 5
        assert back.loc["2026-12-09 09:32", "close"] == 2.0                # 같은 시각은 새 값
        assert str(back.index.tz) == NY
    p = tmp_path / "close.csv"
    it.save_bars(mk(idx1, 1.0), p, close_only=True)
    lines = p.read_text().splitlines()
    assert lines[0] == "datetime,datetime_kst,close"
    assert lines[1] == "2026-12-09 09:30:00,2026-12-09 23:30:00,1.0"        # 뉴욕 09:30 = 한국 23:30
    summer = pd.DataFrame({"close": [1.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-07-01 09:30", tz=NY)]))
    it.save_bars(summer, tmp_path / "summer.csv", close_only=True)
    assert (tmp_path / "summer.csv").read_text().splitlines()[1] == "2026-07-01 09:30:00,2026-07-01 22:30:00,1.0"
    assert it.load_bars(tmp_path / "summer.csv").index[0] == pd.Timestamp("2026-07-01 09:30", tz=NY)


def test_load_bars_reads_old_offset_format(tmp_path):
    p = tmp_path / "old.csv"
    p.write_text("datetime,open,high,low,close,volume\n"
                 "2026-07-01 09:30:00-04:00,1,1,1,1.5,10\n2026-12-01 09:30:00-05:00,1,1,1,2.5,10\n")
    df = it.load_bars(p)
    assert list(df.index) == [pd.Timestamp("2026-07-01 09:30", tz=NY), pd.Timestamp("2026-12-01 09:30", tz=NY)]
    out = it.save_bars(df.iloc[:1].assign(close=9.0), p)                 # 새 형식으로 다시 저장해도 합쳐짐
    assert list(out["close"]) == [9.0, 2.5]
    assert p.read_text().splitlines()[2].startswith("2026-12-01 09:30:00,2026-12-01 23:30:00,")


def test_daily_csv_is_date_only_with_adj_close(tmp_path):
    body = _yahoo_body(["2026-12-09 09:30", "2026-12-10 09:30"], [10.0, 11.0])
    body["chart"]["result"][0]["indicators"]["adjclose"] = [{"adjclose": [9.5, 11.0]}]
    df = it.fetch_yahoo("SOXX", "1d", session=FakeSession(lambda *a: FakeResp(200, body)), now=NOW)
    assert list(df.columns) == it.COLUMNS + ["adj_close"] and list(df["adj_close"]) == [9.5, 11.0]
    p = tmp_path / "d.csv"
    it.save_bars(df, p)
    lines = p.read_text().splitlines()
    assert lines[0] == "datetime,open,high,low,close,volume,adj_close" and lines[1].startswith("2026-12-09,10.0,")
    assert it.load_bars(p).index[1] == pd.Timestamp("2026-12-10", tz=NY)


def test_fetch_yahoo_10m_built_from_5m():
    seen = {}

    def handler(method, url, kw):
        seen.update(kw["params"])
        times = ["2026-12-10 09:30", "2026-12-10 09:35", "2026-12-10 09:40", "2026-12-10 15:55"]
        return FakeResp(200, _yahoo_body(times, [1.0, 2.0, 3.0, 4.0], vol=10))

    df = it.fetch_yahoo("SOXL", "10m", session=FakeSession(handler), now=NOW)
    assert seen["interval"] == "5m"
    assert [t.strftime("%H:%M") for t in df.index] == ["09:30", "09:40", "15:50"]
    assert list(df["close"]) == [2.0, 3.0, 4.0] and list(df["volume"]) == [20, 10, 10]
    assert df.loc["2026-12-10 09:30", "open"] == 1.0 and df.loc["2026-12-10 09:30", "high"] == 2.5


def test_missing_bars_report():
    idx = pd.date_range("2026-12-09 09:30", "2026-12-09 15:30", freq="60min", tz=NY).delete(2)
    half = pd.date_range("2026-11-27 09:30", "2026-11-27 12:30", freq="60min", tz=NY)
    df = pd.DataFrame({c: 1.0 for c in it.COLUMNS}, index=idx.append(half).sort_values())
    m = it.missing_bars(df, "1h", now=NOW)
    assert list(m.index) == [pd.Timestamp("2026-12-09", tz=NY)]
    assert m.iloc[0].tolist() == [7, 6, 1]                               # 조기폐장일(4개)은 정상


def test_cli_intraday_yahoo(tmp_path, monkeypatch, capsys):
    from autotrader import cli

    def fake_fetch(sym, interval, start, end, rth):
        idx = pd.date_range("2026-12-10 09:30", periods=7, freq="60min", tz=NY)
        return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 5}, index=idx)

    monkeypatch.setattr(it, "fetch_yahoo", fake_fetch)
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)
    rc = cli.main(["--env-file", str(tmp_path / "none.env"), "intraday", "--out", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "SOXX_1h_yahoo.csv").exists() and (tmp_path / "SOXL_1h_yahoo.csv").exists()
    assert "SOXL 1h [yahoo]" in capsys.readouterr().out
    def fake_alpaca(*a, **k):
        raise it.DataSourceError("Alpaca HTTP 401")

    monkeypatch.setattr(it, "fetch_alpaca", fake_alpaca)
    rc = cli.main(["--env-file", str(tmp_path / "none.env"), "intraday", "--source", "alpaca", "--out", str(tmp_path)])
    assert rc == 2   # 인증 실패 → 한 줄 오류


# ---------------------------------------------------------------------- Alpha Vantage
def _av_body(rows, interval="30min"):
    """rows: [(뉴욕 시각 문자열, 가격, 거래량)] — 실제 응답(데모 IBM 5min 2009-01)과 같은 구조."""
    return {"Meta Data": {"1. Information": f"Intraday ({interval}) open, high, low, close prices and volume",
                          "2. Symbol": "SOXL", "6. Time Zone": "US/Eastern"},
            f"Time Series ({interval})": {t: {"1. open": str(p), "2. high": str(p + 1), "3. low": str(p - 1),
                                              "4. close": str(p), "5. volume": str(v)} for t, p, v in rows}}


def _yahoo_meta(splits, listed="2015-04-01"):
    ev = {str(_ts(d)): {"date": _ts(d + " 09:30"), "numerator": n, "denominator": 1, "splitRatio": f"{n}:1"}
          for d, n in splits}
    return {"chart": {"result": [{"meta": {"firstTradeDate": _ts(listed + " 09:30")}, "timestamp": [],
                                  "events": {"splits": ev}, "indicators": {"quote": [{}]}}], "error": None}}


def test_parse_alphavantage_shape():
    df = it.parse_alphavantage(_av_body([("2009-01-05 09:30:00", 45.3, 262057), ("2009-01-05 09:25:00", 45.2, 209)],
                                        "5min"))
    assert list(df.index) == [pd.Timestamp("2009-01-05 09:25", tz=NY), pd.Timestamp("2009-01-05 09:30", tz=NY)]
    assert df["volume"].iloc[1] == 262057
    assert it.parse_alphavantage({"Information": "limit"}).empty


def test_fetch_alphavantage_months_splits_and_hourly():
    av_calls = []

    def handler(method, url, kw):
        if "finance.yahoo.com" in url:
            return FakeResp(200, _yahoo_meta([("2015-05-20", 4)]))
        p = kw["params"]
        av_calls.append(p)
        assert p["interval"] == "30min" and p["adjusted"] == "false" and p["extended_hours"] == "false"
        assert p["outputsize"] == "full" and p["apikey"] == "AVKEY"
        rows = {"2015-04": [("2015-04-01 09:30:00", 80.0, 100), ("2015-04-01 10:00:00", 84.0, 100),
                            ("2015-04-01 16:00:00", 99.0, 5000)],
                "2015-05": [("2015-05-19 15:30:00", 88.0, 100), ("2015-05-20 09:30:00", 22.5, 400)],
                "2015-06": [("2015-06-01 10:30:00", 23.0, 400)]}[p["month"]]
        return FakeResp(200, _av_body(rows))

    df = it.fetch_alphavantage("SOXL", "1h", pd.Timestamp("2010-01-01", tz=NY), pd.Timestamp("2015-07-01", tz=NY),
                               apikey="AVKEY", session=FakeSession(handler), now=NOW)
    assert [c["month"] for c in av_calls] == ["2015-04", "2015-05", "2015-06"]   # 상장 월부터
    assert df.loc["2015-04-01 09:30", "open"] == 20.0 and df.loc["2015-04-01 09:30", "close"] == 21.0  # ÷4
    assert df.loc["2015-04-01 09:30", "volume"] == 800                                         # ×4, 30분봉 2개
    assert pd.Timestamp("2015-04-01 15:30", tz=NY) not in df.index      # 16:00 봉(장 마감 후)은 제외
    assert df.loc["2015-05-19 15:30", "close"] == 22.0 and df.loc["2015-05-20 09:30", "close"] == 22.5


def test_fetch_alphavantage_partial_on_daily_limit_and_skip():
    def handler(method, url, kw):
        if "finance.yahoo.com" in url:
            return FakeResp(200, _yahoo_meta([], listed="2015-01-02"))
        m = kw["params"]["month"]
        if m == "2015-03":
            return FakeResp(200, {"Information": "Our standard API rate limit is 25 requests per day."})
        return FakeResp(200, _av_body([(f"{m}-02 10:00:00", 10.0, 1)]))

    sess = FakeSession(handler)
    with pytest.raises(it.PartialData) as e:
        it.fetch_alphavantage("SOXX", "30m", pd.Timestamp("2015-01-01", tz=NY), pd.Timestamp("2015-05-01", tz=NY),
                              apikey="k", skip_months={"2015-01"}, session=sess, now=NOW)
    asked = [kw["params"]["month"] for _, u, kw in sess.calls if "alphavantage" in u]
    assert asked == ["2015-02", "2015-03"]                              # 2015-01 건너뜀, 03 에서 한도
    assert e.value.remaining == 2 and "25 requests per day" in str(e.value)
    assert list(e.value.data.index) == [pd.Timestamp("2015-02-02 10:00", tz=NY)]


def test_fetch_alphavantage_requires_key_and_reports_errors():
    with pytest.raises(it.DataSourceError, match="ALPHAVANTAGE_API_KEY"):
        it.fetch_alphavantage("SOXX", "1h", apikey="", now=NOW)

    def handler(method, url, kw):
        if "finance.yahoo.com" in url:
            return FakeResp(200, _yahoo_meta([], listed="2015-01-02"))
        return FakeResp(200, {"Error Message": "Invalid API call."})

    with pytest.raises(it.DataSourceError, match="Invalid API call"):
        it.fetch_alphavantage("SOXX", "1h", pd.Timestamp("2015-01-01", tz=NY), pd.Timestamp("2015-02-01", tz=NY),
                              apikey="k", session=FakeSession(handler), now=NOW)


def test_cli_alphavantage_resumes_and_saves_partial(tmp_path, monkeypatch, capsys):
    from autotrader import cli
    seen = []

    def fake_av(sym, interval, start, end, apikey, rth, requests_per_minute, skip_months):
        seen.append(set(skip_months))
        idx = pd.DatetimeIndex([pd.Timestamp("2015-02-02 09:30", tz=NY)])
        part = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1}, index=idx)
        raise it.PartialData("한도", part, remaining=7)

    monkeypatch.setattr(it, "fetch_alphavantage", fake_av)
    old = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1},
                       index=pd.DatetimeIndex([pd.Timestamp("2015-01-02 09:30", tz=NY)]))
    it.save_bars(old, tmp_path / "SOXX_1h_alphavantage.csv")
    rc = cli.main(["--env-file", str(tmp_path / "none.env"), "intraday", "--source", "alphavantage",
                   "--symbols", "SOXX", "SOXL", "--out", str(tmp_path)])
    assert rc == 0 and seen == [{"2015-01"}]                            # 한도에 걸리면 다음 종목은 다음 실행에
    assert len(it.load_bars(tmp_path / "SOXX_1h_alphavantage.csv")) == 2
    assert "남은 7개월" in capsys.readouterr().out


def test_fetch_alphavantage_premium_only_is_an_error_not_resume():
    def handler(method, url, kw):
        if "finance.yahoo.com" in url:
            return FakeResp(200, _yahoo_meta([], listed="2015-01-02"))
        return FakeResp(200, {"Information": "Thank you for using Alpha Vantage! This is a premium endpoint."})

    with pytest.raises(it.DataSourceError, match="유료 전용") as e:
        it.fetch_alphavantage("SOXX", "1h", pd.Timestamp("2015-01-01", tz=NY), pd.Timestamp("2015-03-01", tz=NY),
                              apikey="k", session=FakeSession(handler), now=NOW)
    assert not isinstance(e.value, it.PartialData)


# ---------------------------------------------------------------------- 매일 갱신 · 전략용 불러오기
def _bars(idx, c=1.0):
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1}, index=idx)


def test_cli_update_resumes_from_last_saved_day(tmp_path, monkeypatch):
    from autotrader import cli
    seen = []

    def fake_alpaca(sym, interval, start, end, **kw):
        seen.append((sym, start))
        return _bars(pd.DatetimeIndex([pd.Timestamp("2026-12-18 09:30", tz=NY)]), 2.0)

    monkeypatch.setattr(it, "fetch_alpaca", fake_alpaca)
    it.save_bars(_bars(pd.date_range("2026-12-17 09:30", periods=3, freq="1min", tz=NY)),
                 tmp_path / "SOXX_1m_alpaca.csv")
    rc = cli.main(["--env-file", str(tmp_path / "none.env"), "intraday", "--source", "alpaca", "--interval", "1m",
                   "--update", "--start", "2025-01-01", "--out", str(tmp_path)])
    assert rc == 0
    assert seen == [("SOXX", pd.Timestamp("2026-12-17", tz=NY)),          # 파일 마지막 날부터
                    ("SOXL", pd.Timestamp("2025-01-01", tz=NY))]          # 파일이 없으면 --start
    assert len(it.load_bars(tmp_path / "SOXX_1m_alpaca.csv")) == 4
    rc = cli.main(["--env-file", str(tmp_path / "none.env"), "intraday", "--source", "alpaca", "--interval", "1m",
                   "--update", "--symbols", "QQQ", "--out", str(tmp_path)])
    assert rc == 2                                                        # 파일도 --start 도 없음


def test_minute_bars_prefers_alpaca_slices_and_resamples(tmp_path, caplog):
    idx = pd.date_range("2026-12-17 09:30", "2026-12-17 15:59", freq="1min", tz=NY)
    it.save_bars(_bars(idx, 5.0), tmp_path / "SOXL_1m_alpaca.csv")
    it.save_bars(_bars(idx[:3], 9.0), tmp_path / "SOXL_1m_yahoo.csv")
    now = pd.Timestamp("2026-12-18 12:00", tz=NY)
    m = it.minute_bars("soxl", "2026-12-17 10:00", "2026-12-17", data_dir=tmp_path, now=now)
    assert m.index[0] == pd.Timestamp("2026-12-17 10:00", tz=NY) and len(m) == 360 and m["close"].iloc[0] == 5.0
    h = it.minute_bars("SOXL", interval="1h", data_dir=tmp_path, now=now)
    assert len(h) == 7 and h["volume"].iloc[0] == 60 and h["volume"].iloc[-1] == 30
    with caplog.at_level("WARNING"):
        it.minute_bars("SOXL", data_dir=tmp_path, now=pd.Timestamp("2027-01-15", tz=NY))
    assert "자동 갱신이 멈췄는지" in caplog.text
    with pytest.raises(FileNotFoundError):
        it.minute_bars("QQQ", data_dir=tmp_path)
