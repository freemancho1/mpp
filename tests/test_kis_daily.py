"""KIS 일봉 수집 테스트 (가짜 서버)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import pandas as pd

from mps.collect import kis_daily
from mps.collect import storage
from mps.common.timeutil import KST, from_epoch_ns
from tests.test_kis_rest import _client, _token_response

SETTINGS = kis_daily.load_daily_settings()
SNAP = dt.date(2026, 10, 21)
DAYS = [d.strftime("%Y%m%d") for d in pd.bdate_range("2025-08-01", "2026-10-20").date]


def _row(d: str) -> dict[str, str]:
    return {"stck_bsop_date": d, "stck_oprc": "100", "stck_hgpr": "110", "stck_lwpr": "90", "stck_clpr": "105",
            "acml_vol": "1000", "acml_tr_pbmn": "105000"}


class FakeDaily:
    def __init__(self) -> None:
        self.calls: list[httpx.QueryParams] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth2/tokenP":
            return _token_response()
        p = request.url.params
        self.calls.append(p)
        if p["FID_INPUT_ISCD"] == "999999":
            return httpx.Response(200, json={"rt_cd": "0", "msg_cd": "", "msg1": "", "output2": [{}]})
        rows = sorted((d for d in DAYS if p["FID_INPUT_DATE_1"] <= d <= p["FID_INPUT_DATE_2"]), reverse=True)[:100]
        return httpx.Response(200, json={"rt_cd": "0", "msg_cd": "", "msg1": "", "output2": [_row(d) for d in rows]})


def test_fetch_daily_pages_and_close_timestamp(tmp_path: Path) -> None:
    fake = FakeDaily()
    df = kis_daily.fetch_daily(_client(tmp_path, fake), "005930", dt.date(2025, 8, 1), dt.date(2026, 10, 20),
                        True, dt.time(15, 30))
    assert len(df) == len(DAYS) and df["ts"].is_monotonic_increasing
    first = from_epoch_ns(int(df["ts"].iloc[0])).astimezone(KST)
    assert first.date() == dt.date(2025, 8, 1) and first.time() == dt.time(15, 30)
    assert all(c["FID_ORG_ADJ_PRC"] == "0" for c in fake.calls)  # 수정주가
    assert len(fake.calls) == -(-len(DAYS) // 100)


def test_run_snapshot_batches_and_resumes(tmp_path: Path) -> None:
    import dataclasses

    base = tmp_path / "daily"
    settings = dataclasses.replace(SETTINGS, batch_symbols=2)
    syms = ["005930", "000660", "999999", "035420"]
    res = kis_daily.run_daily_backfill(_client(tmp_path, FakeDaily()), syms, base, SNAP, dt.date(2026, 9, 1),
                                dt.date(2026, 10, 20), settings)
    assert (res.saved, res.empty, res.stopped) == (3, 1, "done")
    assert storage.date_symbols(base, SNAP) == {"005930", "000660", "035420"}
    assert len(list(storage.date_dir(base, SNAP).iterdir())) == 2
    fake2 = FakeDaily()
    res2 = kis_daily.run_daily_backfill(_client(tmp_path, fake2), syms, base, SNAP, dt.date(2026, 9, 1),
                                 dt.date(2026, 10, 20), settings)
    assert res2.saved == 0 and [c["FID_INPUT_ISCD"] for c in fake2.calls] == ["999999"]


def test_resume_snapshot_only_when_no_newer_trading_day(tmp_path: Path) -> None:
    import pytest

    base = tmp_path / "daily"
    with pytest.raises(ValueError):
        kis_daily.resume_snapshot_end(base, SNAP, dt.date(2026, 10, 20))  # 빈 스냅숏
    kis_daily.run_daily_backfill(_client(tmp_path, FakeDaily()), ["005930"], base, SNAP, dt.date(2026, 9, 1),
                          dt.date(2026, 10, 20), SETTINGS)
    assert kis_daily.snapshot_last_day(base, SNAP) == dt.date(2026, 10, 20)
    # 다음 날 장 시작 전: 마지막 완결 거래일이 그대로면 이어 받는다
    assert kis_daily.resume_snapshot_end(base, SNAP, dt.date(2026, 10, 20)) == dt.date(2026, 10, 20)
    # 그 뒤 거래일이 끝났으면 기간이 섞이므로 거절한다
    with pytest.raises(ValueError):
        kis_daily.resume_snapshot_end(base, SNAP, dt.date(2026, 10, 21))
