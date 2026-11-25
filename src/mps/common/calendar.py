"""거래 캘린더 (KRX 정규장 기준).

- 거래일 = 주말·휴장일(market.yaml)이 아닌 날
- 수집 모듈은 KIS 기준 종목 일봉으로 실제 거래일을 다시 확인한다. market.yaml 휴장일 목록이
  틀려도 수집이 빠지지 않게 하려는 것이다. 이 캘린더는 "오늘이 장이 서는 날인가" 같은 판정에 쓴다
- 시각 입력은 aware datetime 이어야 하며 KST 로 바꿔서 판정한다
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from pathlib import Path

from mps.common.config import Market, load_market
from mps.common.timeutil import kst


class TradingCalendar:
    """거래일·장 시간 판정기. 입력: Market (market.yaml)."""

    def __init__(self, market: Market) -> None:
        self.market = market

    @classmethod
    def from_config(cls, config_dir: Path | None = None) -> TradingCalendar:
        """config/market.yaml 로 만든다."""
        return cls(load_market(config_dir))

    def is_trading_day(self, day: dt.date) -> bool:
        """주말·휴장일이 아니면 True."""
        return day.weekday() < 5 and day not in self.market.holidays

    def trading_days(self, start: dt.date, end: dt.date) -> list[dt.date]:
        """start 이상 end 이하의 거래일 (오름차순)."""
        return list(self._iter_trading_days(start, end))

    def _iter_trading_days(self, start: dt.date, end: dt.date) -> Iterator[dt.date]:
        # 기간이 길어야 수백 일이라 하루씩 넘기는 단순 반복으로 충분하다
        day = start
        while day <= end:
            if self.is_trading_day(day):
                yield day
            day += dt.timedelta(days=1)

    def previous_trading_day(self, day: dt.date) -> dt.date:
        """day 이전(day 미포함) 거래일."""
        candidate = day - dt.timedelta(days=1)
        while not self.is_trading_day(candidate):
            candidate -= dt.timedelta(days=1)
        return candidate

    def session_open(self, day: dt.date) -> dt.datetime:
        """그날 정규장 시작 시각 (KST aware)."""
        return kst(day, self.market.session_open)

    def session_close(self, day: dt.date) -> dt.datetime:
        """그날 정규장 종료 시각 (KST aware)."""
        return kst(day, self.market.session_close)
