"""거래 캘린더와 장 구간 판정 (KRX 정규장 기준).

시각 입력은 모두 aware datetime 이어야 하며 KST 로 변환해서 판정한다.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from pathlib import Path

from mps.common.config import Market, RiskLimits, load_market, load_risk_limits, parse_hhmm
from mps.common.timeutil import kst, to_kst


class TradingCalendar:
    """거래일·장 시간 판정기.

    입력: Market (market.yaml), force_close_time (KST 'HH:MM' 또는 None, risk_limits.yaml)
    - force_close_time 이 None 이면 장 마감 강제 청산을 하지 않는다 (포지션을 다음 거래일로 넘길 수 있다)
    - 신규 진입 마감 시각 = 강제 청산 시각, 없으면 종가 동시호가 시작 시각
    """

    def __init__(self, market: Market, force_close_time: str | None) -> None:
        self.market = market
        # 강제 청산 벽시계 시각 (KST). None 이면 장 마감에 강제로 팔지 않는다
        self.force_close_wall: dt.time | None = None
        if force_close_time is not None:
            self.force_close_wall = parse_hhmm(force_close_time, "force_close_time")
            if not market.session_open < self.force_close_wall <= market.session_close:
                raise ValueError("force_close_time 은 장 시작 이후, 장 종료 이전이어야 합니다")
        # 강제 청산을 하는 날에는 그 시각 이후 새로 사면 바로 팔아야 하므로, 진입 마감 = 강제 청산 시각
        self.entry_cutoff_wall: dt.time = self.force_close_wall or market.closing_auction_start

    @classmethod
    def from_config(cls, config_dir: Path | None = None) -> TradingCalendar:
        """config/ 의 market.yaml, risk_limits.yaml 로 만든다."""
        market = load_market(config_dir)
        limits: RiskLimits = load_risk_limits(config_dir)
        return cls(market, limits.force_close_time)

    # ----- 거래일 -----

    def is_trading_day(self, day: dt.date) -> bool:
        """주말·휴장일이 아니면 True."""
        return day.weekday() < 5 and day not in self.market.holidays

    def trading_days(self, start: dt.date, end: dt.date) -> list[dt.date]:
        """start 이상 end 이하의 거래일 목록 (오름차순)."""
        return list(self._iter_trading_days(start, end))

    def _iter_trading_days(self, start: dt.date, end: dt.date) -> Iterator[dt.date]:
        # 달력 날짜를 하루씩 넘기며 주말·휴장일을 거른다 (기간이 길지 않아 단순 반복으로 충분)
        day = start
        while day <= end:
            if self.is_trading_day(day):
                yield day
            day += dt.timedelta(days=1)

    def next_trading_day(self, day: dt.date) -> dt.date:
        """day 다음(day 미포함) 거래일."""
        candidate = day + dt.timedelta(days=1)
        while not self.is_trading_day(candidate):
            candidate += dt.timedelta(days=1)
        return candidate

    def previous_trading_day(self, day: dt.date) -> dt.date:
        """day 이전(day 미포함) 거래일."""
        candidate = day - dt.timedelta(days=1)
        while not self.is_trading_day(candidate):
            candidate -= dt.timedelta(days=1)
        return candidate

    # ----- 당일 주요 시각 (KST aware) -----

    def session_open(self, day: dt.date) -> dt.datetime:
        return kst(day, self.market.session_open)

    def closing_auction_start(self, day: dt.date) -> dt.datetime:
        return kst(day, self.market.closing_auction_start)

    def session_close(self, day: dt.date) -> dt.datetime:
        return kst(day, self.market.session_close)

    def force_close_at(self, day: dt.date) -> dt.datetime | None:
        """보유 포지션 강제 청산 시각. 강제 청산을 하지 않으면 None."""
        return None if self.force_close_wall is None else kst(day, self.force_close_wall)

    def entry_cutoff_at(self, day: dt.date) -> dt.datetime:
        """신규 진입 마감 시각 (이 시각부터 진입하지 않는다)."""
        return kst(day, self.entry_cutoff_wall)

    # ----- 구간 판정 -----

    def is_continuous_session(self, when: dt.datetime) -> bool:
        """접속매매 구간(장 시작 이상, 종가 동시호가 시작 미만)이면 True."""
        local = to_kst(when)
        if not self.is_trading_day(local.date()):
            return False
        # 09:00:00 은 포함, 15:20:00 은 제외 (15:20 부터는 종가 동시호가라 즉시 체결되지 않는다)
        return self.session_open(local.date()) <= local < self.closing_auction_start(local.date())

    def is_before_entry_cutoff(self, when: dt.datetime) -> bool:
        """거래일 접속매매 구간이면서 신규 진입 마감 시각 이전이면 True (신규 진입 가능 여부의 바탕)."""
        local = to_kst(when)
        return self.is_continuous_session(local) and local < self.entry_cutoff_at(local.date())
