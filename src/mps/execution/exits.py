"""포지션 청산 계획 (목표가·손절가·추적 손절·본전 손절·시간 제한·강제 청산). 롱 전용.

백테스트(분봉)와 실시간 엔진(틱)이 같은 규칙을 쓴다.
- 초기 배리어는 라벨과 같다 (mps.features.labels.barrier_prices)
- 추적 손절·본전 손절은 분봉이 끝날 때만 손절가를 올린다 (분봉 안의 고가·저가 순서를 모르므로 보수적으로)
- 같은 분봉에서 손절·목표가 모두 닿으면 손절 우선. 시가가 배리어 밖이면 시가 청산
- trailing_atr = breakeven_trigger_atr = 0 이면 청산 결과가 라벨과 같다
"""

from __future__ import annotations

from dataclasses import dataclass

from mps.common.config import Costs, ExitParams, LabelParams
from mps.common.ticks import round_to_tick
from mps.features.labels import barrier_prices


@dataclass
class ExitPlan:
    """보유 포지션 1건의 청산 계획. 가격 원, bar_idx 는 당일 분봉 번호."""

    entry_price: int
    atr: float
    target: int
    stop: int
    breakeven: int
    entry_bar_idx: int
    last_bar_idx: int        # 이 분봉 종가까지 보유 가능 (시간 제한·강제 청산 중 이른 것)
    force_close_bar_idx: int
    trailing_atr: float
    breakeven_trigger_atr: float
    highest: int = 0

    @classmethod
    def create(cls, entry_price: int, atr: float, entry_bar_idx: int, lp: LabelParams, ex: ExitParams,
               costs: Costs, force_close_bar_idx: int) -> ExitPlan:
        """진입 체결가·결정 시점 ATR(원)로 청산 계획을 만든다."""
        target, stop = barrier_prices(entry_price, atr, lp, costs)
        c, tax = costs.commission_rate, costs.sell_tax_rate
        be = round_to_tick(entry_price * (1 + c) / (1 - c - tax), costs.tick_size_table, "up")
        last = min(entry_bar_idx + lp.max_holding_minutes - 1, force_close_bar_idx)
        return cls(entry_price, atr, target, stop, be, entry_bar_idx, last, force_close_bar_idx,
                   ex.trailing_atr, ex.breakeven_trigger_atr, highest=entry_price)

    def check_bar(self, bar_idx: int, o: int, h: int, lo: int, c: int) -> tuple[int, str] | None:
        """분봉 하나에서 청산이 일어나면 (청산 기준가, 사유), 아니면 None. 슬리피지 전 가격이다."""
        first = bar_idx == self.entry_bar_idx
        if not first and o <= self.stop:
            return o, "stop_gap"
        if not first and o >= self.target:
            return o, "target_gap"
        if lo <= self.stop:
            return self.stop, "stop"
        if h >= self.target:
            return self.target, "target"
        if bar_idx >= self.last_bar_idx:
            return c, "force_close" if bar_idx == self.force_close_bar_idx else "time"
        return None

    def check_price(self, price: int) -> str | None:
        """실시간 틱 가격으로 손절·목표 도달 여부. 사유 또는 None."""
        if price <= self.stop:
            return "stop"
        if price >= self.target:
            return "target"
        return None

    def update_after_bar(self, high: int, costs: Costs) -> None:
        """분봉이 끝난 뒤 최고가를 반영해 손절가를 올린다 (내리지 않는다)."""
        self.highest = max(self.highest, high)
        table = costs.tick_size_table
        if self.trailing_atr > 0:
            trail = round_to_tick(max(self.highest - self.trailing_atr * self.atr, 1.0), table, "down")
            self.stop = max(self.stop, trail)
        if self.breakeven_trigger_atr > 0 and self.highest - self.entry_price >= self.breakeven_trigger_atr * self.atr:
            self.stop = max(self.stop, min(self.breakeven, self.target))
