"""청산 규칙 ①~⑤ (롱, 당일 청산). 분봉을 하나씩 따라가며 판정한다.

- 쓰는 곳: 학습 라벨의 기준 구현(train/labels.py 의 벡터 계산과 같은 결과인지 테스트로 대조), 나중의 거래 모듈
- 설정: config/strategy.yaml exits (ExitParams). 비용·호가단위: common/costs.py
- DB 테이블은 읽거나 쓰지 않는다

규칙 (일 ATR 은 원 단위: 전일까지 일 ATR 비율 × 전일 종가)
- ① 초기 손절 = 진입가 − hard_stop_atr × ATR
- ② 추적 손절 = 진입 후 고점 − clamp(배수 × ATR, trail_min_pct × 고점, trail_max_pct × 고점)
- ③ 본전: 고점 ≥ 진입가 + breakeven_trigger_atr × ATR 이면 비용 본전 손절가 (고점보다 낮을 때만)
- ④ 조임: 고점 ≥ 진입가 + tighten_trigger_atr × ATR 이면 추적 배수를 tighten_trail_atr 로
- ⑤ 강제 청산: force_close 시각에 끝나는 분봉의 종가

한 분봉 안의 순서 (보수적 가정): 그 봉 전까지의 고점으로 정한 손절가를 먼저 본다 → 걸리지 않았으면 고점을 갱신한다
- 손절가 아래로 갭 하락해 시작하면 시가에 판다. 체결가는 호가단위로 내리고 slippage_ticks 틱 더 내린다
- 하한가 이하에서는 팔 수 없다고 보고 다음 분봉으로 넘긴다
- 같은 가격의 손절 후보가 여럿이면 사유 우선순위 stop > breakeven > trail (2026-10-21 결정)
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from mps.common.costs import Costs, breakeven_sell_price, round_to_tick, shift_ticks

REASON_STOP = "stop"
REASON_BREAKEVEN = "breakeven"
REASON_TRAIL = "trail"
REASON_FORCE = "force_close"


@dataclass(frozen=True)
class ExitParams:
    """청산 규칙 ①~⑤. *_atr 은 일 ATR 배수, *_pct 는 고점 대비 비율."""

    hard_stop_atr: float
    trail_atr: float
    trail_min_pct: float
    trail_max_pct: float
    breakeven_trigger_atr: float
    tighten_trigger_atr: float
    tighten_trail_atr: float
    force_close: dt.time


@dataclass(frozen=True)
class ExitFill:
    """청산 결과: 체결가(원, 슬리피지 반영), 사유."""

    price: int
    reason: str


class ExitPlan:
    """한 포지션의 청산 상태. 입력: 진입 체결가(원), 일 ATR(원), 규칙, 비용."""

    def __init__(self, entry_price: int, atr_won: float, params: ExitParams, costs: Costs) -> None:
        if atr_won <= 0:
            raise ValueError("일 ATR 은 양수여야 합니다")
        self.entry = entry_price
        self.atr = atr_won
        self.params = params
        self.costs = costs
        self.peak = float(entry_price)
        self.breakeven = breakeven_sell_price(entry_price, costs)

    def stop(self) -> tuple[float, str]:
        """지금 고점 기준 손절가(원, 실수)와 그 사유."""
        p = self.params
        hard = self.entry - p.hard_stop_atr * self.atr
        multiple = p.tighten_trail_atr if self.peak >= self.entry + p.tighten_trigger_atr * self.atr else p.trail_atr
        width = min(max(multiple * self.atr, p.trail_min_pct * self.peak), p.trail_max_pct * self.peak)
        trail = self.peak - width
        candidates = [(hard, REASON_STOP)]
        if self.peak >= self.entry + p.breakeven_trigger_atr * self.atr and self.breakeven < self.peak:
            candidates.append((float(self.breakeven), REASON_BREAKEVEN))
        candidates.append((trail, REASON_TRAIL))
        # 가장 높은 손절가. 같은 값이면 목록 앞(우선순위 높은) 사유
        best = max(price for price, _ in candidates)
        return best, next(reason for price, reason in candidates if price == best)

    def on_bar(self, open_: float, high: float, low: float, close: float, lower_limit: int,
               force_close: bool) -> ExitFill | None:
        """분봉 하나를 반영한다. 청산되면 ExitFill, 아니면 None (고점을 갱신한다)."""
        stop, reason = self.stop()
        trigger = min(open_, stop)
        # 하한가 이하로는 매도 체결을 기대할 수 없다
        if low <= stop and trigger > lower_limit:
            return ExitFill(self._sell_fill(trigger), reason)
        self.peak = max(self.peak, high)
        if force_close:
            return ExitFill(self._sell_fill(close), REASON_FORCE)
        return None

    def _sell_fill(self, price: float) -> int:
        """매도 체결가: 호가단위로 내린 뒤 슬리피지만큼 더 내린다."""
        table = self.costs.tick_size_table
        return shift_ticks(round_to_tick(price, table, "down"), -self.costs.slippage_ticks, table)
