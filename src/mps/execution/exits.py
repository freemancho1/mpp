"""포지션 청산 계획 (시간 제한 없는 매매 조건 청산). 롱 전용.

백테스트(분봉)·라벨(분봉)·실시간 엔진(틱)이 같은 규칙을 쓴다. 완료 기준은 아래 매매 조건뿐이다.
- ① 초기 손절: 진입가 − hard_stop_atr × 일 ATR. 진입할 때 정한다
- ② 추적 손절: 진입 후 최고가 − 추적 폭. 추적 폭 = clamp(trail_atr × 일 ATR, trail_min_pct × 고점, trail_max_pct × 고점)
- ③ 조임: 고점 − 진입가 ≥ breakeven_trigger_atr × 일 ATR 이면 손절가를 본전으로,
        본전 = 매도 슬리피지·수수료·거래세를 다 빼고도 손실이 없는 최저 손절가. 고점보다 낮을 때만 적용한다
        ≥ tighten_trigger_atr × 일 ATR 이면 추적 배수를 tighten_trail_atr 로 바꾼다 (0 이면 사용 안 함)
- ④ 목표가 (target_atr > 0 일 때만): 진입가 + target_atr × 일 ATR
- ⑤ 추세 이탈 (trend_exit 일 때만): 전일 종가 < 전일까지의 이동평균이면 그날 첫 분봉 시가에 청산

규칙
- 손절가는 올리기만 한다. 분봉이 끝날 때만 고점을 반영해 손절가를 올린다 (분봉 안 고가·저가 순서를 모르므로)
- 여러 후보가 같은 손절가면 사유는 stop(초기) > breakeven > trail 순으로 정한다 (판정 경로와 무관하게 같은 사유)
- 일 ATR 은 전일까지의 일봉 값이다. 새 거래일이 시작될 때 new_day 로 갱신하고 손절가를 다시 계산한다
- 같은 분봉에서 손절·목표가 모두 닿으면 손절 우선. 시가가 손절가·목표가 밖에서 시작하면 시가에 청산한다
- 장 마감 강제 청산·긴급 정지는 완료 기준이 아니라 리스크 계층(RiskManager)이 다룬다
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from mps.common.config import Costs, ExitParams
from mps.common.ticks import round_down_array, round_to_tick, shift_ticks

# 손절 후보가 같은 가격일 때 사유 우선순위 (큰 값이 우선)
_KIND_RANK: dict[str, int] = {"trail": 0, "breakeven": 1, "stop": 2}


@dataclass
class ExitPlan:
    """보유 포지션 1건의 청산 계획. 가격 원, atr 은 일 ATR(원)."""

    entry_price: int
    atr: float
    hard_stop: int
    breakeven: int
    target: int | None
    stop: int
    stop_kind: str = "stop"          # 지금 손절가를 정한 규칙: stop(초기)·trail·breakeven
    highest: int = 0
    started: bool = False            # 진입 분봉을 지났는지 (진입 분봉에서는 시가 갭 청산을 보지 않는다)
    pending_exit: str | None = None  # 다음 분봉 시가에 청산할 사유 (추세 이탈)

    @classmethod
    def create(cls, entry_price: int, daily_atr: float, ex: ExitParams, costs: Costs) -> ExitPlan:
        """진입 체결가(원)·전일까지의 일 ATR(원)로 청산 계획을 만든다. daily_atr 은 양수여야 한다."""
        if not (math.isfinite(daily_atr) and daily_atr > 0):
            raise ValueError(f"일 ATR 이 없거나 0 이하입니다: {daily_atr}")
        table = costs.tick_size_table
        c, tax = costs.commission_rate, costs.sell_tax_rate
        hard = round_to_tick(max(entry_price - ex.hard_stop_atr * daily_atr, 1.0), table, "down")
        # 본전: 이 손절가에서 매도 슬리피지(slippage_ticks 틱 아래 체결)를 빼도 순손익이 0 이상인 가격
        be_fill = round_to_tick(entry_price * (1 + c) / (1 - c - tax), table, "up")
        be = shift_ticks(be_fill, costs.slippage_ticks, table)
        target = round_to_tick(entry_price + ex.target_atr * daily_atr, table, "up") if ex.target_atr > 0 else None
        plan = cls(entry_price, daily_atr, hard, be, target, stop=hard, highest=entry_price)
        plan._raise_stop(ex, costs)
        return plan

    # ----- 손절가 계산 -----

    def _candidates(self, highest: float, ex: ExitParams, costs: Costs) -> list[tuple[int, str]]:
        """고점 highest 에서 성립하는 손절 후보 (가격, 규칙)."""
        table = costs.tick_size_table
        gain = highest - self.entry_price
        mult = ex.trail_atr
        if ex.tighten_trigger_atr > 0 and gain >= ex.tighten_trigger_atr * self.atr:
            mult = ex.tighten_trail_atr
        dist = min(max(mult * self.atr, ex.trail_min_pct * highest), ex.trail_max_pct * highest)
        out = [(self.hard_stop, "stop"), (round_to_tick(max(highest - dist, 1.0), table, "down"), "trail")]
        if ex.breakeven_trigger_atr > 0 and gain >= ex.breakeven_trigger_atr * self.atr:
            be = self.breakeven if self.target is None else min(self.breakeven, self.target)
            if be < highest:  # 고점 이상 손절가는 즉시 청산이 되므로 적용하지 않는다
                out.append((be, "breakeven"))
        return out

    def _raise_stop(self, ex: ExitParams, costs: Costs) -> None:
        # 같은 가격이면 정해진 우선순위로 사유를 정한다 (stop > breakeven > trail).
        # 그래야 분봉마다 올리는 경로와 scan_bars 처럼 한 번에 올리는 경로의 사유가 같다
        for price, kind in self._candidates(self.highest, ex, costs):
            if price > self.stop or (price == self.stop and _KIND_RANK[kind] > _KIND_RANK[self.stop_kind]):
                self.stop, self.stop_kind = price, kind

    # ----- 판정 -----

    def check_bar(self, o: int, h: int, lo: int, c: int) -> tuple[int, str] | None:
        """분봉 하나에서 청산이 일어나면 (청산 기준가, 사유), 아니면 None. 슬리피지 전 가격이다."""
        if self.pending_exit is not None and self.started:
            return o, self.pending_exit
        if self.started and o <= self.stop:
            return o, "stop_gap"
        if self.started and self.target is not None and o >= self.target:
            return o, "target_gap"
        if lo <= self.stop:
            return self.stop, self.stop_kind
        if self.target is not None and h >= self.target:
            return self.target, "target"
        return None

    def check_price(self, price: int) -> str | None:
        """실시간 틱 가격으로 청산 여부. 사유 또는 None (추세 이탈은 다음 틱에 바로 청산)."""
        if self.pending_exit is not None:
            return self.pending_exit
        if price <= self.stop:
            return self.stop_kind
        if self.target is not None and price >= self.target:
            return "target"
        return None

    def update_after_bar(self, high: int, ex: ExitParams, costs: Costs) -> None:
        """분봉이 끝난 뒤 고점을 반영해 손절가를 올린다 (내리지 않는다)."""
        self.started = True
        self.highest = max(self.highest, high)
        self._raise_stop(ex, costs)

    def new_day(self, daily_atr: float, prev_close: float, daily_ma: float, ex: ExitParams, costs: Costs) -> None:
        """새 거래일 시작 전에 부른다. 입력은 모두 전일까지의 일봉 값(원, 없으면 NaN)."""
        self.started = True
        if math.isfinite(daily_atr) and daily_atr > 0:
            self.atr = daily_atr
        self._raise_stop(ex, costs)
        if ex.trend_exit and math.isfinite(daily_ma) and math.isfinite(prev_close) and prev_close < daily_ma:
            self.pending_exit = "trend_exit"

    def scan_bars(self, o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, ex: ExitParams,
                  costs: Costs) -> tuple[int, int, str] | None:
        """같은 날 연속 분봉을 한 번에 본다 (라벨용 고속 경로). check_bar → update_after_bar 반복과 결과가 같다.

        출력: (청산 분봉 위치, 청산 기준가, 사유) 또는 None (청산 없음. 상태는 마지막 분봉까지 반영됨)
        """
        n = len(o)
        if n == 0:
            return None
        # 분봉 t 를 판정할 때의 고점 = t 이전 분봉까지의 최고가
        hi_before = np.maximum.accumulate(np.concatenate([[self.highest], h[:-1]]).astype(float))
        stop_t = np.maximum(float(self.stop), np.maximum.accumulate(self._best_candidate(hi_before, ex, costs)))
        hit = (lo <= stop_t) | ((h >= self.target) if self.target is not None else False)
        if self.pending_exit is not None and self.started:
            hit[0] = True
        idx = np.flatnonzero(hit)
        t = int(idx[0]) if idx.size else n
        # 청산 분봉 직전까지의 상태를 반영한 뒤 그 분봉을 스칼라 규칙으로 판정한다
        if t > 0:
            self.started = True
            self.highest = max(self.highest, int(h[:t].max()))
            self._raise_stop(ex, costs)
        if t == n:
            return None
        res = self.check_bar(int(o[t]), int(h[t]), int(lo[t]), int(c[t]))
        if res is None:  # 배열 판정과 스칼라 판정이 어긋나면 안 된다
            raise AssertionError("scan_bars 와 check_bar 판정이 다릅니다")
        return t, res[0], res[1]

    def _best_candidate(self, highest: np.ndarray, ex: ExitParams, costs: Costs) -> np.ndarray:
        # 고점별 가장 높은 손절 후보 (_candidates 의 벡터판, 호가단위 내림은 round_down_array)
        # tighten_trail_atr ≤ trail_atr (설정 검증) 이면 고점에 대해 단조 증가한다
        gain = highest - self.entry_price
        mult = np.full(len(highest), ex.trail_atr)
        if ex.tighten_trigger_atr > 0:
            mult = np.where(gain >= ex.tighten_trigger_atr * self.atr, ex.tighten_trail_atr, mult)
        dist = np.minimum(np.maximum(mult * self.atr, ex.trail_min_pct * highest), ex.trail_max_pct * highest)
        trail = round_down_array(np.maximum(highest - dist, 1.0), costs.tick_size_table).astype(float)
        best = np.maximum(float(self.hard_stop), trail)
        if ex.breakeven_trigger_atr > 0:
            be = self.breakeven if self.target is None else min(self.breakeven, self.target)
            on = (gain >= ex.breakeven_trigger_atr * self.atr) & (be < highest)
            best = np.where(on, np.maximum(best, float(be)), best)
        return best

    # ----- 저장·복구 (여러 날 보유, 재시작) -----

    def to_state(self) -> dict[str, object]:
        """원장 저장용 상태 (JSON 직렬화 가능)."""
        return asdict(self)

    @classmethod
    def from_state(cls, state: dict[str, object]) -> ExitPlan:
        """to_state 결과로 복구한다."""
        return cls(**state)  # type: ignore[arg-type]
