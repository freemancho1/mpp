"""포지션 청산 계획 (매매 조건 청산). 롱 전용.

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
    """보유 포지션 1건의 청산 계획. 가격 원, atr 은 일 ATR(원).

    필드 이름은 원장(ledger)에 저장된 상태(to_state)와 맞아야 하므로 바꾸지 않는다.
    """

    entry_price: int                 # 진입 체결가
    atr: float                       # 지금 쓰는 일 ATR (전일까지)
    hard_stop: int                   # ① 초기 손절가 (진입 때 고정)
    breakeven: int                   # ③ 본전 손절가 (비용까지 빼고 손실 없는 가장 낮은 손절가)
    target: int | None               # ④ 목표가 (없으면 None)
    stop: int                        # 지금 손절가 = 후보 중 가장 높은 값 (올리기만 한다)
    stop_kind: str = "stop"          # 지금 손절가를 정한 규칙: stop(초기)·trail·breakeven
    highest: int = 0                 # 진입 후 (끝난 분봉까지의) 최고가
    started: bool = False            # 진입 분봉을 지났는지 (진입 분봉에서는 시가 갭 청산을 보지 않는다)
    pending_exit: str | None = None  # 다음 분봉 시가에 청산할 사유 (추세 이탈)

    @classmethod
    def create(cls, entry_price: int, daily_atr: float, ex: ExitParams, costs: Costs) -> ExitPlan:
        """진입 체결가(원)·전일까지의 일 ATR(원)로 청산 계획을 만든다. daily_atr 은 양수여야 한다."""
        exit_params = ex
        if not (math.isfinite(daily_atr) and daily_atr > 0):
            raise ValueError(f"일 ATR 이 없거나 0 이하입니다: {daily_atr}")
        table = costs.tick_size_table
        commission, tax = costs.commission_rate, costs.sell_tax_rate
        # ① 초기 손절: 진입가 − 배수 × 일 ATR 을 호가단위로 내림 (최소 1원)
        hard_stop = round_to_tick(max(entry_price - exit_params.hard_stop_atr * daily_atr, 1.0), table, "down")
        # ③ 본전: 이 가격에 팔려도(수수료·세금 뒤) 손실이 없는 최저 체결가를 올림으로 구하고,
        #    매도 슬리피지(slippage_ticks 틱 아래로 체결)만큼 손절가를 위에 둔다
        breakeven_fill = round_to_tick(entry_price * (1 + commission) / (1 - commission - tax), table, "up")
        breakeven = shift_ticks(breakeven_fill, costs.slippage_ticks, table)
        # ④ 목표가: 진입가 + 배수 × 일 ATR 을 올림. 0 이면 목표 없음
        target = (round_to_tick(entry_price + exit_params.target_atr * daily_atr, table, "up")
                  if exit_params.target_atr > 0 else None)
        # 처음 손절가는 초기 손절, 고점은 진입가에서 시작한다
        plan = cls(entry_price, daily_atr, hard_stop, breakeven, target, stop=hard_stop, highest=entry_price)
        plan._raise_stop(exit_params, costs)
        return plan

    # ----- 손절가 계산 -----

    def _candidates(self, highest: float, exit_params: ExitParams, costs: Costs) -> list[tuple[int, str]]:
        """고점 highest 에서 성립하는 손절 후보 (가격, 규칙)."""
        table = costs.tick_size_table
        gain = highest - self.entry_price
        # 추적 배수: 이익이 tighten 기준을 넘으면 더 좁은 배수로 조인다
        trail_multiple = exit_params.trail_atr
        if exit_params.tighten_trigger_atr > 0 and gain >= exit_params.tighten_trigger_atr * self.atr:
            trail_multiple = exit_params.tighten_trail_atr
        # 추적 폭 = ATR 기준 폭을 고점 대비 [최소 %, 최대 %] 안으로 자른 값
        trail_distance = min(max(trail_multiple * self.atr, exit_params.trail_min_pct * highest),
                             exit_params.trail_max_pct * highest)
        candidates = [(self.hard_stop, "stop"),
                      (round_to_tick(max(highest - trail_distance, 1.0), table, "down"), "trail")]
        # ③ 본전: 이익이 기준을 넘었을 때만. 목표가가 본전보다 낮으면 목표가를 넘지 않게 한다
        if exit_params.breakeven_trigger_atr > 0 and gain >= exit_params.breakeven_trigger_atr * self.atr:
            breakeven = self.breakeven if self.target is None else min(self.breakeven, self.target)
            if breakeven < highest:  # 고점 이상 손절가는 즉시 청산이 되므로 적용하지 않는다
                candidates.append((breakeven, "breakeven"))
        return candidates

    def _raise_stop(self, exit_params: ExitParams, costs: Costs) -> None:
        """후보 중 지금 손절가보다 높은 것이 있으면 올린다 (내리지는 않는다)."""
        # 같은 가격이면 정해진 우선순위로 사유를 정한다 (stop > breakeven > trail).
        # 그래야 분봉마다 올리는 경로와 scan_bars 처럼 한 번에 올리는 경로의 사유가 같다
        for price, kind in self._candidates(self.highest, exit_params, costs):
            if price > self.stop or (price == self.stop and _KIND_RANK[kind] > _KIND_RANK[self.stop_kind]):
                self.stop, self.stop_kind = price, kind

    # ----- 판정 -----

    def check_bar(self, o: int, h: int, lo: int, c: int) -> tuple[int, str] | None:
        """분봉 하나(시가 o, 고가 h, 저가 lo, 종가 c)에서 청산이 일어나면 (청산 기준가, 사유), 아니면 None.

        슬리피지 전 가격이다. 판정 순서가 곧 우선순위다.
        """
        open_price, high_price, low_price = o, h, lo
        # ⑤ 추세 이탈 예약: 다음 분봉 시가에 청산
        if self.pending_exit is not None and self.started:
            return open_price, self.pending_exit
        # 시가가 이미 손절가 아래에서 시작(갭 하락): 손절가가 아니라 시가에 팔린다
        if self.started and open_price <= self.stop:
            return open_price, "stop_gap"
        # 시가가 이미 목표가 위에서 시작(갭 상승): 시가에 판다
        if self.started and self.target is not None and open_price >= self.target:
            return open_price, "target_gap"
        # 분봉 안에서 저가가 손절가에 닿음 (손절이 목표보다 먼저 판정된다 = 보수적)
        if low_price <= self.stop:
            return self.stop, self.stop_kind
        # 분봉 안에서 고가가 목표가에 닿음
        if self.target is not None and high_price >= self.target:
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
        # 일 ATR 을 새 값으로 (없으면 그대로 둔다). 손절가는 다시 계산하되 내려가지는 않는다
        if math.isfinite(daily_atr) and daily_atr > 0:
            self.atr = daily_atr
        self._raise_stop(ex, costs)
        # ⑤ 전일 종가가 이동평균 아래면 오늘 첫 분봉 시가에 청산하도록 예약
        if ex.trend_exit and math.isfinite(daily_ma) and math.isfinite(prev_close) and prev_close < daily_ma:
            self.pending_exit = "trend_exit"

    def scan_bars(self, o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, ex: ExitParams,
                  costs: Costs) -> tuple[int, int, str] | None:
        """같은 날 연속 분봉을 한 번에 본다 (라벨용 고속 경로). check_bar → update_after_bar 반복과 결과가 같다.

        입력: o, h, lo, c (시가·고가·저가·종가 배열, 원)
        출력: (청산 분봉 위치, 청산 기준가, 사유) 또는 None (청산 없음. 상태는 마지막 분봉까지 반영됨)
        """
        exit_params = ex
        open_prices, high_prices, low_prices, close_prices = o, h, lo, c
        n_bars = len(open_prices)
        if n_bars == 0:
            return None
        # 분봉 t 를 판정할 때의 고점 = t 이전 분봉까지의 최고가 (t 분봉 고가는 t 가 끝나야 반영된다)
        highest_before = np.maximum.accumulate(np.concatenate([[self.highest], high_prices[:-1]]).astype(float))
        # 분봉 t 의 손절가 = 지금까지 손절가와 "그 고점에서의 최고 후보"의 누적 최댓값 (올리기만 하므로)
        stop_at_bar = np.maximum(float(self.stop),
                                 np.maximum.accumulate(self._best_candidate(highest_before, exit_params, costs)))
        # 저가가 손절가에 닿거나 고가가 목표가에 닿은 분봉
        hit = (low_prices <= stop_at_bar) | ((high_prices >= self.target) if self.target is not None else False)
        if self.pending_exit is not None and self.started:
            hit[0] = True
        hit_positions = np.flatnonzero(hit)
        exit_position = int(hit_positions[0]) if hit_positions.size else n_bars
        # 청산 분봉 직전까지의 상태를 반영한 뒤 그 분봉을 스칼라 규칙으로 판정한다
        if exit_position > 0:
            self.started = True
            self.highest = max(self.highest, int(high_prices[:exit_position].max()))
            self._raise_stop(exit_params, costs)
        if exit_position == n_bars:
            return None
        result = self.check_bar(int(open_prices[exit_position]), int(high_prices[exit_position]),
                                int(low_prices[exit_position]), int(close_prices[exit_position]))
        if result is None:  # 배열 판정과 스칼라 판정이 어긋나면 안 된다
            raise AssertionError("scan_bars 와 check_bar 판정이 다릅니다")
        return exit_position, result[0], result[1]

    def _best_candidate(self, highest: np.ndarray, exit_params: ExitParams, costs: Costs) -> np.ndarray:
        """고점별 가장 높은 손절 후보 (_candidates 의 벡터판, 호가단위 내림은 round_down_array).

        tighten_trail_atr ≤ trail_atr (설정 검증) 이면 고점에 대해 단조 증가한다.
        """
        gain = highest - self.entry_price
        trail_multiple = np.full(len(highest), exit_params.trail_atr)
        if exit_params.tighten_trigger_atr > 0:
            trail_multiple = np.where(gain >= exit_params.tighten_trigger_atr * self.atr,
                                      exit_params.tighten_trail_atr, trail_multiple)
        trail_distance = np.minimum(np.maximum(trail_multiple * self.atr, exit_params.trail_min_pct * highest),
                                    exit_params.trail_max_pct * highest)
        trail_stop = round_down_array(np.maximum(highest - trail_distance, 1.0), costs.tick_size_table).astype(float)
        best = np.maximum(float(self.hard_stop), trail_stop)
        if exit_params.breakeven_trigger_atr > 0:
            breakeven = self.breakeven if self.target is None else min(self.breakeven, self.target)
            breakeven_active = (gain >= exit_params.breakeven_trigger_atr * self.atr) & (breakeven < highest)
            best = np.where(breakeven_active, np.maximum(best, float(breakeven)), best)
        return best

    # ----- 저장·복구 (여러 날 보유, 재시작) -----

    def to_state(self) -> dict[str, object]:
        """원장 저장용 상태 (JSON 직렬화 가능)."""
        return asdict(self)

    @classmethod
    def from_state(cls, state: dict[str, object]) -> ExitPlan:
        """to_state 결과로 복구한다."""
        return cls(**state)  # type: ignore[arg-type]
