"""리스크 관리: 진입 허용 판정, 긴급 정지, 포지션 크기.

한도 값은 모두 config/risk_limits.yaml 에서 읽은 RiskLimits 를 쓴다. 이 모듈에는 한도를 완화하거나
우회하는 경로(강제 허용 플래그 등)를 두지 않는다. 한도에 한 번 닿아 거래가 멈추면 그날은 다시 열리지 않는다.

판정 순서 (check_entry)
1. 긴급 정지 파일 존재 → 거부, 당일 중단
2. 거래일·접속매매 구간·강제 청산 이전이 아니면 거부
3. 당일 중단 상태면 거부
4. 일일 손실(실현 + 미실현)이 한도에 닿으면 거부, 당일 중단
5. 연속 손실 횟수가 한도에 닿으면 거부, 당일 중단
6. 당일 진입 횟수가 한도에 닿으면 거부
7. 동시 보유 종목 수가 한도에 닿았거나 같은 종목을 이미 보유 중이면 거부
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path

from mps.common.calendar import TradingCalendar
from mps.common.config import Costs, RiskLimits
from mps.common.timeutil import kst_date


@dataclass(frozen=True)
class RiskDecision:
    """진입 판정 결과. reason 은 거부 사유 코드 (허용이면 "ok")."""

    allowed: bool
    reason: str


@dataclass
class DayState:
    """당일 리스크 상태. 금액 단위: 원."""

    day: dt.date
    trades: int = 0
    consecutive_losses: int = 0
    realized_pnl: int = 0
    halted_reason: str = ""
    history: list[int] = field(default_factory=list)  # 청산 손익 기록


class RiskManager:
    """계좌 단위 리스크 관리자.

    입력: limits, calendar, kill_switch_path (이 파일이 있으면 긴급 정지), capital (운용자금, 원. None 이면 설정값)
    """

    def __init__(self, limits: RiskLimits, calendar: TradingCalendar, kill_switch_path: Path,
                 capital: int | None = None, min_win_return: float = 0.0) -> None:
        self.limits = limits
        self.min_win_return = float(min_win_return)
        self.calendar = calendar
        self.kill_switch_path = kill_switch_path
        self.capital = int(capital if capital is not None else limits.trading_capital)
        if self.capital <= 0:
            raise ValueError("운용자금은 양수여야 합니다")
        self.state: DayState | None = None

    # ----- 상태 -----

    def _day(self, now: dt.datetime) -> DayState:
        """오늘(KST) 상태. 날짜가 바뀌면 새 상태로 시작한다 (전날 중단·손실은 넘어오지 않는다)."""
        day = kst_date(now)
        if self.state is None or self.state.day != day:
            self.state = DayState(day=day)
        return self.state

    def kill_switch_active(self) -> bool:
        """긴급 정지 파일이 있으면 True."""
        return self.kill_switch_path.exists()

    def daily_loss_limit(self) -> int:
        """일일 손실 한도 (원, 양수)."""
        return int(math.floor(self.capital * self.limits.daily_loss_limit_rate))

    def must_liquidate(self, now: dt.datetime) -> bool:
        """보유 포지션을 지금 청산해야 하면 True (긴급 정지, 또는 강제 청산을 쓸 때 그 시각 이후)."""
        if self.kill_switch_active():
            return True
        force_close_at = self.calendar.force_close_at(kst_date(now))
        return force_close_at is not None and now >= force_close_at

    # ----- 판정 -----

    def check_entry(self, now: dt.datetime, symbol: str, open_symbols: set[str],
                    unrealized_pnl: int = 0) -> RiskDecision:
        """신규 진입 가능 여부.

        입력: now (aware), symbol, open_symbols (현재 보유 종목), unrealized_pnl (보유 포지션 평가손익, 원)
        출력: RiskDecision
        """
        day_state = self._day(now)
        # 1) 긴급 정지 파일이 있으면 그날은 끝 (먼저 정해진 중단 사유가 있으면 그것을 남긴다)
        if self.kill_switch_active():
            day_state.halted_reason = day_state.halted_reason or "kill_switch"
            return RiskDecision(False, "kill_switch")
        # 2) 접속매매 구간이고 신규 진입 마감(15:15) 전이어야 한다
        if not self.calendar.is_before_entry_cutoff(now):
            return RiskDecision(False, "outside_session")
        # 3) 오늘 이미 멈췄으면 다시 열지 않는다
        if day_state.halted_reason:
            return RiskDecision(False, f"halted:{day_state.halted_reason}")
        # 4) 일일 손실 = 실현 손익 + 평가 "손실"(평가 이익은 셈하지 않는다, 보수적)
        if -(day_state.realized_pnl + min(unrealized_pnl, 0)) >= self.daily_loss_limit():
            day_state.halted_reason = "daily_loss_limit"
            return RiskDecision(False, "daily_loss_limit")
        # 5) 연속 손실
        if day_state.consecutive_losses >= self.limits.max_consecutive_losses:
            day_state.halted_reason = "consecutive_losses"
            return RiskDecision(False, "consecutive_losses")
        # 6) 하루 진입 횟수 (멈춤이 아니라 그날 추가 진입만 막는다)
        if day_state.trades >= self.limits.max_trades_per_day:
            return RiskDecision(False, "max_trades_per_day")
        # 7) 같은 종목 중복 보유 금지, 동시 보유 종목 수 상한
        if symbol in open_symbols:
            return RiskDecision(False, "already_holding")
        if len(open_symbols) >= self.limits.max_concurrent_positions:
            return RiskDecision(False, "max_concurrent_positions")
        return RiskDecision(True, "ok")

    def record_entry(self, now: dt.datetime) -> None:
        """진입 체결(일부라도)을 기록한다. 진입 횟수에 1을 더한다."""
        self._day(now).trades += 1

    def record_exit(self, now: dt.datetime, net_pnl: int, cost_basis: int) -> None:
        """포지션 청산을 기록한다.

        입력: net_pnl 비용 차감 후 손익(원), cost_basis 진입 체결금액(원, 진입가 × 수량)
        연속 손실: 손실이면 +1, 수익률(net_pnl / cost_basis)이 min_win_return 을 넘는 승리면 0,
        그 사이(0 이상 min_win_return 이하, 본전 청산 등)는 중립이라 그대로 둔다
        """
        if cost_basis <= 0:
            raise ValueError("cost_basis 는 양수여야 합니다")
        day_state = self._day(now)
        day_state.realized_pnl += int(net_pnl)
        day_state.history.append(int(net_pnl))
        if net_pnl < 0:
            day_state.consecutive_losses += 1
        elif net_pnl / cost_basis > self.min_win_return:
            day_state.consecutive_losses = 0
        if -day_state.realized_pnl >= self.daily_loss_limit():
            day_state.halted_reason = day_state.halted_reason or "daily_loss_limit"
        elif day_state.consecutive_losses >= self.limits.max_consecutive_losses:
            day_state.halted_reason = day_state.halted_reason or "consecutive_losses"

    # ----- 포지션 크기 -----

    def position_size(self, entry_price: int, stop_price: int, p_win: float, cash: int, costs: Costs) -> int:
        """진입 수량(주)을 정한다.

        입력: entry_price (예상 체결가, 원), stop_price (손절가, 원, entry_price 미만), p_win (0~1),
              cash (주문 가능 현금, 원), costs (수수료율)
        출력: 정수 주 (0 이면 진입하지 않는다)
        규칙
          - 위험 금액 = 운용자금 × risk_per_trade_rate × min(1, p_win / confidence_full_size)
          - 수량 = floor(위험 금액 / (entry_price − stop_price))
          - 종목 비중 상한: 수량 × entry_price ≤ 운용자금 × max_weight_per_symbol
          - 현금 상한: 수량 × entry_price × (1 + 수수료율) ≤ cash
        """
        if entry_price <= 0 or stop_price <= 0:
            raise ValueError("가격은 양수여야 합니다")
        if stop_price >= entry_price:
            raise ValueError("손절가는 진입가보다 낮아야 합니다 (롱)")
        if not 0 <= p_win <= 1:
            raise ValueError("p_win 은 0~1 이어야 합니다")
        # 신뢰도 배수: 승률이 confidence_full_size 이상이면 1, 낮으면 비례해서 줄인다
        confidence = min(1.0, p_win / self.limits.confidence_full_size)
        # 손절에 걸렸을 때 잃어도 되는 금액 (원)
        risk_amount = self.capital * self.limits.risk_per_trade_rate * confidence
        # 수량 = 위험 금액 ÷ 주당 손절 폭. 이후 세 가지 상한 중 가장 작은 값 (모두 내림)
        qty = math.floor(risk_amount / (entry_price - stop_price))
        qty = min(qty, math.floor(self.capital * self.limits.max_weight_per_symbol / entry_price))
        qty = min(qty, math.floor(max(cash, 0) / (entry_price * (1 + costs.commission_rate))))
        return max(int(qty), 0)
