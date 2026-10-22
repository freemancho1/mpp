"""거래 완료 기준 라벨 (롱, 비용 차감 후 판정).

- 결정 시각: 이벤트 분봉 i 의 끝. 진입: 같은 날 분봉 i+1 의 시가에 매수 (슬리피지 반영)
  - 분봉 i+1 이 신규 진입 마감 시각 이후이거나, 분봉 i 의 일 ATR(전일까지)이 없으면 이벤트를 뺀다
- 청산: mps.execution.exits.ExitPlan 규칙을 그대로 쓴다 (백테스트·실시간 엔진과 같은 완료 기준)
  - 강제 청산 시각이 설정돼 있으면(리스크 계층, 기본 15:15) 그 분봉 종가에 청산한다 (reason force_close)
  - 강제 청산을 끄면 청산 조건이 충족될 때까지 다음 거래일로 넘어가며 따라간다 (ExitPlan.new_day 로 일 ATR 갱신)
  - 데이터 끝까지 완료되지 않은 이벤트는 라벨을 정할 수 없으므로 뺀다. 개수는 결과의 attrs["n_censored"]
- 청산가에도 매도 슬리피지를 반영한다
- 순수익률(net_ret)은 비율 기준으로 계산한다 (원 미만 절사는 백테스트에서 반영):
  net_ret = (청산가×(1−수수료−거래세) − 진입가×(1+수수료)) / 진입가
- label = 1 if net_ret > min_win_return else 0 (strategy.yaml entry.min_win_return, 본전 청산은 승리가 아니다)
- t_end(청산 분봉 끝 시각)는 워크포워드 purge/embargo 에 쓴다 (여러 날일 수 있다)

라벨은 정의상 미래 분봉을 쓴다. 학습 입력 피처에는 들어가지 않는다.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from mps.common.calendar import TradingCalendar
from mps.common.config import Costs, ExitParams
from mps.common.costs import slipped_price
from mps.execution.exits import ExitPlan

# 이벤트 열 뒤에 붙는 라벨 열
LABEL_COLUMNS: list[str] = ["entry_row", "entry_price", "stop0", "exit_row", "exit_price", "exit_reason", "net_ret",
                            "label", "t_end", "holding_minutes", "holding_days"]


def _bar_ending_at(calendar: TradingCalendar, wall: dt.time) -> int:
    """벽시계 시각 wall 에 "끝나는" 분봉의 bar_idx (예: 15:15 → 09:00 부터 375분 → 374)."""
    market = calendar.market
    minutes_from_open = wall.hour * 60 + wall.minute - (market.session_open.hour * 60 + market.session_open.minute)
    return minutes_from_open - 1


def entry_cutoff_bar_idx(calendar: TradingCalendar) -> int:
    """신규 진입 마감 시각에 끝나는 분봉의 bar_idx. 진입 분봉(결정 다음 분봉)은 이 값 이하여야 한다."""
    return _bar_ending_at(calendar, calendar.entry_cutoff_wall)


def force_close_bar_idx(calendar: TradingCalendar) -> int | None:
    """강제 청산 시각에 끝나는 분봉의 bar_idx (예: 15:15 → 374). 강제 청산을 하지 않으면 None."""
    if calendar.force_close_wall is None:
        return None
    return _bar_ending_at(calendar, calendar.force_close_wall)


def net_return(entry_price: int, exit_price: int, costs: Costs) -> float:
    """체결가 기준 롱 왕복 순수익률 (비율, 원 미만 절사 없음)."""
    commission, tax = costs.commission_rate, costs.sell_tax_rate
    # 매도 대금에서 수수료·세금을 빼고, 매수 대금에 수수료를 더한 뒤 차이를 매수가로 나눈다
    return (exit_price * (1 - commission - tax) - entry_price * (1 + commission)) / entry_price


def label_events(
    features: pd.DataFrame,
    events: pd.DataFrame,
    ex: ExitParams,
    costs: Costs,
    calendar: TradingCalendar,
    min_win_return: float = 0.0,
) -> pd.DataFrame:
    """이벤트별 완료 기준 라벨을 붙인다.

    입력: features (compute_features 출력, 종목·날짜·bar_idx 순, 행 순서 그대로), events (detect_setups 출력),
          ex (청산 규칙 ExitParams), costs, calendar, min_win_return (승리 기준 비용 후 수익률)
    출력: events + LABEL_COLUMNS. 진입할 수 없는 이벤트와 데이터 끝까지 완료되지 않은 이벤트는 뺀다
          attrs["n_censored"] = 완료되지 않아 뺀 이벤트 수
    """
    exit_params = ex
    rows = features.reset_index(drop=True)
    # 반복문 안에서 빠르게 읽으려고 열을 numpy 배열로 꺼내 둔다
    open_prices = rows["open"].to_numpy(np.int64)
    high_prices = rows["high"].to_numpy(np.int64)
    low_prices = rows["low"].to_numpy(np.int64)
    close_prices = rows["close"].to_numpy(np.int64)
    bar_idx = rows["bar_idx"].to_numpy(np.int64)
    end_ts = rows["end_ts"].to_numpy(np.int64)
    daily_atr = rows["daily_atr"].to_numpy(float)     # 전일까지의 일 ATR (원)
    daily_ma = rows["daily_ma"].to_numpy(float)       # 전일까지의 종가 이동평균 (원)
    prev_close = rows["prev_close"].to_numpy(float)   # 전일 종가 (원)
    symbols = rows["symbol"].to_numpy()
    cutoff_idx = entry_cutoff_bar_idx(calendar)
    force_idx = force_close_bar_idx(calendar)

    # 종목·날짜 구간 [segment_start, segment_end): 행이 바뀌는 곳마다 새 구간
    days = pd.to_datetime(rows["day"]).to_numpy()
    is_segment_start = np.ones(len(rows), dtype=bool)
    if len(rows):
        is_segment_start[1:] = (days[1:] != days[:-1]) | (symbols[1:] != symbols[:-1])
    segment_start = np.flatnonzero(is_segment_start)
    segment_end = np.append(segment_start[1:], len(rows))
    # 행 번호 → 그 행이 속한 구간 번호
    segment_of = np.cumsum(is_segment_start) - 1

    labeled, n_censored = [], 0
    for event in events.itertuples(index=False):
        decision_row = int(event.row)
        entry_row = decision_row + 1
        # 진입할 수 없는 이벤트는 뺀다:
        # - 다음 분봉이 없거나 다른 날(결정은 오늘, 진입은 같은 날 다음 분봉이어야 한다)
        # - 진입 분봉이 신규 진입 마감 이후
        # - 일 ATR 이 없음 (손절 폭을 정할 수 없다)
        if (entry_row >= len(rows) or segment_of[entry_row] != segment_of[decision_row]
                or bar_idx[entry_row] > cutoff_idx
                or not (np.isfinite(daily_atr[decision_row]) and daily_atr[decision_row] > 0)):
            continue
        # 진입가 = 다음 분봉 시가 + 매수 슬리피지
        entry_price = slipped_price(int(open_prices[entry_row]), "buy", costs)
        # 청산 계획: 진입가와 전일 일 ATR 로 초기 손절·추적·목표를 정한다 (엔진·백테스트와 같은 객체)
        plan = ExitPlan.create(entry_price, float(daily_atr[decision_row]), exit_params, costs)
        initial_stop = plan.stop
        segment, scan_start = int(segment_of[entry_row]), entry_row
        exit_price, exit_reason, exit_row = None, "", -1
        while True:
            scan_end = int(segment_end[segment])
            # 강제 청산을 하면 그 분봉(15:15 에 끝나는 봉)까지만 본다
            if force_idx is not None:
                scan_end = scan_start + int(np.searchsorted(bar_idx[scan_start:scan_end], force_idx, side="right"))
            # 분봉을 차례로 보며 손절·추적·목표 중 처음 닿는 곳을 찾는다
            hit = plan.scan_bars(open_prices[scan_start:scan_end], high_prices[scan_start:scan_end],
                                 low_prices[scan_start:scan_end], close_prices[scan_start:scan_end],
                                 exit_params, costs)
            if hit is not None:
                exit_row, exit_price, exit_reason = scan_start + hit[0], hit[1], hit[2]
                break
            # 조건에 안 닿았으면 강제 청산 분봉 종가에 판다
            if force_idx is not None and scan_end > scan_start:
                exit_row, exit_price, exit_reason = scan_end - 1, int(close_prices[scan_end - 1]), "force_close"
                break
            # (강제 청산을 끈 경우) 같은 종목의 다음 날로 넘어간다. 데이터가 끝이면 미완료
            next_segment = segment + 1
            if next_segment >= len(segment_start) or symbols[segment_start[next_segment]] != symbols[decision_row]:
                break
            segment, scan_start = next_segment, int(segment_start[next_segment])
            plan.new_day(float(daily_atr[scan_start]), float(prev_close[scan_start]), float(daily_ma[scan_start]),
                         exit_params, costs)
        if exit_price is None:
            n_censored += 1
            continue
        # 청산가 = 조건 가격 − 매도 슬리피지
        exit_fill = slipped_price(int(exit_price), "sell", costs)
        net_ret = net_return(entry_price, exit_fill, costs)
        labeled.append({**event._asdict(), "entry_row": entry_row, "entry_price": entry_price, "stop0": initial_stop,
                        "exit_row": exit_row, "exit_price": exit_fill, "exit_reason": exit_reason,
                        "net_ret": net_ret,
                        # 승리 = 비용 후 수익률이 최소 승리 수익률을 "넘을 때" (같으면 승리 아님)
                        "label": int(net_ret > min_win_return),
                        "t_end": int(end_ts[exit_row]),
                        "holding_minutes": int(exit_row - entry_row + 1),
                        "holding_days": int(segment - segment_of[entry_row] + 1)})
    columns = list(events.columns) + LABEL_COLUMNS
    result = pd.DataFrame(labeled, columns=columns)
    result.attrs["n_censored"] = n_censored
    return result
