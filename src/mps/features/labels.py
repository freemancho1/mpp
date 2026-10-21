"""거래 완료 기준 라벨 (롱, 비용 차감 후 판정). 시간 제한 없음.

- 결정 시각: 이벤트 분봉 i 의 끝. 진입: 같은 날 분봉 i+1 의 시가에 매수 (슬리피지 반영)
  - 분봉 i+1 이 신규 진입 마감 시각 이후이거나, 분봉 i 의 일 ATR(전일까지)이 없으면 이벤트를 뺀다
- 청산: mps.execution.exits.ExitPlan 규칙을 그대로 쓴다 (백테스트·실시간 엔진과 같은 완료 기준)
  - 청산 조건이 충족될 때까지 다음 거래일로 넘어가며 따라간다. 날이 바뀔 때 ExitPlan.new_day 로 일 ATR 을 갱신한다
  - 강제 청산 시각이 설정돼 있으면(리스크 계층) 그 분봉 종가에 청산한다 (reason force_close)
  - 데이터 끝까지 완료되지 않은 이벤트는 라벨을 정할 수 없으므로 뺀다. 개수는 결과의 attrs["n_censored"]
- 청산가에도 매도 슬리피지를 반영한다
- 순수익률(net_ret)은 비율 기준으로 계산한다 (원 미만 절사는 백테스트에서 반영):
  net_ret = (청산가×(1−수수료−거래세) − 진입가×(1+수수료)) / 진입가
- label = 1 if net_ret > min_win_return else 0 (strategy.yaml entry.min_win_return, 본전 청산은 승리가 아니다). t_end(청산 분봉 끝 시각)는 purge/embargo 에 쓴다 (여러 날일 수 있다)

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

LABEL_COLUMNS: list[str] = ["entry_row", "entry_price", "stop0", "exit_row", "exit_price", "exit_reason", "net_ret",
                            "label", "t_end", "holding_minutes", "holding_days"]


def _bar_ending_at(calendar: TradingCalendar, wall: dt.time) -> int:
    m = calendar.market
    return wall.hour * 60 + wall.minute - (m.session_open.hour * 60 + m.session_open.minute) - 1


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
    c, tax = costs.commission_rate, costs.sell_tax_rate
    return (exit_price * (1 - c - tax) - entry_price * (1 + c)) / entry_price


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
          ex (청산 규칙), costs, calendar, min_win_return (승리 기준 비용 후 수익률, strategy.entry.min_win_return)
    출력: events + LABEL_COLUMNS. 진입할 수 없는 이벤트와 데이터 끝까지 완료되지 않은 이벤트는 뺀다
          attrs["n_censored"] = 완료되지 않아 뺀 이벤트 수
    """
    f = features.reset_index(drop=True)
    o = f["open"].to_numpy(np.int64)
    h = f["high"].to_numpy(np.int64)
    lo = f["low"].to_numpy(np.int64)
    c = f["close"].to_numpy(np.int64)
    bar_idx = f["bar_idx"].to_numpy(np.int64)
    end_ts = f["end_ts"].to_numpy(np.int64)
    d_atr = f["daily_atr"].to_numpy(float)
    d_ma = f["daily_ma"].to_numpy(float)
    d_prev = f["prev_close"].to_numpy(float)
    sym = f["symbol"].to_numpy()
    cutoff = entry_cutoff_bar_idx(calendar)
    force_idx = force_close_bar_idx(calendar)

    # 종목·날짜 구간 [seg_start, seg_end)
    day = pd.to_datetime(f["day"]).to_numpy()
    change = np.ones(len(f), dtype=bool)
    if len(f):
        change[1:] = (day[1:] != day[:-1]) | (sym[1:] != sym[:-1])
    seg_start = np.flatnonzero(change)
    seg_end = np.append(seg_start[1:], len(f))
    seg_of = np.cumsum(change) - 1

    out, n_censored = [], 0
    for ev in events.itertuples(index=False):
        i = int(ev.row)
        e = i + 1
        if (e >= len(f) or seg_of[e] != seg_of[i] or bar_idx[e] > cutoff
                or not (np.isfinite(d_atr[i]) and d_atr[i] > 0)):
            continue
        entry = slipped_price(int(o[e]), "buy", costs)
        plan = ExitPlan.create(entry, float(d_atr[i]), ex, costs)
        stop0 = plan.stop
        seg, start = int(seg_of[e]), e
        exit_px, reason, j_exit = None, "", -1
        while True:
            end = int(seg_end[seg])
            if force_idx is not None:
                end = start + int(np.searchsorted(bar_idx[start:end], force_idx, side="right"))
            res = plan.scan_bars(o[start:end], h[start:end], lo[start:end], c[start:end], ex, costs)
            if res is not None:
                j_exit, exit_px, reason = start + res[0], res[1], res[2]
                break
            if force_idx is not None and end > start:
                j_exit, exit_px, reason = end - 1, int(c[end - 1]), "force_close"
                break
            nxt = seg + 1
            if nxt >= len(seg_start) or sym[seg_start[nxt]] != sym[i]:
                break  # 데이터 끝: 완료되지 않음
            seg, start = nxt, int(seg_start[nxt])
            plan.new_day(float(d_atr[start]), float(d_prev[start]), float(d_ma[start]), ex, costs)
        if exit_px is None:
            n_censored += 1
            continue
        exit_fill = slipped_price(int(exit_px), "sell", costs)
        r = net_return(entry, exit_fill, costs)
        out.append({**ev._asdict(), "entry_row": e, "entry_price": entry, "stop0": stop0,
                    "exit_row": j_exit, "exit_price": exit_fill, "exit_reason": reason, "net_ret": r,
                    "label": int(r > min_win_return), "t_end": int(end_ts[j_exit]),
                    "holding_minutes": int(j_exit - e + 1), "holding_days": int(seg - seg_of[e] + 1)})
    cols = list(events.columns) + LABEL_COLUMNS
    df = pd.DataFrame(out, columns=cols)
    df.attrs["n_censored"] = n_censored
    return df
