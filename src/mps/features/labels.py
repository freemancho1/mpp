"""Triple Barrier 라벨 (롱, 비용 차감 후 판정).

- 결정 시각: 이벤트 분봉 i 의 끝. 진입: 같은 날 분봉 i+1 의 시가에 매수 (슬리피지 반영)
- 배리어: 이익 = 진입가 + max(upper_atr×ATR_i, 왕복비용×min_upper_cost_mult×진입가), 손절 = 진입가 − lower_atr×ATR_i
  배리어 가격은 호가단위에 맞춘다 (이익은 올림, 손절은 내림 → 둘 다 보수적)
- 시간 제한: 진입 후 max_holding_minutes 분봉, 그리고 강제 청산 시각에 끝나는 분봉을 넘지 않는다
- 같은 분봉에서 두 배리어가 모두 닿으면 손절이 먼저라고 본다. 시가가 배리어를 넘어 시작하면 시가에 청산한다
- 청산가에도 매도 슬리피지를 반영한다
- 순수익률(net_ret)은 비율 기준으로 계산한다 (원 미만 절사는 백테스트에서 반영):
  net_ret = (청산가×(1−수수료−거래세) − 진입가×(1+수수료)) / 진입가
- label = 1 if net_ret > 0 else 0. t_end(청산 분봉 끝 시각)는 purge/embargo 에 쓴다

라벨은 정의상 미래 분봉을 쓴다. 학습 입력 피처에는 들어가지 않는다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mps.common.calendar import TradingCalendar
from mps.common.config import Costs, LabelParams
from mps.common.costs import round_trip_cost_rate, slipped_price
from mps.common.ticks import round_to_tick

LABEL_COLUMNS: list[str] = ["entry_row", "entry_price", "upper", "lower", "exit_row", "exit_price",
                            "exit_reason", "net_ret", "label", "t_end", "holding_minutes"]


def force_close_bar_idx(calendar: TradingCalendar) -> int:
    """강제 청산 시각에 끝나는 분봉의 bar_idx (예: 15:15 → 374). 이 분봉 종가가 마지막 청산 기회다."""
    m = calendar.market
    minutes = (m.session_open.hour * 60 + m.session_open.minute, calendar.force_close_wall.hour * 60
               + calendar.force_close_wall.minute)
    return minutes[1] - minutes[0] - 1


def net_return(entry_price: int, exit_price: int, costs: Costs) -> float:
    """체결가 기준 롱 왕복 순수익률 (비율, 원 미만 절사 없음)."""
    c, tax = costs.commission_rate, costs.sell_tax_rate
    return (exit_price * (1 - c - tax) - entry_price * (1 + c)) / entry_price


def barrier_prices(entry_price: int, atr: float, lp: LabelParams, costs: Costs) -> tuple[int, int]:
    """진입 체결가와 ATR(원)로 (이익 배리어, 손절 배리어) 가격을 정한다. 단위: 원."""
    table = costs.tick_size_table
    up = max(lp.upper_atr * atr, lp.min_upper_cost_mult * round_trip_cost_rate(entry_price, costs) * entry_price)
    upper = round_to_tick(entry_price + up, table, "up")
    lower = round_to_tick(max(entry_price - lp.lower_atr * atr, 1.0), table, "down")
    return upper, lower


def label_events(
    features: pd.DataFrame,
    events: pd.DataFrame,
    lp: LabelParams,
    costs: Costs,
    calendar: TradingCalendar,
) -> pd.DataFrame:
    """이벤트별 Triple Barrier 라벨을 붙인다.

    입력: features (compute_features 출력, 행 순서 그대로), events (detect_setups 출력), lp, costs, calendar
    출력: events + LABEL_COLUMNS. 진입할 수 없는 이벤트(다음 분봉 없음, 강제 청산 이후, ATR 없음)는 뺀다
    """
    f = features.reset_index(drop=True)
    o = f["open"].to_numpy(np.int64)
    h = f["high"].to_numpy(np.int64)
    lo = f["low"].to_numpy(np.int64)
    c = f["close"].to_numpy(np.int64)
    atr = f["atr"].to_numpy(float)
    bar_idx = f["bar_idx"].to_numpy(np.int64)
    end_ts = f["end_ts"].to_numpy(np.int64)
    day = f["day"].to_numpy()
    sym = f["symbol"].to_numpy()
    last_idx = force_close_bar_idx(calendar)

    out = []
    for ev in events.itertuples(index=False):
        i = int(ev.row)
        e = i + 1
        if e >= len(f) or day[e] != day[i] or sym[e] != sym[i] or bar_idx[e] > last_idx or not np.isfinite(atr[i]):
            continue
        entry = slipped_price(int(o[e]), "buy", costs)
        upper, lower = barrier_prices(entry, float(atr[i]), lp, costs)
        j_last = e + min(lp.max_holding_minutes - 1, last_idx - bar_idx[e])
        exit_px, reason, j_exit = None, "", j_last
        for j in range(e, j_last + 1):
            if o[j] <= lower and j > e:
                exit_px, reason = int(o[j]), "stop_gap"
            elif o[j] >= upper and j > e:
                exit_px, reason = int(o[j]), "target_gap"
            elif lo[j] <= lower:
                exit_px, reason = lower, "stop"
            elif h[j] >= upper:
                exit_px, reason = upper, "target"
            if exit_px is not None:
                j_exit = j
                break
        if exit_px is None:
            exit_px = int(c[j_last])
            reason = "force_close" if bar_idx[j_last] == last_idx else "time"
        exit_fill = slipped_price(exit_px, "sell", costs)
        r = net_return(entry, exit_fill, costs)
        out.append({**ev._asdict(), "entry_row": e, "entry_price": entry, "upper": upper, "lower": lower,
                    "exit_row": j_exit, "exit_price": exit_fill, "exit_reason": reason, "net_ret": r,
                    "label": int(r > 0), "t_end": int(end_ts[j_exit]),
                    "holding_minutes": int(j_exit - e + 1)})
    cols = list(events.columns) + LABEL_COLUMNS
    return pd.DataFrame(out, columns=cols)
