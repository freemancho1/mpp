"""raw 체결·호가 레코드 스키마.

가상 데이터 생성기와 (나중에 붙일) KIS 수집기가 같은 스키마로 저장한다.
- ts: UNIX epoch 나노초 (int64). KST 변환은 mps.common.timeutil.from_epoch_ns 로 한다
- 가격: 원 단위 정수, 수량: 주 단위 정수
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BOOK_LEVELS: int = 10

# 체결: side 는 체결 주도 방향 (+1 매수 주도, -1 매도 주도, 0 단일가 체결)
TICK_COLUMNS: dict[str, str] = {
    "ts": "int64",
    "symbol": "object",
    "price": "int64",
    "qty": "int64",
    "side": "int8",
}


def _book_columns(levels: int) -> dict[str, str]:
    """호가 컬럼: ts, symbol, ask_px_1, ask_qty_1, … ask_px_10, ask_qty_10, bid_px_1 … (가격 원, 잔량 주)."""
    columns: dict[str, str] = {"ts": "int64", "symbol": "object"}
    for side in ("ask", "bid"):
        for level in range(1, levels + 1):
            columns[f"{side}_px_{level}"] = "int64"
            columns[f"{side}_qty_{level}"] = "int64"
    return columns


ORDERBOOK_COLUMNS: dict[str, str] = _book_columns(BOOK_LEVELS)

# KIS REST 1분봉 (raw/minute). ts 는 봉 시작 시각 (KIS stck_cntg_hour)
# - 15:19 봉 다음은 15:30 봉(종가 단일가 체결)이다. 15:20~15:29 봉은 없다
# - acml_value: 그 봉까지의 당일 누적 거래대금 (원, KIS acml_tr_pbmn)
MINUTE_COLUMNS: dict[str, str] = {
    "ts": "int64",
    "symbol": "object",
    "open": "int64",
    "high": "int64",
    "low": "int64",
    "close": "int64",
    "volume": "int64",
    "acml_value": "int64",
}


class SchemaError(ValueError):
    """레코드가 스키마에 맞지 않을 때 발생한다."""


def _check(df: pd.DataFrame, columns: dict[str, str], kind: str) -> pd.DataFrame:
    """공통 검증: 컬럼이 정확히 같은지, 결측이 없는지, 자료형을 맞추고, ts 가 오름차순인지."""
    # 빠진 컬럼도, 모르는 컬럼도 허용하지 않는다 (저장 형식이 조용히 바뀌는 것을 막는다)
    missing = [column for column in columns if column not in df.columns]
    extra = [column for column in df.columns if column not in columns]
    if missing or extra:
        raise SchemaError(f"{kind} 컬럼 불일치: 없음={missing}, 초과={extra}")
    # 컬럼 순서를 스키마 순서로 맞춘 사본 (원본은 건드리지 않는다)
    checked = df[list(columns)].copy()
    for column, dtype in columns.items():
        if dtype == "object":
            checked[column] = checked[column].astype(str)
        else:
            # 숫자 컬럼에 결측이 있으면 정수로 바꿀 수 없고, 있어서도 안 된다
            if checked[column].isna().any():
                raise SchemaError(f"{kind}.{column} 에 결측값이 있습니다")
            checked[column] = checked[column].astype(dtype)
    ts = checked["ts"].to_numpy()
    # 같은 시각은 허용(같은 초에 여러 체결), 시각이 거꾸로 가는 것만 막는다
    if len(ts) > 1 and (np.diff(ts) < 0).any():
        raise SchemaError(f"{kind}.ts 는 오름차순이어야 합니다")
    return checked


def validate_ticks(df: pd.DataFrame) -> pd.DataFrame:
    """체결 DataFrame 을 검증하고 컬럼 순서·자료형을 맞춘 사본을 반환한다."""
    checked = _check(df, TICK_COLUMNS, "ticks")
    if (checked["price"] <= 0).any() or (checked["qty"] <= 0).any():
        raise SchemaError("ticks.price, ticks.qty 는 양수여야 합니다")
    if not checked["side"].isin([-1, 0, 1]).all():
        raise SchemaError("ticks.side 는 -1, 0, 1 중 하나여야 합니다")
    return checked


def validate_orderbook(df: pd.DataFrame) -> pd.DataFrame:
    """호가 DataFrame 을 검증한다. 1호가 매도가 > 1호가 매수가, 단계별 가격 단조성을 확인한다."""
    checked = _check(df, ORDERBOOK_COLUMNS, "orderbook")
    # 매도 1호가가 매수 1호가 이하면 호가가 비었거나(0) 잘못 해석된 것이다
    best_ask, best_bid = checked["ask_px_1"], checked["bid_px_1"]
    if (best_ask <= best_bid).any():
        raise SchemaError("orderbook: 매도 1호가는 매수 1호가보다 커야 합니다")
    # 단계가 깊어질수록 매도호가는 올라가고 매수호가는 내려가야 한다
    for level in range(1, BOOK_LEVELS):
        if (checked[f"ask_px_{level + 1}"] <= checked[f"ask_px_{level}"]).any():
            raise SchemaError("orderbook: 매도호가는 단계마다 올라가야 합니다")
        if (checked[f"bid_px_{level + 1}"] >= checked[f"bid_px_{level}"]).any():
            raise SchemaError("orderbook: 매수호가는 단계마다 내려가야 합니다")
    quantity_columns = [column for column in ORDERBOOK_COLUMNS if "_qty_" in column]
    if (checked[quantity_columns] < 0).to_numpy().any():
        raise SchemaError("orderbook: 잔량은 음수일 수 없습니다")
    return checked


# KIS REST 일봉 (raw/daily). ts 는 그날 장 마감 시각(15:30 KST): 일봉 값은 이 시각 이후에만 알 수 있다
# - value: 거래대금 (원), adjusted: 수정주가 여부
DAILY_COLUMNS: dict[str, str] = {
    "ts": "int64",
    "symbol": "object",
    "open": "int64",
    "high": "int64",
    "low": "int64",
    "close": "int64",
    "volume": "int64",
    "value": "int64",
    "adjusted": "bool",
}


def validate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """한 종목 일봉 DataFrame 을 검증한다. ts 오름차순·중복 없음, 거래량·거래대금 0 이상, 거래 있는 날 저가 ≤ 고가."""
    checked = _check(df, DAILY_COLUMNS, "daily")
    if checked["ts"].duplicated().any():
        raise SchemaError("daily.ts 에 중복이 있습니다")
    if (checked["volume"] < 0).any() or (checked["value"] < 0).any():
        raise SchemaError("daily: 거래량·거래대금은 음수일 수 없습니다")
    # 거래가 없던 날은 KIS 가 가격을 0 으로 주기도 해서, 거래가 있던 날만 저가 ≤ 고가를 본다
    traded = checked["volume"] > 0
    if (checked.loc[traded, "low"] > checked.loc[traded, "high"]).any():
        raise SchemaError("daily: 저가가 고가보다 큽니다")
    return checked


def validate_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """KIS 1분봉 DataFrame 을 검증한다. 가격 양수, 저가 ≤ 시가·종가 ≤ 고가, 거래량 0 이상, ts 중복 없음."""
    checked = _check(df, MINUTE_COLUMNS, "minutes")
    prices = checked[["open", "high", "low", "close"]]
    if (prices <= 0).to_numpy().any():
        raise SchemaError("minutes: 가격은 양수여야 합니다")
    # 봉 모양 검사: 저가는 시가·종가보다 높을 수 없고, 고가는 낮을 수 없다
    body_low = checked[["open", "close"]].min(axis=1)
    body_high = checked[["open", "close"]].max(axis=1)
    if (checked["low"] > body_low).any() or (checked["high"] < body_high).any():
        raise SchemaError("minutes: 저가 ≤ 시가·종가 ≤ 고가 이어야 합니다")
    if (checked["volume"] < 0).any() or (checked["acml_value"] < 0).any():
        raise SchemaError("minutes: 거래량·누적 거래대금은 음수일 수 없습니다")
    if checked["ts"].duplicated().any():
        raise SchemaError("minutes.ts 에 중복이 있습니다")
    return checked
