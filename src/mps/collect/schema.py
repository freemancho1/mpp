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
    cols: dict[str, str] = {"ts": "int64", "symbol": "object"}
    for side in ("ask", "bid"):
        for i in range(1, levels + 1):
            cols[f"{side}_px_{i}"] = "int64"
            cols[f"{side}_qty_{i}"] = "int64"
    return cols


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
    missing = [c for c in columns if c not in df.columns]
    extra = [c for c in df.columns if c not in columns]
    if missing or extra:
        raise SchemaError(f"{kind} 컬럼 불일치: 없음={missing}, 초과={extra}")
    out = df[list(columns)].copy()
    for col, dtype in columns.items():
        if dtype == "object":
            out[col] = out[col].astype(str)
        else:
            if out[col].isna().any():
                raise SchemaError(f"{kind}.{col} 에 결측값이 있습니다")
            out[col] = out[col].astype(dtype)
    ts = out["ts"].to_numpy()
    if len(ts) > 1 and (np.diff(ts) < 0).any():
        raise SchemaError(f"{kind}.ts 는 오름차순이어야 합니다")
    return out


def validate_ticks(df: pd.DataFrame) -> pd.DataFrame:
    """체결 DataFrame 을 검증하고 컬럼 순서·자료형을 맞춘 사본을 반환한다."""
    out = _check(df, TICK_COLUMNS, "ticks")
    if (out["price"] <= 0).any() or (out["qty"] <= 0).any():
        raise SchemaError("ticks.price, ticks.qty 는 양수여야 합니다")
    if not out["side"].isin([-1, 0, 1]).all():
        raise SchemaError("ticks.side 는 -1, 0, 1 중 하나여야 합니다")
    return out


def validate_orderbook(df: pd.DataFrame) -> pd.DataFrame:
    """호가 DataFrame 을 검증한다. 1호가 매도가 > 1호가 매수가, 단계별 가격 단조성을 확인한다."""
    out = _check(df, ORDERBOOK_COLUMNS, "orderbook")
    ask1, bid1 = out["ask_px_1"], out["bid_px_1"]
    if (ask1 <= bid1).any():
        raise SchemaError("orderbook: 매도 1호가는 매수 1호가보다 커야 합니다")
    for i in range(1, BOOK_LEVELS):
        if (out[f"ask_px_{i + 1}"] <= out[f"ask_px_{i}"]).any():
            raise SchemaError("orderbook: 매도호가는 단계마다 올라가야 합니다")
        if (out[f"bid_px_{i + 1}"] >= out[f"bid_px_{i}"]).any():
            raise SchemaError("orderbook: 매수호가는 단계마다 내려가야 합니다")
    qty_cols = [c for c in ORDERBOOK_COLUMNS if "_qty_" in c]
    if (out[qty_cols] < 0).to_numpy().any():
        raise SchemaError("orderbook: 잔량은 음수일 수 없습니다")
    return out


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
    out = _check(df, DAILY_COLUMNS, "daily")
    if out["ts"].duplicated().any():
        raise SchemaError("daily.ts 에 중복이 있습니다")
    if (out["volume"] < 0).any() or (out["value"] < 0).any():
        raise SchemaError("daily: 거래량·거래대금은 음수일 수 없습니다")
    traded = out["volume"] > 0
    if (out.loc[traded, "low"] > out.loc[traded, "high"]).any():
        raise SchemaError("daily: 저가가 고가보다 큽니다")
    return out


def validate_minutes(df: pd.DataFrame) -> pd.DataFrame:
    """KIS 1분봉 DataFrame 을 검증한다. 가격 양수, 저가 ≤ 시가·종가 ≤ 고가, 거래량 0 이상, ts 중복 없음."""
    out = _check(df, MINUTE_COLUMNS, "minutes")
    px = out[["open", "high", "low", "close"]]
    if (px <= 0).to_numpy().any():
        raise SchemaError("minutes: 가격은 양수여야 합니다")
    if (out["low"] > out[["open", "close"]].min(axis=1)).any() or (out["high"] < out[["open", "close"]].max(axis=1)).any():
        raise SchemaError("minutes: 저가 ≤ 시가·종가 ≤ 고가 이어야 합니다")
    if (out["volume"] < 0).any() or (out["acml_value"] < 0).any():
        raise SchemaError("minutes: 거래량·누적 거래대금은 음수일 수 없습니다")
    if out["ts"].duplicated().any():
        raise SchemaError("minutes.ts 에 중복이 있습니다")
    return out
