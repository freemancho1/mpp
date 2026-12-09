"""백테스트 거래 저장소 (테이블 backtest_trades).

- 쓰는 곳: scripts/train.py (실행마다 그 실행의 거래). 읽는 곳: 통계 모듈
- 시각은 KST aware 값으로 주고받고, 저장 변환은 store/base.py 함수만 쓴다
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from mps.store.base import Repository, date_from_db, date_to_db, ts_from_db, ts_to_db

TRADE_COLUMNS: tuple[str, ...] = ("run_id", "fold", "symbol", "date", "entry_ts", "exit_ts", "entry_price",
                                  "exit_price", "qty", "net_pnl", "net_ret", "exit_reason", "exp_ret")


class BacktestTradeRepository(Repository):
    """백테스트 거래 CRUD + DataFrame 저장·조회."""

    table = "backtest_trades"
    key_columns = ("run_id", "symbol", "entry_ts")
    columns = TRADE_COLUMNS

    def upsert_frame(self, run_id: str, frame: pd.DataFrame) -> int:
        """한 실행의 거래를 저장한다. 입력: TRADE_COLUMNS(run_id 제외), entry_ts·exit_ts 는 KST aware. 출력: 행 수."""
        records: list[dict[str, Any]] = [{
            "run_id": run_id, "fold": int(row.fold), "symbol": str(row.symbol), "date": date_to_db(row.date),
            "entry_ts": ts_to_db(row.entry_ts.to_pydatetime()), "exit_ts": ts_to_db(row.exit_ts.to_pydatetime()),
            "entry_price": int(row.entry_price), "exit_price": int(row.exit_price), "qty": int(row.qty),
            "net_pnl": int(row.net_pnl), "net_ret": float(row.net_ret), "exit_reason": str(row.exit_reason),
            "exp_ret": float(row.exp_ret),
        } for row in frame.itertuples(index=False)]
        return self.upsert_many(records)

    def read_frame(self, run_id: str) -> pd.DataFrame:
        """한 실행의 거래 (진입 시각 순). 시각은 KST aware."""
        rows = self.list({"run_id": run_id}, order_by=["entry_ts", "symbol"])
        frame = pd.DataFrame(rows, columns=list(TRADE_COLUMNS))
        if frame.empty:
            return frame
        frame["date"] = frame["date"].map(date_from_db)
        frame["entry_ts"] = frame["entry_ts"].map(ts_from_db)
        frame["exit_ts"] = frame["exit_ts"].map(ts_from_db)
        return frame
