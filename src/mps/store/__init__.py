"""CRUD 저장소 계층 (SQLite).

4개 모듈은 SQL 을 직접 쓰지 않고 Store 의 저장소 객체만 부른다.

    from mps.store import open_store
    with open_store() as store:            # config/paths.yaml 의 DB 파일을 열고 마이그레이션 적용
        store.targets.add("069500", "manual", note="KODEX 200")
        print(store.targets.active_symbols())
        frame = store.minute_bars.read_frame(["005930"], start=day, end=day)

저장소 목록 (모듈이 늘면 여기에 더한다)
- instruments  : 종목 마스터          (store/instruments.py)
- targets      : 수집 대상            (store/targets.py)
- universe     : 월별 학습 종목군     (store/universe.py)
- daily_bars   : 일봉                 (store/daily_bars.py)
- minute_bars  : 1분봉                (store/minute_bars.py)
- collect_log  : 수집 결과 기록       (store/collect_log.py)
- train_runs   : 학습 실행 기록       (store/train_runs.py)
- backtest_trades : 백테스트 거래     (store/backtest_trades.py)
- index_daily_bars : 지수 일봉        (store/index_daily_bars.py)
- investor_daily   : 투자자 매매동향  (store/investor_daily.py)
"""

from __future__ import annotations

from pathlib import Path

from mps.common.config import load_paths
from mps.store.backtest_trades import BacktestTradeRepository
from mps.store.collect_log import CollectLogRepository
from mps.store.daily_bars import DailyBarRepository
from mps.store.db import MEMORY, Database, StoreError
from mps.store.index_daily_bars import IndexDailyBarRepository
from mps.store.instruments import InstrumentRepository
from mps.store.investor_daily import InvestorDailyRepository
from mps.store.minute_bars import MinuteBarRepository
from mps.store.targets import TargetRepository
from mps.store.train_runs import TrainRunRepository
from mps.store.universe import UniverseRepository


class Store:
    """DB 하나와 그 위의 저장소 객체 묶음. with 문으로 쓰면 끝날 때 연결을 닫는다."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.instruments = InstrumentRepository(db)
        self.targets = TargetRepository(db)
        self.universe = UniverseRepository(db)
        self.daily_bars = DailyBarRepository(db)
        self.minute_bars = MinuteBarRepository(db)
        self.collect_log = CollectLogRepository(db)
        self.train_runs = TrainRunRepository(db)
        self.backtest_trades = BacktestTradeRepository(db)
        self.index_daily_bars = IndexDailyBarRepository(db)
        self.investor_daily = InvestorDailyRepository(db)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def open_store(path: Path | str | None = None, config_dir: Path | None = None) -> Store:
    """저장소를 연다.

    입력: path (None 이면 config/paths.yaml 의 db_file, ":memory:" 면 메모리 DB), config_dir
    출력: Store (마이그레이션 적용됨)
    """
    db_path = load_paths(config_dir).db_file if path is None else path
    return Store(Database(db_path))


__all__ = ["MEMORY", "Database", "Store", "StoreError", "open_store"]
