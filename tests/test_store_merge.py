"""DB 합치기(store/merge.py)와 사본 만들기(Database.backup_to), collect.py export·merge 명령."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mps.store import Store, StoreError, open_store
from mps.store import merge as store_merge
from mps.store.merge import merge_collected, preview_merge
from tests.test_collect_cli import load_script


def minute(symbol: str, date: str, minute_no: int, close: int) -> dict[str, Any]:
    # ts 는 날짜·분마다 겹치지 않는 정수면 된다 (합치기는 값을 해석하지 않는다)
    ts = int(date.replace("-", "")) * 10_000 + minute_no
    return {"symbol": symbol, "ts": ts, "date": date, "open": close, "high": close, "low": close, "close": close,
            "volume": 1, "acml_value": close}


def daily(symbol: str, date: str, close: int, fetched_at: int) -> dict[str, Any]:
    return {"symbol": symbol, "date": date, "open": close, "high": close, "low": close, "close": close,
            "volume": 1, "value": close, "adjusted": 1, "fetched_at": fetched_at}


def log_row(symbol: str, date: str, status: str, checked_at: int) -> dict[str, Any]:
    return {"dataset": "minute", "symbol": symbol, "date": date, "status": status, "rows": 0, "message": "",
            "checked_at": checked_at}


def instrument(symbol: str, name: str, updated_at: int) -> dict[str, Any]:
    return {"symbol": symbol, "name": name, "market": "KOSPI", "group_code": "ST", "is_preferred": 0,
            "is_kospi200": 0, "is_spac": 0, "is_managed": 0, "is_halted": 0, "listed_date": None,
            "base_price": None, "market_cap": None, "extra_json": None, "master_date": "2026-12-01",
            "updated_at": updated_at}


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Store, Path]:
    """이 PC 의 DB(main)와 집 PC 의 DB 파일(home). 겹치는 키와 한쪽에만 있는 키를 섞어 둔다."""
    home_path = tmp_path / "home.sqlite3"
    with open_store(home_path) as home:
        home.minute_bars.upsert_many([minute("005930", "2026-11-02", 1, 999),     # 겹침: main 값이 남아야 한다
                                      minute("005930", "2026-11-03", 1, 300),     # 새 날짜
                                      minute("000660", "2026-11-02", 1, 400)])    # 새 종목
        home.daily_bars.upsert_many([daily("005930", "2026-11-02", 210, fetched_at=20),   # 나중 → 이긴다
                                     daily("000660", "2026-11-02", 410, fetched_at=5)])   # 먼저 → 진다
        home.collect_log.upsert_many([log_row("005930", "2026-11-03", "ok", 1),           # main error → ok
                                      log_row("000660", "2026-11-02", "error", 99),       # main ok 유지
                                      log_row("035420", "2026-11-02", "empty", 50)])      # main empty(10) → 나중
        home.instruments.upsert_many([instrument("005930", "삼성전자(새)", updated_at=20),
                                      instrument("000660", "SK하이닉스(옛)", updated_at=1)])
        home.targets.add("111111", "manual")
    main = open_store(tmp_path / "main.sqlite3")
    main.minute_bars.upsert_many([minute("005930", "2026-11-02", 1, 100)])
    main.daily_bars.upsert_many([daily("005930", "2026-11-02", 200, fetched_at=10),
                                 daily("000660", "2026-11-02", 400, fetched_at=10)])
    main.collect_log.upsert_many([log_row("005930", "2026-11-03", "error", 30),
                                  log_row("000660", "2026-11-02", "ok", 1),
                                  log_row("035420", "2026-11-02", "empty", 10)])
    main.instruments.upsert_many([instrument("005930", "삼성전자", updated_at=10),
                                  instrument("000660", "SK하이닉스", updated_at=10)])
    yield main, home_path
    main.close()


def test_merge_rules_per_table(pair: tuple[Store, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    main, home_path = pair
    # 날짜 묶음 경계도 지나가게 한 번에 하루씩 합친다
    monkeypatch.setattr(store_merge, "MINUTE_DAYS_PER_CHUNK", 1)
    counts = merge_collected(main, home_path)

    # 분봉: 없는 봉만 추가, 겹친 봉은 main 값 그대로
    bars = {(row["symbol"], row["date"]): row["close"] for row in main.minute_bars.list()}
    assert bars == {("005930", "2026-11-02"): 100, ("005930", "2026-11-03"): 300, ("000660", "2026-11-02"): 400}
    assert counts["minute_bars"] == 2
    # 일봉: fetched_at 이 늦은 쪽
    assert main.daily_bars.get(symbol="005930", date="2026-11-02")["close"] == 210
    assert main.daily_bars.get(symbol="000660", date="2026-11-02")["close"] == 400
    # 수집 기록: ok > empty > error, 같으면 나중 기록
    status = {(row["symbol"], row["date"]): (row["status"], row["checked_at"]) for row in main.collect_log.list()}
    assert status[("005930", "2026-11-03")] == ("ok", 1)
    assert status[("000660", "2026-11-02")] == ("ok", 1)
    assert status[("035420", "2026-11-02")] == ("empty", 50)
    # 마스터: updated_at 이 늦은 쪽
    assert main.instruments.get(symbol="005930")["name"] == "삼성전자(새)"
    assert main.instruments.get(symbol="000660")["name"] == "SK하이닉스"
    # 수집 대상은 합치지 않는다 (이 PC 설정과 일봉으로 다시 계산)
    assert main.targets.count() == 0


def test_merge_is_idempotent_and_leaves_source_untouched(pair: tuple[Store, Path]) -> None:
    main, home_path = pair
    merge_collected(main, home_path)
    again = merge_collected(main, home_path)
    assert again == {"minute_bars": 0, "instruments": 0, "daily_bars": 0, "collect_log": 0}
    with open_store(home_path) as home:
        assert home.minute_bars.count() == 3
        assert home.collect_log.get(dataset="minute", symbol="000660", date="2026-11-02")["status"] == "error"


def test_preview_counts_without_writing(pair: tuple[Store, Path]) -> None:
    main, home_path = pair
    preview = preview_merge(main, home_path)
    assert preview.source_rows["minute_bars"] == 3
    assert preview.minute_days == ("2026-11-02", "2026-11-03")
    assert preview.new_minute_ok == 1          # 005930 11-03 만 main 에 ok 가 없다
    assert main.minute_bars.count() == 1


def test_merge_refuses_bad_sources(tmp_path: Path) -> None:
    with open_store(tmp_path / "main.sqlite3") as main:
        with pytest.raises(StoreError, match="없습니다"):
            merge_collected(main, tmp_path / "missing.sqlite3")
        with pytest.raises(StoreError, match="자기 자신"):
            merge_collected(main, tmp_path / "main.sqlite3")
        # 마이그레이션 전 빈 파일 (버전 0)
        (tmp_path / "empty.sqlite3").write_bytes(b"")
        with pytest.raises(StoreError, match="스키마 버전"):
            merge_collected(main, tmp_path / "empty.sqlite3")
        # 붙였던 DB 는 실패해도 떼어 낸다 (다음 합치기가 같은 이름으로 다시 붙일 수 있게)
        assert [row["name"] for row in main.db.query("PRAGMA database_list")] == ["main"]


def test_backup_to_makes_single_file_copy(tmp_path: Path) -> None:
    with open_store(tmp_path / "main.sqlite3") as main:
        main.minute_bars.upsert_many([minute("005930", "2026-11-02", 1, 100)])
        target = main.db.backup_to(tmp_path / "out" / "copy.sqlite3")
        with pytest.raises(StoreError, match="이미 있는"):
            main.db.backup_to(target)
    # -wal 없이 파일 하나로 완결된다
    assert not Path(f"{target}-wal").exists()
    with open_store(target) as copy:
        assert copy.minute_bars.count() == 1


def test_cli_export_then_merge(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = load_script()
    home_path = tmp_path / "home.sqlite3"
    with open_store(home_path) as home:
        home.minute_bars.upsert_many([minute("005930", "2026-11-03", 1, 300)])
        home.collect_log.upsert_many([log_row("005930", "2026-11-03", "ok", 1)])

    def run(*argv: str) -> int:
        # KIS 를 부르지 않는 명령이라 클라이언트를 만들면 안 된다
        return script.main(list(argv), make_client=lambda: pytest.fail("KIS 를 부르면 안 된다"))

    assert run("merge", str(home_path), "--dry-run") == 0
    assert "새로 들어올 분봉 종목·날짜(ok): 1" in capsys.readouterr().out
    with open_store() as store:
        assert store.minute_bars.count() == 0
    assert run("merge", str(home_path)) == 0
    assert "minute_bars 1행" in capsys.readouterr().out
    with open_store() as store:
        assert store.collect_log.get(dataset="minute", symbol="005930", date="2026-11-03")["status"] == "ok"
    exported = tmp_path / "export.sqlite3"
    assert run("export", str(exported)) == 0
    assert run("export", str(exported)) == 1          # 덮어쓰지 않는다
    assert run("merge", str(tmp_path / "missing.sqlite3")) == 1
