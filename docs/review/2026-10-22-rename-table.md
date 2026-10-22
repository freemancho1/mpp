#### 이름 변경표 (2026-10-22)

- 원칙: 뜻이 드러나는 온전한 단어. 1~2글자 이름은 반복 인덱스와 한 식 안의 수식 변수만 남긴다
- 설정 키(`config/*.yaml`)와 저장된 데이터 컬럼명(`ts`, `symbol`, `acml_value` …)은 디스크의 파일과 맞아야 해서 바꾸지 않는다
- 표기: `옛 이름 → 새 이름 (파일)`

##### 0. 공통 기반

- `v → aware`, `rem → remainder_ns`, `seconds → whole_seconds` (`common/timeutil.py`)
- `nxt`, `prv → candidate`, `t → local` (`common/calendar.py`)
- `p → clean_price/current/price_array/floor_prices`, `t → tick`, `lo/hi → below/above`, `down → rounded_down`, `bounds → band_upper_bounds`, `lower/upper → lower_limit/upper_limit` (`common/ticks.py`)
- `n → tick_shift`, `cash → cash_flow`, `entry/exit_ → entry_fill/exit_fill`, `gross/net → gross_pnl/net_pnl`, `slip → slippage_rate` (`common/costs.py`)
- `f, s, ex, en → features_cfg, setups_cfg, exits_cfg, entry_cfg`, `fp → feature_params`, `ep → exit_params`, `m, w, q → model_cfg, split_cfg, quantiles`, `wf → walk_forward`, `hh, sep, mm → hours, separator, minutes`, `rel → relative_dir`, `open_, auction, close → session_open, auction_start, session_close`, `h → holiday`, `b → band` (`common/config.py`)
- `t → created`, `fh → file_handler`, `h → handler` (`common/logging.py`)

##### 1. 데이터 수집

- 모듈 별칭 `km, kd, kw, kmst, uv → kis_minute, kis_daily, kis_ws, kis_master, universe` (scripts/, tests/)
- `EmptyLog → EmptyResultLog`, `_hhmmss → _parse_hhmmss`, `m, s → backfill_cfg, settings`, `r → row`, `t → bar_time`, `records → bars_by_ts`, `hour → page_hour`, `nxt → next_hour`, `got → page_days`, `upper → page_end`, `dead → out_of_range_days`, `done → saved_symbols`, `consecutive → consecutive_errors`, `flush → flush_batch`, `df → day_minutes` (`collect/kis_minute.py`)
- `_T_SYMBOL… → TICK_FIELD_SYMBOL…`, `_B_ASK_PX… → BOOK_FIELD_ASK_PRICE…`, `_T_MIN_FIELDS/_B_MIN_FIELDS → TICK_MIN_FIELDS/BOOK_MIN_FIELDS`, `_SIDE → _TRADE_SIDE_BY_CODE`, `_ts → _epoch_ns_at`, `parts → sections`, `n → record_length`, `_ticks/_books → _pending_ticks/_pending_books`, `_raw → _raw_files`, `_write → _write_parts`, `col → collector`, `approval → approval_key` (`collect/kis_ws.py`, `scripts/collect_realtime.py`)
- `r → response`, `resp → response_body`, `cls → error_class`, `wait → wait_seconds`, `_creds → _credentials`, `env → environment`, `_next → _next_allowed_at`, `tmp, fd, f → tmp_path, file_descriptor, file` (`collect/kis_rest.py`)
- `zf → archive`, `raw → raw_bytes`, `ln → raw_line`, `rec → record`, `pos → position`, `df → master`, `sel → selected`, `tmp → tmp_path` (`collect/kis_master.py`)
- `d, s → daily_cfg, settings`, `rows → rows_by_day`, `got → rows_in_page`, `oldest → oldest_in_page`, `last, m → last_ts, part_max`, `done → saved_symbols`, `df → symbol_daily` (`collect/kis_daily.py`)
- `d, s → data, settings`, `out → first_day_by_month / monthly_frames`, `df → daily_sorted`, `m → month_first`, `past → known_daily`, `g → by_symbol`, `n → history_days`, `last → recent`, `best → best_rank` (`collect/universe.py`)
- `out → checked`, `cols → columns`, `ask1, bid1 → best_ask, best_bid`, `px → prices`, `qty_cols → quantity_columns` (`collect/schema.py`)
- `p → path`, `df → frames`, `d → day`, `out → symbols`, `tmp → tmp_path`, `buf → buffer`, `seq → next_number` (`collect/storage.py`)
- `n_cont, n_total → n_continuous_seconds, n_session_seconds`, `lower, upper, upper_bid → lower_limit, upper_limit, max_bid`, `imb → imbalance`, `p0 → open_fair_price`, `m → signal_scale`, `x → log_price_change`, `counts, sec, offs → trade_counts, trade_seconds, sub_second_offsets`, `snap → snapshot_seconds`, `a_px, b_px → ask_level_price, bid_level_price`, `ob → orderbook`, `rngs, prev → symbol_rngs, prev_close`, `clash → existing` (`collect/synthetic.py`)
- `snaps, snap, u, out → snapshots, snapshot, monthly, out_dir` (`scripts/build_universe.py`), `counts, want → symbols_by_day, wanted` (`scripts/collect_status.py`), `res → result` (`scripts/collect_minute.py`, `collect_daily.py`)
