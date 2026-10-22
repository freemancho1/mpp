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

##### 2. 모델 학습

- `fp → feature_params`, `_roll → _rolling_within_day`, `b → bars`, `g → by_day`, `logc → log_close`, `prev_c → prev_close_in_day`, `tr → true_range`, `r1 → one_minute_return`, `cum_val, cum_vol → cum_value, cum_volume`, `n → or_minutes`, `in_or → in_opening_range`, `ready → range_complete`, `width → or_width`, `net, tot → net_flow, total_flow`, `num, den → net_sum, total_sum`, `cnet, ctot → cum_net, cum_total`, `bq, aq → bid_qty, ask_qty`, `imb → book_imbalance`, `vol → volume`, `recent → recent_mean`, `d → stats`, `st → stats` (`features/features.py`)
- `ex → exit_params`, `f → rows`, `o, h, lo, c → open_prices, high_prices, low_prices, close_prices`, `d_atr, d_ma, d_prev → daily_atr, daily_ma, prev_close`, `sym → symbols`, `change → is_segment_start`, `seg_start, seg_end, seg_of → segment_start, segment_end, segment_of`, `ev → event`, `i, e → decision_row, entry_row`, `stop0 → initial_stop`, `res → hit`, `j_exit → exit_row`, `reason → exit_reason`, `r → net_ret`, `out → labeled`, `m → market`, `c → commission` (`features/labels.py`)
- `g → symbol_minutes`, `idx → bar_index`, `session → in_session`, `acml → cumulative_value`, `s → session_bars`, `b → symbol_bars`, `whole → whole_day`, `m, b, d, drop → day_minutes, day_bars, day_daily, day_dropped` (`features/minute_bars.py`)
- `t → session_ticks`, `idx → bar_index`, `g → trades`, `agg → per_bar`, `fill0 → first_close_value`, `bts → book_ts`, `pos, ok, safe → snapshot_position, has_snapshot, safe_position`, `bq, aq → bid_qty_total, ask_qty_total`, `p → prices` (`features/bars.py`)
- `m, j → minute_close, joined`, `sd → days_by_symbol`, `k, k0 → day_number, break_number`, `hit → in_window`, `key, rows, cols → affected_keys, is_affected, present` (`features/adjust.py`)
- `base → minute_only`, `m, d, pos, pairs, out → monthly, day_series, month_position, day_month, members`, `b → prices`, `r → ret_from_open`, `mem → member_prices`, `agg → context`, `idx → index_ret`, `sp → setup_params`, `open_min, end_min, lo, hi → session_open_minute, bar_end_minute, first_minute, last_minute`, `pick → is_sample`, `ev → events`, `f → features`, `lab → labels`, `vol → decision_volume`, `ref_qty → reference_qty`, `ok → executable`, `feats → model_features`, `rep → report`, `bars_by, daily_by, members_by → bars_by_symbol, daily_by_symbol, members_by_symbol`, `ds, n, cens, illiq → dataset, n_samples, n_censored, n_illiquid` (`features/universe_dataset.py`)
- `s → symbol`, `feats → decision_features`, `ds → dataset`, `m → market`, `n → name` (`features/dataset.py`)
- `clf → classifier` (속성, 예전 파일도 읽힘), `lo, hi → lower, upper`, `r → net_returns`, `p → p_win`, `exp → expected_return`, `f → file` (`models/meta.py`)
- `wf → walk_forward`, `ev_day → event_days`, `t_end → label_end_ns`, `k → fold_number`, `tr_days, te_days → train_range, test_range`, `tr_idx, te_idx → train_idx, test_idx` (`models/validation.py`)
- `y, r, ok → labels, net_returns, approved`, `cols → columns`, `preds → predictions`, `p → fold_prediction`, `m → fold_metric`, `feat_dir → feature_dir`, `min_exp → min_exp_ret`, 새 함수 `oos_summary` (`models/training.py`)
- `ds → dataset`, `rep → report`, `dset → dataset_settings`, `mdaily → minute_daily`, `adj → adjusted_close`, `snap → snapshot`, `oos → oos_predictions`, `perm → permutation`, `ok → approved`, `d, s, out → data, dataset_cfg, settings` (`models/universe_training.py`)

##### 3-1. 진입점 도출

- `sp → setup_params`, `f → features/rows`, `out → conditions`, `col → trend_column/flow_column`, `dist → low_to_vwap_atr`, `_rising → _rising_edge`, `cond, prev → condition, previous`, `wall → decision_wall_time`, `in_window → in_entry_window`, `cooldown → cooldown_bars`, `hit → candidates`, `last → last_event_bar`, `r, key, b → row_number, symbol_day, bar_number`, `ev → event_frame` (`models/setups.py`)
- `ok → approved`, `order → ranked`, `p, e → p_win, exp_ret` (`models/decision.py`)

##### 3-2. 청산점 도출

- `ex → exit_params`, `c, tax → commission, tax`, `hard → hard_stop`, `be_fill, be → breakeven_fill, breakeven`, `mult → trail_multiple`, `dist → trail_distance`, `out → candidates`, `o, h, lo, c → open_price…/open_prices…` (함수 안), `n → n_bars`, `hi_before → highest_before`, `stop_t → stop_at_bar`, `idx → hit_positions`, `t → exit_position`, `res → result`, `trail → trail_stop`, `on → breakeven_active` (`execution/exits.py`, 필드 이름은 그대로)
- `st → day_state`, `fc → force_close_at`, `conf → confidence`, `risk_won → risk_amount` (`execution/risk.py`)

##### 3-3. 거래 결과 검증

- `_move → _transition`, `_ids → _order_counter`, `e → execution` (`execution/orders.py`)
- `on_trade → on_market_trade` (공개 메서드), `oid → order_id`, `q → fill_qty`, `f → fill`, `exe → execution`, `px → estimate_price/fill_price`, `lower, upper → lower_limit, upper_limit`, `auction → is_auction`, `pos → position`, `part → cost_released`, `pending → pending_sell`, `c → registered` (`execution/sim_broker.py`)
- `_KisRef → KisOrderRef`, `tr, k → tr_ids, key`, `resp → response`, `out → output/positions`, `r → row`, `by_odno → row_by_odno`, `known → known_odnos`, `canceled → canceled_odnos`, `done → new_executions`, `oid → order_id`, `exe → execution`, `total, delta → total_filled, new_qty`, `amount, prev → total_amount, applied_amount`, `p → page_params`, `hits → matches` (`execution/kis_broker.py`)
- `_Buffer → _IntRowBuffer`, `_TICK_INT, _BOOK_INT → _TICK_INT_COLUMNS, _BOOK_INT_COLUMNS`, `st → symbol_state`, `s → symbol`, `c → carried/candidate`, `ex, fp → exit_params, feature_params`, `hist → history`, `ev → event`, `k → bar_index`, `feats → features`, `now_ev → new_events`, `x → candidate_features`, `cands → candidates`, `pred → predictions`, `pick → picked`, `idx → candidate_index`, `atr_d → daily_atr`, `est_entry → estimated_entry`, `exe → execution`, `e → entry_info`, `pos → position`, `net → net_pnl`, `_io → _ledger_records`, `end_ts → bar_end_ns`, `close_now → close_time` (`engine/engine.py`)
- `s, r → symbol, book_row`, `p, q, sd → price, qty, side`, `evs, k, ev → events, index, event` (`engine/feed.py`), `end → last_position`, `hist → history`, `d, s, prev → run_day, symbol, previous` (`engine/replay.py`)
- `s, c, mark → symbol, carried, realized_mark`, `q → query`, `out → carry`, `sym → symbol`, `e, k → entry_info, key` (`execution/ledger.py`)
- `f → rows`, `ex → exit_params`, `cutoff → cutoff_idx`, `prev_close → prev_close_by_day`, `cand_by_row → candidates_by_row`, `day_col, o_col, h_col, l_col, c_col, bar_col, ts_col → day_column, open_column, …, end_ts_column`, `d_atr, d_ma, d_prev → daily_atr_column, daily_ma_column, prev_close_column`, `sim_days → simulated_days`, `unreal → unrealized`, `entry_set → entry_day_set`, `pos → position`, `j → row_number`, `exit_px → exit_price`, `rt → trip`, `pc → prev_close`, `lower, upper → lower_limit, upper_limit`, `r0 → first_row`, `o, h, lo, c, b → open_price, high_price, low_price, close_price, bar_number`, `cands → row_candidates`, `pick → picked`, `dec → decision`, `cr → candidate`, `e → entry_row`, `atr_d → daily_atr`, `e_open → entry_open`, `plan_new → new_plan`, `vol_cap → volume_cap` (`backtest/simulator.py`)
- `k, v, s, out → key, item, secret, fixture_path` (`scripts/paper_order_test.py`)

##### 4. 거래 내역 통계

- `idx → day_index`, `s → pnl_by_exit_day`, `pnl → realized_by_day`, `ur → unrealized_by_day`, `peak → running_peak`, `mdd → max_drawdown`, `rets → daily_returns`, `sd → daily_std`, `n → n_trades`, `wins → is_win`, `gp, gl → gross_profit, gross_loss` (`backtest/metrics.py`)
- `kill → no_kill_switch`, `trades_all, days_all, unreal_all → all_trades, all_days, all_unrealized`, `fs → symbol_features`, `cands → candidates`, `pos → position_in_symbol`, `fdays, cdays → feature_days, candidate_days`, `res → result`, `unreal → unrealized` (`backtest/runner.py`), `out → results` (`scripts/backtest.py`)
