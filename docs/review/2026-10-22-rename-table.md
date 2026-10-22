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
