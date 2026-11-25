"""MPS (Muse Pulse System) — 한국 주식 데이트레이딩 자동매매.

모듈 구성 (README.md 2·4절)
- common: 4개 모듈 공통 (설정, KST 시간, 거래 캘린더, 로깅)
- store: CRUD 저장소 계층 (SQLite). 모듈끼리는 이 계층을 거쳐 데이터를 주고받는다
- kis: KIS Open API 접근 (수집·거래 공용)
- collect → train → trade → stats: 4개 모듈. 하나씩 차례로 만든다
"""
