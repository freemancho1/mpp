"""모듈 1: 학습 데이터 수집.

흐름 (scripts/collect.py 하위 명령 순서)
1. master   : KIS 종목 마스터 → instruments                     (collect/master.py)
2. daily    : 일봉 백필 → daily_bars                            (collect/daily.py)
3. universe : 월별 거래대금 상위 → universe_members, collect_targets(universe·context)  (collect/universe.py)
4. minute   : 활성 수집 대상 분봉 백필 → minute_bars           (collect/minute.py)
탐색: catalog (마스터 종류 보기, 종목 찾기, KIS 데이터 확인)      (collect/catalog.py)

파일 역할
- quotes.py : KIS 시세 조회 (무엇을 부르고 응답을 어떻게 해석하는가). DB 를 모른다
- runtime.py: 수집 실행 공통 (결과 기록 형식, 장중 blackout, 완료된 마지막 날짜)
- 나머지     : quotes 로 받고 store 로 저장하는 단계별 실행

다른 모듈과의 관계: 학습 모듈은 이 모듈을 부르지 않고 store 의 테이블만 읽는다.
"""
