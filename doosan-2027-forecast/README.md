# 두산 베어스 2027시즌 시뮬레이션

두산 타자 27명과 투수 26명의 2027년 예상치에서 출발해 KBO 한 시즌(10개 팀, 720경기)을 4만 번 돌리고, 승수와 5강 확률을 계산합니다.

**칼럼: [리그에서 가장 잘 막은 팀은 왜 5위였나: 2026 두산 베어스](column/README.md)** (차트 93개, 선수 카드 41장, 2026년 기사 사진 링크 포함)

| | 결과 |
|---|---|
| 평균 승수 | 72.3승 (중앙값 72승) |
| 열 번 중 여덟 번이 들어가는 범위 | 61~83승 |
| 5강 확률 | 59% |
| 1위 확률 | 11% |

2026년 12월 22일 기준입니다. 이날까지 알려진 주요 FA 이동과 외국인 선수 구성(록클리어, 수아레즈, 비벤스)을 가정했습니다. 비벤스와 록클리어는 구단 공식 발표 전이고, FA 협상 중인 박치국은 남는다고 가정했습니다.

## 실행

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py              # 4만 번, 4코어에서 약 45초
python run.py --n 5000 --out out   # 빠르게 훑어보기
python metrics.py          # 2026년 WAR, FIP−, 수비 득점 등 선수 지표
python -m pytest -q
```

난수 시드를 고정했으므로 `python run.py`를 다시 돌리면 `results/`와 같은 값이 나옵니다. numpy 버전이 크게 다르면 소수점 아래가 조금 달라질 수 있습니다.

## 가정을 바꿔 보기

`data/`의 CSV만 고치면 됩니다.

| 파일 | 내용 |
|---|---|
| `hitters.csv` | 타자별 예상 wRC+, 타석, 홈런, 새 구장 홈런 배수, 2026년 타석 결과 |
| `pitchers.csv` | 투수별 역할, 선발·구원 예상 평균자책점, 등판, 빈 선발 등판의 몫, 구원 이닝 |
| `players_2026.csv` | 2026년 두산 선수 전원의 기록(2026년과 2027년 기여 비교용) |
| `offseason_moves.csv` | 이적이 다른 팀의 득점·실점에 주는 영향(필자 가정) |
| `team_seasons.csv` | 2015~2026년 팀별 승무, 득실점, 홈·원정 양 팀 합계 득점 |
| `league_2026.json` | 2026년 리그 평균과 wOBA 가중치 |
| `metrics_2026/` | KBO 타자·투수 전원의 2026년 기록과 자리별 수비 추정(지표 계산용) |

부상 확률이나 불확실성의 크기는 `forecast/season.py` 위쪽의 상수입니다. 한 가지 조건만 바꾼 경우는 `run.py`의 `SCENARIOS`에 추가합니다.

## 구조

```
column/                칼럼 본문과 차트·사진
run.py                 전체 실행
forecast/league.py     구장 보정, 경기 점수, 순위
forecast/season.py     두산 선수 전원의 타석·등판·이닝과 리그 시뮬레이션 연결
forecast/players.py    선수별 wRC+, 홈런, 평균자책점 분포와 선수별 기여 변화
forecast/backtest.py   2016~2026년으로 점검
metrics.py             2026년 WAR와 세부 지표, 2027년 예상 WAR
park_hr.py             새 구장 홈런 증가 추정(Statcast 원자료 필요)
results/               위 표와 칼럼에 쓴 결과
METHODOLOGY.md         계산 방법과 가정, 한계
```

## 데이터 출처

- 칼럼 사진(`column/images/p*.jpg`): 위키미디어 공용. 저작자와 라이선스는 칼럼의 각 사진 아래에 적었고, 사진은 이 저장소의 코드가 아니라 각자의 라이선스를 따릅니다. 언론사 사진은 저작권 때문에 파일을 싣지 않고 기사로 링크했습니다.
- KBO 팀 성적과 2026년 타석 결과: KBO 공식 홈페이지(koreabaseball.com)의 경기 기록을 직접 집계했습니다. 원자료는 저장소에 넣지 않았고 집계값만 있습니다.
- 새 구장 홈런 추정: Baseball Savant의 Statcast 타구. 원자료는 넣지 않았습니다.
- 새 구장 규격(좌우 95m, 중앙 124m): [서울신문 2026-07-16](https://www.seoul.co.kr/news/sport/baseball/2026/07/16/20260716034003)

예측은 재미와 분석을 위한 것이며 구단이나 KBO와 관계가 없습니다.
