# 닛폰햄 파이터스 2027시즌 시뮬레이션

닛폰햄 타자 29명과 투수 36명의 2027년 예상치에서 출발해 퍼시픽리그 한 시즌(6개 팀, 교류전 포함 팀당 143경기)을 4만 번 돌리고, 승수와 3위 이내 확률을 계산합니다.

**칼럼: [소프트뱅크만 없었다면: 2026 닛폰햄 파이터스](column/README.md)** (차트 36개, 선수 카드 59장, 사진 5장 포함)

| | 결과 |
|---|---|
| 평균 승수 | 75.8승 (중앙값 76승) |
| 열 번 중 여덟 번이 들어가는 범위 | 65~86승 |
| 3위 이내 확률 | 79% |
| 1위 확률 | 17% |

2026년 12월 22일 기준입니다. 이토 히로미의 컵스 이적, 태너 레이니 영입, 드래프트와 현역 드래프트까지 반영했습니다.

## 실행

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                      # 4만 번
python run.py --n 5000 --out out   # 빠르게 훑어보기
python -m pytest -q
```

난수 시드를 고정했으므로 `python run.py`를 다시 돌리면 `results/`와 같은 값이 나옵니다. numpy 버전이 크게 다르면 소수점 아래가 조금 달라질 수 있습니다.

## 가정을 바꿔 보기

`data/`의 CSV만 고치면 됩니다.

| 파일 | 내용 |
|---|---|
| `hitters.csv` | 타자별 역할, 예상 타석, 예비 타자의 비중(`weight`), 수동 조정 |
| `starters.csv` | 선발별 예상 등판, 예비 선발의 비중, 등판당 이닝, 수동 조정 |
| `relievers.csv` | 구원별 예상 이닝, 예비 구원의 비중, 수동 조정 |
| `hitters_history.csv`, `pitchers_history.csv` | 2024~2026년 1군 기록 집계 |
| `offseason_moves.csv` | 이적이 다른 팀의 득점·실점에 주는 영향 |
| `team_seasons.csv` | 팀별 승무, 득실점, 홈·원정 양 팀 합계 득점 |
| `league.json` | 리그 평균, wOBA 가중치, 예비 선수 수준 |

`role`은 `main`(주전), `depth`(예비), `gone`(떠난 선수, "남았다면" 계산에만 사용)입니다. 부상 확률이나 불확실성의 크기는 `forecast/season.py` 위쪽의 상수이고, 한 가지 조건만 바꾼 경우는 `run.py`의 `SCENARIOS`에 추가합니다.

## 구조

```
column/                  칼럼 본문과 차트 이미지
run.py                   전체 실행
forecast/league.py       구장 보정, 경기 점수, 일정, 순위
forecast/projections.py  3년 기록에서 선수별 예상치 계산
forecast/season.py       선수 전원의 타석·등판·이닝과 리그 시뮬레이션 연결
forecast/players.py      선수별 wRC+, 홈런, 평균자책점 분포
forecast/backtest.py     2017~2026년으로 점검
results/                 위 표와 칼럼에 쓴 결과
METHODOLOGY.md           계산 방법과 가정, 한계
```

## 데이터 출처

- NPB 팀 성적과 선수 기록: NPB 공식 홈페이지(npb.jp)의 기록을 직접 집계했습니다. 원자료는 저장소에 넣지 않았고 집계값만 있습니다.
- 태너 레이니의 투구 분석(칼럼): Baseball Savant의 트리플에이 Statcast. 원자료는 넣지 않았습니다.

예측은 재미와 분석을 위한 것이며 구단이나 NPB와 관계가 없습니다.
