# 시카고 컵스 2027시즌 시뮬레이션

컵스 타자 16명과 투수 31명의 2027년 예상치에서 출발해 메이저리그 한 시즌(30개 팀, 실제 일정 2,430경기)과 포스트시즌을 4만 번 돌리고, 승수와 포스트시즌 확률을 계산합니다. 예상치에는 Statcast의 기대 성적과 트리플A·더블A 기록이 들어갑니다.

**칼럼: [850점을 낸 팀의 마지막 1점: 2026 시카고 컵스](column/README.md)** (차트 84개, 사진 32장, [사진 출처](column/PHOTO_CREDITS.md))

| | 결과 |
|---|---|
| 평균 승수 | 82.1승 (중앙값 82승) |
| 열 번 중 여덟 번이 들어가는 범위 | 70~95승 |
| 포스트시즌 확률 | 43% |
| 지구 우승 확률 | 21% |
| 월드시리즈 우승 확률 | 2.8% |

2026년 12월 22일 기준입니다. 그날까지의 40인 명단과 이적을 반영했고, 직장폐쇄와 관계없이 162경기를 모두 치른다고 두었습니다.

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
| `cubs_hitters.csv` | 컵스 타자별 역할, 주 포지션(`pos`, WAR의 포지션 조정에만 사용), 계획한 타석(`pa`), 남는 타석을 나누는 비중(`weight`) |
| `cubs_pitchers.csv` | 컵스 투수별 역할, 계획한 선발 등판과 구원 이닝, 남는 몫의 비중 |
| `rosters.csv` | 2017~2027시즌 직전 12월 22일의 30개 팀 40인 명단 |
| `hitters_history.csv`, `pitchers_history.csv` | 2015~2026년 메이저리그 선수별 시즌 기록과 기대 성적 |
| `minors_hitters.csv`, `minors_pitchers.csv` | 트리플A(11)와 더블A(12) 기록 |
| `npb_movers.csv` | 일본에서 직행한 선수의 NPB 성적과 메이저리그 첫 두 시즌 |
| `team_seasons.csv`, `teams.csv`, `schedule_2027.csv` | 팀 성적, 소속 지구, 2027년 일정 |
| `params.json` | `fit.py`가 구한 계수. 기록 파일을 바꾸면 `python fit.py`로 다시 구합니다 |

`role`은 `main`(주전), `depth`(예비), `gone`(떠난 선수, "남았다면" 계산에만 사용)입니다. 부상 확률이나 불확실성의 크기는 `forecast/season.py` 위쪽의 상수이고, 한 가지 조건만 바꾼 경우는 `run.py`의 `SCENARIOS`에 추가합니다.

## 구조

```
column/                  칼럼 본문과 차트 이미지
run.py                   전체 실행
fit.py                   선수 예상치의 계수 구하기
forecast/projections.py  3년 기록에서 선수별 예상치 계산
forecast/overseas.py     일본에서 온 선수의 예상치
forecast/teams.py        명단으로 계산한 30개 팀 전력
forecast/league.py       구장 보정, 경기 점수, 일정, 순위, 포스트시즌
forecast/season.py       컵스 선수 전원의 타석·등판·이닝과 리그 시뮬레이션 연결
forecast/players.py      선수별 wRC+, 홈런, 평균자책점 분포
forecast/backtest.py     2017~2026년으로 점검
results/                 위 표와 칼럼에 쓴 결과
METHODOLOGY.md           계산 방법과 가정, 한계
```

## 데이터 출처

- 선수와 팀 기록, 명단, 일정: MLB Stats API
- 기대 성적(xwOBA, xERA)과 칼럼의 투구·타구 분석, OAA·FRV·프레이밍: Baseball Savant의 메이저리그·트리플A Statcast
- 칼럼의 OPS+·ERA+·bWAR·DRS: Baseball-Reference 공개 자료
- 일본 기록: NPB 공식 홈페이지(npb.jp)

투구 단위 원자료는 저장소에 넣지 않았고 집계값만 있습니다. 예측은 재미와 분석을 위한 것이며 구단이나 메이저리그와 관계가 없습니다.
