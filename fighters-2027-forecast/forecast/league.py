"""리그 엔진: 구장 보정, 팀 전력, 경기 단위 시뮬레이션(퍼시픽 6팀 143경기)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
SEASONS = pd.read_csv(DATA / "team_seasons.csv")
LEAGUE = json.loads((DATA / "league.json").read_text(encoding="utf-8"))
PACIFIC = ["f", "h", "l", "b", "e", "m"]
CENTRAL = ["g", "t", "db", "c", "s", "d"]
US = "f"
GAMES = 143
RUNS = LEAGUE["runs_per_game"]            # 2026년 12개 구단 경기당 득점
RUN_DISPERSION = LEAGUE["run_dispersion"]  # 감마-포아송 형상 모수. 분산 = 평균 + 평균^2 / k
HOME_EDGE = LEAGUE["home_edge"]           # 홈팀 득점은 (1+e)배, 원정팀은 (1-e)배
TIE_SHARE = LEAGUE["tie_share"]           # 두 팀 점수가 같게 뽑혔을 때 무승부로 끝나는 비율


def park_factors(season, years=3):
    """최근 3년 홈/원정 양 팀 합계 득점 비율. 표본이 적을수록 1로 당긴다."""
    x = SEASONS[SEASONS.season.between(season - years + 1, season)]
    out = {}
    for team, g in x.groupby("team"):
        n = g.home_games.sum()
        ratio = (g.home_runs_both.sum() / n) / (g.away_runs_both.sum() / g.away_games.sum())
        out[team] = 1 + (ratio - 1) * n / (n + 100)
    mean = np.mean(list(out.values()))
    return {k: v / mean for k, v in out.items()}


def neutral_ratings(season):
    """구장 영향을 뺀 공격력·실점력(12개 구단 평균 대비 비율, 0이 평균)."""
    pf = park_factors(season)
    t = SEASONS[SEASONS.season == season].set_index("team").sort_index()
    rs, ra = t.runs_scored / t.games, t.runs_allowed / t.games
    lg = rs.mean()
    half = {k: (1 + pf[k]) / 2 for k in t.index}
    return ({k: rs[k] / lg / half[k] - 1 for k in t.index},
            {k: ra[k] / lg / half[k] - 1 for k in t.index}, pf)


def schedule():
    """퍼시픽 팀이 나오는 경기: (홈, 원정, 경기 수). 리그 안 25경기씩, 교류전 상대마다 3경기."""
    games = []
    for i, a in enumerate(PACIFIC):
        for j, b in enumerate(PACIFIC[i + 1:], i + 1):
            h = 13 if (i + j) % 2 else 12
            games += [(a, b, h), (b, a, 25 - h)]
        for j, c in enumerate(CENTRAL):
            games.append((a, c, 3) if (i + j) % 2 else (c, a, 3))
    return games


def simulate_league(off, dfn, pf, n, rng, runs=RUNS, override=None):
    """시즌을 n번 돌려 퍼시픽 6팀의 승, 무, 득점, 실점을 돌려준다.

    override(): 우리 팀이 나오는 경기마다 상대 득점에 곱할 배수를 새로 뽑는 함수.
    """
    ix = {t: i for i, t in enumerate(PACIFIC)}
    W, D = np.zeros((2, 6, n), int)
    RS, RA = np.zeros((2, 6, n))
    for h, a, k in schedule():
        for _ in range(k):
            mh = runs * (1 + off[h]) * (1 + dfn[a]) * pf[h] * (1 + HOME_EDGE)
            ma = runs * (1 + off[a]) * (1 + dfn[h]) * pf[h] * (1 - HOME_EDGE)
            if override is not None and h == US:
                ma = ma * override()
            elif override is not None and a == US:
                mh = mh * override()
            x = rng.poisson(rng.gamma(RUN_DISPERSION, mh / RUN_DISPERSION, n))
            y = rng.poisson(rng.gamma(RUN_DISPERSION, ma / RUN_DISPERSION, n))
            even = x == y
            tie = even & (rng.random(n) < TIE_SHARE)
            home = (x > y) | (even & ~tie & (rng.random(n) < mh / (mh + ma)))
            for t, won, s, r in ((h, home, x, y), (a, ~home & ~tie, y, x)):
                if t in ix:
                    i = ix[t]
                    W[i] += won
                    D[i] += tie
                    RS[i] += s
                    RA[i] += r
    return W, D, RS, RA


def ranks(W, D, rng, games=GAMES):
    """승률(무승부 제외) 순위. 동률은 무작위로 가른다."""
    pct = W / (games - D) + rng.random(W.shape) * 1e-6
    return (-pct).argsort(0).argsort(0) + 1
