"""리그 엔진: 팀 전력 추정, 구장 보정, 경기 단위 시뮬레이션."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
SEASONS = pd.read_csv(DATA / "team_seasons.csv")
GAMES = 144
RUN_DISPERSION = 3.9     # 감마-포아송 형상 모수. 분산 = 평균 + 평균^2 / 3.9
TIE_SHARE = 0.27         # 두 팀 점수가 같게 뽑혔을 때 무승부로 끝나는 비율


def park_factors(season, years=3):
    """최근 3년 홈/원정 합계 득점 비율. 표본이 적을수록 1로 당긴다."""
    x = SEASONS[SEASONS.season.between(season - years + 1, season)]
    out = {}
    for team, g in x.groupby("team"):
        home_n = g.home_games.sum()
        ratio = (g.home_runs_both.sum() / home_n) / (g.away_runs_both.sum() / g.away_games.sum())
        out[team] = 1 + (ratio - 1) * home_n / (home_n + 100)
    mean = np.mean(list(out.values()))
    return {k: v / mean for k, v in out.items()}


def neutral_ratings(season):
    """구장 영향을 뺀 공격력·실점력(리그 평균 대비 비율, 0이 평균)."""
    pf = park_factors(season)
    t = SEASONS[SEASONS.season == season].set_index("team").sort_index()
    rs, ra = t.runs_scored / t.games, t.runs_allowed / t.games
    lg = rs.mean()
    half = {k: (1 + pf[k]) / 2 for k in t.index}   # 홈에서 절반만 뛴다
    return ({k: rs[k] / lg / half[k] - 1 for k in t.index},
            {k: ra[k] / lg / half[k] - 1 for k in t.index}, pf)


def simulate_league(teams, off, dfn, pf, n, rng, runs_per_game, override=None):
    """10개 팀이 서로 홈 8경기·원정 8경기씩 치르는 시즌을 n번 돌린다.

    override(home, away) -> (홈 득점 배수, 원정 득점 배수): 두산 마운드를 경기마다 넣는 자리.
    """
    ix = {t: i for i, t in enumerate(teams)}
    W, D = np.zeros((2, 10, n), int)
    RS, RA = np.zeros((2, 10, n))
    for h in teams:
        for a in teams:
            if h == a:
                continue
            for _ in range(8):
                mh = runs_per_game * (1 + off[h]) * (1 + dfn[a]) * pf[h] * 1.01
                ma = runs_per_game * (1 + off[a]) * (1 + dfn[h]) * pf[h] * 0.99
                if override is not None and "OB" in (h, a):
                    fh, fa = override(h, a)
                    mh, ma = mh * fh, ma * fa
                x = rng.poisson(rng.gamma(RUN_DISPERSION, mh / RUN_DISPERSION))
                y = rng.poisson(rng.gamma(RUN_DISPERSION, ma / RUN_DISPERSION))
                even = x == y
                tie = even & (rng.random(n) < TIE_SHARE)
                home_win = (x > y) | (even & ~tie & (rng.random(n) < mh / (mh + ma)))
                W[ix[h]] += home_win
                W[ix[a]] += ~home_win & ~tie
                D[ix[h]] += tie
                D[ix[a]] += tie
                RS[ix[h]] += x; RA[ix[h]] += y
                RS[ix[a]] += y; RA[ix[a]] += x
    return W, D, RS, RA


def ranks(W, D, rng):
    """승률(무승부 제외) 순위. 동률은 무작위로 가른다."""
    pct = W / (GAMES - D) + rng.random(W.shape) * 1e-6
    return (-pct).argsort(0).argsort(0) + 1
