"""리그 엔진: 30개 팀, 2027년 실제 일정 2430경기, 순위와 포스트시즌."""
import numpy as np
import pandas as pd
from .projections import DATA

TEAMS = pd.read_csv(DATA / "teams.csv").set_index("team").sort_index()
SEASONS = pd.read_csv(DATA / "team_seasons.csv")
SCHEDULE = pd.read_csv(DATA / "schedule_2027.csv")
IDS = list(TEAMS.index)
IX = {t: i for i, t in enumerate(IDS)}
US = IX[112]                  # 시카고 컵스
RUNS = 4.48                   # 2026년 팀당 경기 득점
DISPERSION = 3.45             # 감마-포아송 형상 모수. 분산 = 평균 + 평균^2 / k (2026년 경기 점수)
HOME_EDGE = 0.034             # 홈 승률 53.1%(2024~2026년)가 되는 득점 이점
GROUPS = TEAMS.league + TEAMS.division


def park_factors(season, years=3):
    """직전까지 years년의 홈/원정 양 팀 합계 득점 비율. 표본이 적을수록 1로 당긴다."""
    g = SEASONS[SEASONS.season.between(season - years + 1, season)].groupby("team").sum()
    ratio = (g.home_runs_both / g.home_games) / (g.away_runs_both / (g.games - g.home_games))
    pf = 1 + (ratio - 1) * g.home_games / (g.home_games + 100)
    return (pf / pf.mean()).reindex(IDS).to_numpy()


def neutral(season):
    """구장 영향을 뺀 경기당 득점·실점(리그 평균 대비 비율, 0이 평균)."""
    t = SEASONS[SEASONS.season == season].set_index("team").reindex(IDS)
    half = (1 + park_factors(season)) / 2
    rs, ra = t.runs_scored / t.games, t.runs_allowed / t.games
    return (rs / rs.mean() / half - 1).to_numpy(), (ra / rs.mean() / half - 1).to_numpy()


def expected(off, dfn, pf, h, a):
    """홈팀 h와 원정팀 a의 기대 득점."""
    return (RUNS * (1 + off[h]) * (1 + dfn[a]) * pf[h] * (1 + HOME_EDGE),
            RUNS * (1 + off[a]) * (1 + dfn[h]) * pf[h] * (1 - HOME_EDGE))


def simulate(off, dfn, pf, n, rng, our_pitching=None, chunk=2000):
    """off, dfn: (30, n). our_pitching(m): 컵스 경기 m개에 쓸 실점 배수 (m, n)."""
    W, RS, RA = np.zeros((3, 30, n), np.int32)
    H2H = np.zeros((30, n), np.int16)          # 컵스가 각 팀에 거둔 승수
    for g in SCHEDULE.itertuples():
        h, a, k = IX[g.home], IX[g.away], g.games
        mh, ma = expected(off, dfn, pf, h, a)
        mh, ma = np.broadcast_to(mh, (k, n)), np.broadcast_to(ma, (k, n))
        if our_pitching is not None and h == US:
            ma = ma / (1 + dfn[h]) * our_pitching(k)
        elif our_pitching is not None and a == US:
            mh = mh / (1 + dfn[a]) * our_pitching(k)
        x, y = (rng.poisson(m * rng.standard_gamma(DISPERSION, (k, n)) / DISPERSION) for m in (mh, ma))
        # 연장: 점수가 같으면 기대 득점의 비율로 가르고 이긴 쪽에 한 점을 준다
        extra = x == y
        home = np.where(extra, rng.random((k, n)) < mh / (mh + ma), x > y)
        x, y = x + (extra & home), y + (extra & ~home)
        won = home.sum(0)
        W[h] += won
        W[a] += k - won
        sx, sy = x.sum(0), y.sum(0)
        RS[h] += sx
        RA[h] += sy
        RS[a] += sy
        RA[a] += sx
        if h == US:
            H2H[a] += won
        elif a == US:
            H2H[h] += k - won
    return W, RS, RA, H2H


def standings(W, rng):
    """지구 순위와 리그 시드(1~3 지구 우승, 4~6 와일드카드, 7 이상 탈락). 동률은 무작위."""
    w = W + rng.random(W.shape) * .5
    place, seed = np.zeros(W.shape, np.int8), np.zeros(W.shape, np.int8)
    for g in GROUPS.unique():
        i = np.flatnonzero(GROUPS == g)
        place[i] = (-w[i]).argsort(0).argsort(0) + 1
    for lg in ("AL", "NL"):
        i = np.flatnonzero(TEAMS.league == lg)
        seed[i] = (-(w[i] + 1000 * (place[i] == 1))).argsort(0).argsort(0) + 1
    return place, seed


def _series(a, b, off, dfn, pf, best, rng):
    """a가 상위 시드. 홈 경기 수는 3판 3:0, 5판 3:2, 7판 4:3. 이긴 팀 번호를 돌려준다."""
    c = np.arange(len(a))
    need, homes = best // 2 + 1, {3: "HHH", 5: "HHAAH", 7: "HHAAAHH"}[best]
    wa, wb = np.zeros((2, len(a)), int)
    for v in homes:
        h, r = (a, b) if v == "H" else (b, a)
        mh = (1 + off[h, c]) * (1 + dfn[r, c]) * (1 + HOME_EDGE)
        mr = (1 + off[r, c]) * (1 + dfn[h, c]) * (1 - HOME_EDGE)
        p = mh ** 1.83 / (mh ** 1.83 + mr ** 1.83)
        first = (rng.random(len(a)) < p) == (v == "H")
        live = (wa < need) & (wb < need)
        wa += live & first
        wb += live & ~first
    return np.where(wa == need, a, b)


def postseason(seed, W, off, dfn, pf, rng):
    """12개 팀 대진. 라운드마다 살아남은 팀을 돌려준다."""
    out, champs = {k: np.zeros(seed.shape, bool) for k in ("ds", "cs", "ws", "champion")}, []
    c = np.arange(seed.shape[1])
    for lg in ("AL", "NL"):
        i = np.flatnonzero(TEAMS.league == lg)
        s = {k: i[(seed[i] == k).argmax(0)] for k in range(1, 7)}
        w45 = _series(s[4], s[5], off, dfn, pf, 3, rng)
        w36 = _series(s[3], s[6], off, dfn, pf, 3, rng)
        for t in (s[1], s[2], w45, w36):
            out["ds"][t, c] = True
        x, y = _series(s[1], w45, off, dfn, pf, 5, rng), _series(s[2], w36, off, dfn, pf, 5, rng)
        for t in (x, y):
            out["cs"][t, c] = True
        better = seed[x, c] < seed[y, c]
        z = _series(np.where(better, x, y), np.where(better, y, x), off, dfn, pf, 7, rng)
        out["ws"][z, c] = True
        champs.append(z)
    a, b = champs
    first = W[a, c] >= W[b, c]
    z = _series(np.where(first, a, b), np.where(first, b, a), off, dfn, pf, 7, rng)
    out["champion"][z, c] = True
    return out
