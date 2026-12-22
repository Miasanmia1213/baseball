"""두산의 2027시즌: 선수별 예상치를 매번 흔들어 리그 시뮬레이션에 넣는다."""
import json
import numpy as np
import pandas as pd
from .league import DATA, GAMES, neutral_ratings, ranks, simulate_league

HITTERS = pd.read_csv(DATA / "hitters.csv")
STARTERS = pd.read_csv(DATA / "starters.csv")
RELIEVERS = pd.read_csv(DATA / "relievers.csv")
MOVES = pd.read_csv(DATA / "offseason_moves.csv")
LEAGUE = json.loads((DATA / "league_2026.json").read_text())

CARRY_OFF, CARRY_DEF = 0.48, 0.30   # 2026년 전력이 2027년에 남는 비율
SD_OFF, SD_DEF = 0.075, 0.080       # 다른 팀 전력의 불확실성
SD_HITTER, SD_PITCHER = 12, 0.70    # 선수의 '진짜 실력' 불확실성(wRC+, 평균자책점)
SD_TEAM_OFF, SD_TEAM_DEF = 0.055, 0.05
TEAM_PA, BENCH_WRC = 5580, 75
STARTER_IP = 5.2                    # 팀 시뮬레이션에서 선발이 맡는 이닝
INJURY_RATE, MAX_STARTS, HEALTHY = 0.35, 30, 1.10
SPARE_ERA, SPARE_SD = 5.6, 0.5      # 임시 선발
HR_TO_RUNS = 0.15                   # 홈런 1% 증가 -> 득점 0.15% 증가
BENCH, FIFTH, REST = "그 외 백업", "5선발", "나머지 불펜"


def playing_time(pa, rng, n):
    return pa * np.clip(rng.beta(6, 1.5, n) / 0.8, 0, 1.25)


def starts(name, base, rng, n):
    if name == FIFTH:
        return np.full(n, float(base))
    lost = np.where(rng.random(n) < INJURY_RATE, rng.uniform(0.2, 0.9, n), 0)
    return np.minimum(base * (1 - lost) * HEALTHY, MAX_STARTS)


def run(n=40000, seed=7, park=None, force=None):
    """park: 새 구장 홈런 배수(None이면 1.0~1.9 삼각분포). force: {선수: 값 또는 'out'}."""
    force = force or {}
    rng = np.random.default_rng(seed)
    lg = LEAGUE["runs_per_game"]
    o26, d26, pf = neutral_ratings(2026)
    teams = list(o26)
    old_doosan, old_lg = pf["OB"], pf["LG"]
    off = {k: o26[k] * CARRY_OFF + rng.normal(0, SD_OFF, n) for k in teams}
    dfn = {k: d26[k] * CARRY_DEF + rng.normal(0, SD_DEF, n) for k in teams}
    for m in MOVES.itertuples():
        off[m.team] = off[m.team] + m.runs_scored / (lg * GAMES)
        dfn[m.team] = dfn[m.team] + m.runs_allowed / (lg * GAMES)
    out = {}

    # 타선: 타석으로 가중 평균한 팀 wRC+
    total, used = np.zeros(n), 0
    for h in HITTERS.itertuples():
        w = rng.normal(h.wrc_plus, SD_HITTER, n)
        if h.name in force:
            w = np.full(n, float(force[h.name]))
        pa = np.full(n, float(h.pa)) if h.name == BENCH else playing_time(h.pa, rng, n)
        out[h.name] = w
        total, used = total + w * pa, used + pa
    spare = np.clip(TEAM_PA - used, 0, None)
    team_wrc = (total + spare * BENCH_WRC) / (used + spare)
    half = (1 + old_doosan) / 2     # 예상치는 옛 잠실에서 나온 숫자이므로 되돌린다
    off["OB"] = team_wrc / 100 / half - 1 + rng.normal(0, SD_TEAM_OFF, n)

    # 선발: 등판 수와 평균자책점
    gs, era = np.zeros((6, n)), np.zeros((6, n))
    for i, p in enumerate(STARTERS.itertuples()):
        e = np.clip(rng.normal(p.era, SD_PITCHER, n), 1.5, 8)
        if p.name in force and force[p.name] != "out":
            e = np.full(n, float(force[p.name]))
        g = starts(p.name, p.starts, rng, n)
        if force.get(p.name) == "out":
            g = np.zeros(n)
        out[p.name], out[p.name + "_gs"] = e, g
        gs[i], era[i] = g, e
    gs[5] = np.clip(GAMES - gs.sum(0), 0, None)
    era[5] = np.clip(rng.normal(SPARE_ERA, SPARE_SD, n), 3.5, 8)
    cum = (gs / gs.sum(0)).cumsum(0)

    # 불펜: 이닝 가중 평균
    pen = np.zeros(n)
    for p in RELIEVERS.itertuples():
        e = rng.normal(p.era, 0.35 if p.name == REST else 0.85, n)
        out[p.name] = e
        pen += e * p.ip / RELIEVERS.ip.sum()
    team_def = rng.normal(0, SD_TEAM_DEF, n)

    # 새 구장: 두산과 LG의 홈에 같이 적용
    hr = rng.triangular(1.0, 1.3, 1.9, n) if park is None else np.full(n, float(park))
    pf["OB"] = old_doosan * (1 + HR_TO_RUNS * (hr - 1))
    pf["LG"] = old_lg * (1 + HR_TO_RUNS * (hr - 1))
    dfn["OB"] = np.zeros(n)

    def doosan_pitching(home, away):
        """이 경기의 선발을 등판 비율대로 뽑아 상대 득점에 곱할 배수를 만든다."""
        i = (rng.random(n)[None] > cum).sum(0).clip(0, 5)
        ra9 = (era[i, np.arange(n)] * STARTER_IP + pen * (9 - STARTER_IP)) / 9 * LEAGUE["unearned_factor"]
        k = ra9 / lg / half * (1 + team_def)
        return (k, 1) if away == "OB" else (1, k)

    W, D, RS, RA = simulate_league(teams, off, dfn, pf, n, rng, lg, doosan_pitching)
    R = ranks(W, D, rng)
    b = teams.index("OB")
    out.update(W=W[b], D=D[b], rank=R[b], RS=RS[b], RA=RA[b], wrc=team_wrc, park=hr)
    return teams, W, R, out


def summary(o):
    w, r = o["W"], o["rank"]
    return dict(wins=round(float(w.mean()), 1), median=int(np.median(w)),
                p10=int(np.quantile(w, .1)), p90=int(np.quantile(w, .9)),
                top5=round(float((r <= 5).mean() * 100), 1), first=round(float((r == 1).mean() * 100), 1),
                runs_scored=round(float(o["RS"].mean())), runs_allowed=round(float(o["RA"].mean())))
