"""파이터스의 2027시즌: 선수별 예상치를 매번 흔들어 리그 시뮬레이션에 넣는다."""
import numpy as np
import pandas as pd
from .league import DATA, GAMES, LEAGUE, PACIFIC, US, neutral_ratings, ranks, simulate_league
from .projections import PRIOR_IP, PRIOR_PA, hitter_projection, pitcher_projection, to_era

HITTERS = hitter_projection()
_starters = pitcher_projection("starters.csv")
STARTERS = _starters[_starters.role != "gone"].copy()
GONE = _starters[_starters.role == "gone"].assign(role="main")   # 팀을 떠난 투수. "남았다면"을 따질 때만 쓴다
RELIEVERS = pitcher_projection("relievers.csv")
MOVES = pd.read_csv(DATA / "offseason_moves.csv")

CARRY_OFF, CARRY_DEF = 0.54, 0.45     # 한 해의 전력이 이듬해에 남는 비율(2016~2026년 12개 구단)
SD_OFF, SD_DEF = 0.085, 0.075         # 다른 팀 전력의 불확실성(점검에서 80% 범위가 맞도록 넓힌 값)
SD_HITTER = 16                        # 타자의 그해 실력(wRC+)
SD_STARTER, SD_RELIEVER = 14, 15      # 투수의 그해 실력(리그 평균 100 기준)
SD_TEAM_OFF, SD_TEAM_DEF = 0.06, 0.055  # 선수 예상치로 설명되지 않는 팀 단위 흔들림
OFF_BASE, OFF_SLOPE = 0.035, 0.0104   # 팀 wRC+를 득점으로 바꾸는 식(퍼시픽 66개 팀 시즌)
TEAM_PA = 5350
STARTER_IP = LEAGUE["starter_ip"]
PEN_IP = GAMES * (9 - STARTER_IP)
INJURY_RATE, MAX_STARTS, HEALTHY = 0.35, 26, 1.10


def _to_replacement_level(frame, column, level, prior):
    """예비 선수(role=depth)의 예상치를 옮겨, 평균이 NPB 예비 선수의 실제 성적과 같게 한다.

    1군 기록이 적은 선수의 예상치는 평균 쪽으로 끌려가 너무 좋게 나온다. 그래서 1군 기록이 없으면
    전부, 많을수록 덜 옮긴다(prior / (1군 기록 + prior)). 돌려주는 값은 기록이 없는 선수가 옮겨진 폭이다.
    """
    d = frame.role == "depth"
    value, weight, seen = (frame.loc[d, c].astype(float) for c in (column, "weight", "n"))
    part = prior / (seen + prior)
    shift = (level - np.average(value, weights=weight)) / np.average(part, weights=weight)
    frame.loc[d, column] = value + shift * part
    return shift


SHIFT = dict(hitters=_to_replacement_level(HITTERS, "proj", LEAGUE["bench_wrc"], PRIOR_PA),
             starters=_to_replacement_level(STARTERS, "minus", LEAGUE["spare_minus"], PRIOR_IP),
             relievers=_to_replacement_level(RELIEVERS, "minus", LEAGUE["spare_relief"], PRIOR_IP))
for _f in (STARTERS, RELIEVERS):
    _f["era"] = to_era(_f.minus)


def playing_time(base, rng, n):
    return base * np.clip(rng.beta(6, 1.5, n) / 0.8, 0, 1.25)


def starts(base, rng, n):
    lost = np.where(rng.random(n) < INJURY_RATE, rng.uniform(0.2, 0.9, n), 0)
    return np.minimum(base * (1 - lost) * HEALTHY, MAX_STARTS)


def allot(frame, column, draw, total, rng, n, out):
    """주전의 출전량을 뽑고, 모자란 몫은 예비 선수들이 이름별 비중대로 나눠 맡는다. 합이 total을 넘으면 줄인다."""
    main = frame[frame.role == "main"]
    t = {k: np.zeros(n) if k in out else draw(v, rng, n) for k, v in main[column].astype(float).items()}
    used = sum(t.values())
    t = {k: v * np.minimum(total / used, 1) for k, v in t.items()}
    d = frame[(frame.role == "depth") & ~frame.index.isin(out)]
    g = np.array([rng.gamma(w, 1, n) for w in d.weight.astype(float)])
    return t | dict(zip(d.index, g / g.sum(0) * np.clip(total - used, 0, None)))


def hitter_time(rng, n, out=()):
    return allot(HITTERS, "pa", playing_time, TEAM_PA, rng, n, out)


def starter_time(rng, n, out=(), frame=None):
    return allot(STARTERS if frame is None else frame, "starts", starts, GAMES, rng, n, out)


def reliever_time(rng, n, out=()):
    return allot(RELIEVERS, "ip", playing_time, PEN_IP, rng, n, out)


def pitcher_talent(rng, n, force=None, starters=None):
    """그해의 실력. 선발과 구원을 겸하는 투수는 두 역할에서 같은 방향으로 흔들린다."""
    force, starters = force or {}, STARTERS if starters is None else starters
    z = {k: rng.normal(0, 1, n) for k in dict.fromkeys([*starters.index, *RELIEVERS.index])}

    def draw(frame, sd):
        return {k: np.full(n, float(force[k])) if k in force and force[k] != "out"
                else np.clip(p.minus + sd * z[k], 30, 250) for k, p in frame.iterrows()}
    return draw(starters, SD_STARTER), draw(RELIEVERS, SD_RELIEVER)


def run(n=40000, seed=7, force=None, drop_moves=False, keep_gone=False):
    """force: {선수: 값 또는 'out'}. 타자는 wRC+, 투수는 리그 평균 100 기준 값.
    keep_gone: 팀을 떠난 투수가 남았다고 가정한다."""
    starters = pd.concat([GONE, STARTERS]) if keep_gone else STARTERS
    force = force or {}
    rng = np.random.default_rng(seed)
    o26, d26, pf = neutral_ratings(2026)
    off = {k: o26[k] * CARRY_OFF + rng.normal(0, SD_OFF, n) for k in o26}
    dfn = {k: d26[k] * CARRY_DEF + rng.normal(0, SD_DEF, n) for k in o26}
    if not drop_moves:
        for m in MOVES.itertuples():
            (off if m.side == "off" else dfn)[m.team] = (off if m.side == "off" else dfn)[m.team] + m.effect
    out = {}

    missing = [k for k, v in force.items() if v == "out"]
    # 타선: 타석으로 가중 평균한 팀 wRC+
    pa = hitter_time(rng, n, missing)
    wrc = {k: np.full(n, float(force[k])) if k in force and k not in missing
           else rng.normal(h.proj, SD_HITTER, n) for k, h in HITTERS.iterrows()}
    team_wrc = sum(wrc[k] * v for k, v in pa.items()) / sum(pa.values())
    off[US] = OFF_BASE + OFF_SLOPE * (team_wrc - 100) + rng.normal(0, SD_TEAM_OFF, n)

    # 마운드: 선발은 등판 수로, 구원은 이닝으로 가중한다
    gs, ip = starter_time(rng, n, missing, starters), reliever_time(rng, n, missing)
    sp, rp = pitcher_talent(rng, n, force, starters)
    names = list(gs)
    q = np.array([sp[k] for k in names])
    cum = np.array([gs[k] for k in names]).cumsum(0)
    cum = cum / cum[-1]
    pen = sum(rp[k] * v for k, v in ip.items()) / sum(ip.values())
    out |= wrc | {k: rp[k] for k in ip} | {k: sp[k] for k in names}
    out |= {k + "_gs": v for k, v in gs.items()} | {k + "_pa": v for k, v in pa.items()} | {k + "_ip": v for k, v in ip.items()}
    team_def = 1 + rng.normal(0, SD_TEAM_DEF, n)
    dfn[US] = np.zeros(n)
    col = np.arange(n)

    def our_pitching():
        i = (rng.random(n)[None] > cum).sum(0).clip(0, len(names) - 1)
        return (q[i, col] * STARTER_IP + pen * (9 - STARTER_IP)) / 900 * team_def

    W, D, RS, RA = simulate_league(off, dfn, pf, n, rng, override=our_pitching)
    R = ranks(W, D, rng)
    b = PACIFIC.index(US)
    out.update(W=W[b], D=D[b], rank=R[b], RS=RS[b], RA=RA[b], team_wrc=team_wrc,
               depth_gs=sum(gs[k] for k in names if starters.role[k] == "depth"))
    return W, R, out


def summary(o):
    w, r = o["W"], o["rank"]
    return dict(wins=round(float(w.mean()), 1), median=int(np.median(w)),
                p10=int(np.quantile(w, .1)), p90=int(np.quantile(w, .9)),
                top3=round(float((r <= 3).mean() * 100), 1), first=round(float((r == 1).mean() * 100), 1),
                runs_scored=round(float(o["RS"].mean())), runs_allowed=round(float(o["RA"].mean())))
