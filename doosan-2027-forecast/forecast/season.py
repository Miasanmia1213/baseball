"""두산의 2027시즌: 선수별 예상치를 매번 흔들어 리그 시뮬레이션에 넣는다."""
import json
import numpy as np
import pandas as pd
from .league import DATA, GAMES, neutral_ratings, ranks, simulate_league

HITTERS = pd.read_csv(DATA / "hitters.csv")
PITCHERS = pd.read_csv(DATA / "pitchers.csv")
MOVES = pd.read_csv(DATA / "offseason_moves.csv")
LEAGUE = json.loads((DATA / "league_2026.json").read_text())

CARRY_OFF, CARRY_DEF = 0.48, 0.30   # 2026년 전력이 2027년에 남는 비율
SD_OFF, SD_DEF = 0.075, 0.080       # 다른 팀 전력의 불확실성
SD_HITTER, SD_STARTER, SD_RELIEVER = 12, 0.70, 0.85   # 선수의 '진짜 실력' 불확실성(wRC+, 평균자책점)
SD_TEAM_OFF, SD_TEAM_DEF = 0.055, 0.05
TEAM_PA, REGULAR_PA = 5580, 350     # 빈 타석은 예상 350타석 미만인 선수들이 나눠 맡는다
STARTER_IP = 5.2                    # 팀 시뮬레이션에서 선발이 맡는 이닝
INJURY_RATE, MAX_STARTS, HEALTHY = 0.35, 30, 1.10
OPEN_START_SPREAD = 8               # 남는 선발 등판이 후보들에게 나뉘는 폭(작을수록 한 명에게 몰린다)
RELIEF_IP, MAX_RELIEF_IP = GAMES * (9 - STARTER_IP), 85
HR_TO_RUNS = 0.15                   # 홈런 1% 증가 -> 득점 0.15% 증가


def playing_time(pa, rng, n):
    return pa * np.clip(rng.beta(6, 1.5, n) / 0.8, 0, 1.25)


def lineup(rng, n):
    """타자 전원의 타석 수. 합계는 언제나 TEAM_PA이고, 누가 빠지면 백업들이 예상 타석 비율대로 채운다."""
    base = HITTERS.pa.to_numpy(float)
    pa = np.array([playing_time(p, rng, n) for p in base])
    bench = np.where(base < REGULAR_PA, base, 0)[:, None]
    gap = TEAM_PA - pa.sum(0)
    pa += bench / bench.sum() * np.clip(gap, 0, None)
    return pa * TEAM_PA / pa.sum(0)


def rotation(rng, n, out=()):
    """투수 전원의 선발 등판. 고정 선발이 비운 경기는 선발 후보들이 나눠 맡고 합계는 언제나 GAMES다."""
    gs = np.zeros((len(PITCHERS), n))
    for i, p in enumerate(PITCHERS.itertuples()):
        if p.role == "rotation" and p.name not in out:
            lost = np.where(rng.random(n) < INJURY_RATE, rng.uniform(0.2, 0.9, n), 0)
            gs[i] = np.minimum(p.starts * (1 - lost) * HEALTHY, MAX_STARTS)
    share = PITCHERS.open_start_share.fillna(0).to_numpy()
    share = np.where(PITCHERS.name.isin(list(out)), 0, share)
    w = np.array([rng.gamma(OPEN_START_SPREAD * s, 1, n) if s else np.zeros(n) for s in share]) + share[:, None] * 1e-9
    left = GAMES - gs.sum(0)
    for _ in range(len(PITCHERS)):     # 한 명이 30경기를 넘으면 넘친 만큼 다음 후보에게
        room = np.where(share[:, None] > 0, MAX_STARTS - gs, 0)
        use = w * (room > 1e-9)
        if (left < 1e-6).all():
            break
        add = np.minimum(use / np.maximum(use.sum(0), 1e-12) * left, room)
        gs, left = gs + add, left - add.sum(0)
    return gs


def bullpen(rng, n, out=()):
    """투수 전원의 구원 이닝. 합계는 언제나 RELIEF_IP다."""
    base = np.where(PITCHERS.name.isin(list(out)), 0, PITCHERS.relief_ip.fillna(0))
    ip = np.array([playing_time(b, rng, n) for b in base])
    for _ in range(4):
        ip = np.minimum(ip * RELIEF_IP / ip.sum(0), MAX_RELIEF_IP)
    return ip


def run(n=40000, seed=7, park=None, force=None):
    """park: 새 구장 홈런 배수(None이면 1.0~1.9 삼각분포).

    force: {선수: 값}. 타자는 wRC+, 투수는 평균자책점(선발·구원 모두)이고 'out'이면 시즌을 쉰다.
    """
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

    gone = [k for k, v in force.items() if v == "out"]

    # 타선: 타석으로 가중 평균한 팀 wRC+
    pa = lineup(rng, n)
    talent = np.array([np.full(n, float(force[h.name])) if h.name in force else rng.normal(h.wrc_plus, SD_HITTER, n)
                       for h in HITTERS.itertuples()])
    team_wrc = (talent * pa).sum(0) / TEAM_PA
    half = (1 + old_doosan) / 2     # 예상치는 옛 잠실에서 나온 숫자이므로 되돌린다
    off["OB"] = team_wrc / 100 / half - 1 + rng.normal(0, SD_TEAM_OFF, n)

    # 마운드: 투수마다 그해의 실력을 한 번 뽑아 선발과 구원에 같이 쓴다
    gs, relief = rotation(rng, n, gone), bullpen(rng, n, gone)
    era_s, era_r = np.zeros((2, len(PITCHERS), n))
    for i, p in enumerate(PITCHERS.itertuples()):
        z = rng.normal(0, 1, n)
        era_s[i] = np.clip(np.nan_to_num(p.era_start) + z * SD_STARTER, 1.5, 9)
        era_r[i] = np.clip(np.nan_to_num(p.era_relief) + z * SD_RELIEVER, 1, 9.5)
        if p.name in force and p.name not in gone:
            era_s[i] = era_r[i] = float(force[p.name])
    cum = (gs / gs.sum(0)).cumsum(0)
    pen = (era_r * relief).sum(0) / relief.sum(0)
    team_def = rng.normal(0, SD_TEAM_DEF, n)

    # 새 구장: 두산과 LG의 홈에 같이 적용
    hr = rng.triangular(1.0, 1.3, 1.9, n) if park is None else np.full(n, float(park))
    pf["OB"] = old_doosan * (1 + HR_TO_RUNS * (hr - 1))
    pf["LG"] = old_lg * (1 + HR_TO_RUNS * (hr - 1))
    dfn["OB"] = np.zeros(n)

    def doosan_pitching(home, away):
        """이 경기의 선발을 등판 비율대로 뽑아 상대 득점에 곱할 배수를 만든다."""
        i = (rng.random(n)[None] > cum).sum(0).clip(0, len(PITCHERS) - 1)
        ra9 = (era_s[i, np.arange(n)] * STARTER_IP + pen * (9 - STARTER_IP)) / 9 * LEAGUE["unearned_factor"]
        k = ra9 / lg / half * (1 + team_def)
        return (k, 1) if away == "OB" else (1, k)

    W, D, RS, RA = simulate_league(teams, off, dfn, pf, n, rng, lg, doosan_pitching)
    R = ranks(W, D, rng)
    b = teams.index("OB")
    out.update(W=W[b], D=D[b], rank=R[b], RS=RS[b], RA=RA[b], wrc=team_wrc, park=hr,
               pa=pa, talent=talent, gs=gs, relief=relief, era_start=era_s, era_relief=era_r)
    return teams, W, R, out


def summary(o):
    w, r = o["W"], o["rank"]
    return dict(wins=round(float(w.mean()), 1), median=int(np.median(w)),
                p10=int(np.quantile(w, .1)), p90=int(np.quantile(w, .9)),
                top5=round(float((r <= 5).mean() * 100), 1), first=round(float((r == 1).mean() * 100), 1),
                runs_scored=round(float(o["RS"].mean())), runs_allowed=round(float(o["RA"].mean())))
