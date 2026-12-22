"""컵스의 2027시즌: 이름이 있는 선수 전원의 실력과 출전량을 시즌마다 새로 뽑아 30개 팀 리그에 넣는다."""
import numpy as np
import pandas as pd
from .league import IDS, SEASONS, US, park_factors, postseason, simulate, standings
from .overseas import newcomers
from .projections import DATA, history, per_pa_runs, project
from .teams import DEF_SLOPE, OFF_SLOPE, ROSTERS, SEASON_RUNS, STARTER_SHARE, TEAM_PA, ratings, strength

YEAR, GAMES = 2027, 162
PEN_IP = GAMES * 9 * (1 - STARTER_SHARE)
SD_OFF, SD_DEF = 0.080, 0.084            # 다른 팀 전력의 불확실성(점검에서 80% 범위가 맞는 값)
SD_US_OFF, SD_US_DEF = 0.071, 0.063      # 컵스에서 선수별로 뽑고도 남는 팀 단위의 흔들림(합치면 다른 팀과 같은 폭)
SD_TALENT = {"bat": 12, "sp": 11, "rp": 12}   # 그해의 실력. 근거가 적으면 아래 thin만큼 넓힌다
SD_THIN = {"bat": 8, "sp": 7, "rp": 7}
SD_NEW = {"bat": 17, "sp": 20}           # 일본에서 온 선수(과거 사례의 흩어짐)
SD_GLOVE = 6                             # 팀 수비 득점의 흔들림을 만드는 선수별 표준편차(600타석당)
INJURY, MAX_STARTS, HEALTHY = 0.42, 33, 1.15


def load(side):
    d = pd.read_csv(DATA / ("cubs_hitters.csv" if side == "bat" else "cubs_pitchers.csv"))
    h = history(side).drop_duplicates("id", keep="last").set_index("id")
    r = ROSTERS[ROSTERS.season == YEAR].set_index("id")
    d["name"] = [r.name.get(i) or h.name.get(i) for i in d.id]
    d["born"] = [h.born.get(i, r.born.get(i)) for i in d.id]
    d["proj"], d["n"] = project(side, d.id, d.born, YEAR)
    new = newcomers()
    d["new"] = d.id.isin(new.index)
    d.loc[d.new, "proj"] = [new.proj[i] for i in d.id[d.new]]
    kind = "bat" if side == "bat" else "sp"
    d["sd"] = np.where(d.new, SD_NEW[kind], SD_TALENT[kind] + SD_THIN[kind] * np.exp(-d.n / (300 if side == "bat" else 60)))
    if side == "bat":
        d["fld"], d["bsr"] = per_pa_runs(d.id, YEAR, "fld"), per_pa_runs(d.id, YEAR, "bsr")
    return d.set_index("name_ko")


HITTERS, PITCHERS = load("bat"), load("pit")
LEAGUE_MEAN = strength(YEAR).mean()      # 30개 팀 예상치의 평균(점수로 바꿀 때 기준)


def availability(rng, n):
    """주전 타자와 주축 구원의 출전 비율. 550타석 이상이던 타자의 이듬해 분포에 맞춘 모양이고 평균은 1이다."""
    return np.minimum(rng.beta(2.6, .65, n) / .8, 1.25)


def starts(plan, rng, n):
    lost = np.where(rng.random(n) < INJURY, rng.uniform(.2, 1, n), 0)
    return np.minimum(plan * (1 - lost) * HEALTHY, MAX_STARTS)


def allot(main, weight, draw, total, rng, n):
    """주전 몫을 뽑고 남는 몫은 예비 선수들이 이름별 비중대로 나눈다. 넘치면 같은 비율로 줄인다."""
    t = {k: draw(float(v), rng, n) for k, v in main.items()}
    used = sum(t.values())
    t = {k: v * np.minimum(total / used, 1) for k, v in t.items()}
    g = {k: rng.gamma(float(w), 1, n) for k, w in weight.items()}
    whole, rest = sum(g.values()), np.clip(total - used, 0, None)
    for k, v in g.items():
        t[k] = t.get(k, 0) + v / whole * rest
    return t


def playing_time(rng, n, out=(), back=()):
    """out: 시즌 내내 빠지는 선수, back: 떠났지만 남았다고 가정하는 선수."""
    def pick(d, col, w):
        d = d[~d.index.isin(out) & ((d.role != "gone") | d.index.isin(back))]
        return d[col][d[col] > 0], d[w][d[w] > 0]
    part = lambda v, r, m: v * availability(r, m)
    return (allot(*pick(HITTERS, "pa", "weight"), part, TEAM_PA, rng, n),
            allot(*pick(PITCHERS, "starts", "start_weight"), starts, GAMES, rng, n),
            allot(*pick(PITCHERS, "ip", "ip_weight"), part, PEN_IP, rng, n))


def talent(rng, n, force=None):
    """그해의 진짜 실력. force: {선수: 값}이면 그 값으로 고정한다."""
    out = {}
    for d in (HITTERS, PITCHERS):
        for k, p in d.iterrows():
            v = (force or {}).get(k)
            out[k] = np.full(n, float(v)) if v is not None else np.clip(p.proj + p.sd * rng.normal(size=n), 20, 260)
    return out


def run(n=40000, seed=7, force=None, out=(), back=(), auto_us=False, no_glove=False):
    rng = np.random.default_rng(seed)
    o, d = ratings(strength(YEAR))
    pf = park_factors(YEAR - 1)
    off = o[:, None] + rng.normal(0, SD_OFF, (30, n))
    dfn = d[:, None] + rng.normal(0, SD_DEF, (30, n))
    res, pitching = {}, None
    if not auto_us:
        pa, gs, ip = playing_time(rng, n, out, back)
        t = talent(rng, n, force)
        bat = sum(t[k] * v for k, v in pa.items()) / TEAM_PA
        bsr = sum(HITTERS.bsr[k] * v for k, v in pa.items()) / 600
        fld = sum((HITTERS.fld[k] + SD_GLOVE * rng.normal(size=n)) * v for k, v in pa.items()) / 600
        if no_glove:
            fld = np.full(n, LEAGUE_MEAN.fld)
        off[US] = OFF_SLOPE * (bat - LEAGUE_MEAN.bat) + (bsr - LEAGUE_MEAN.bsr) / SEASON_RUNS + rng.normal(0, SD_US_OFF, n)
        pen = sum(t[k] * v for k, v in ip.items()) / PEN_IP
        names = list(gs)
        q = np.array([t[k] for k in names])
        cum = np.cumsum([gs[k] for k in names], 0) / GAMES
        base = 1 - (fld - LEAGUE_MEAN.fld) / SEASON_RUNS + rng.normal(0, SD_US_DEF, n)
        col = np.arange(n)

        def level(sp):      # 선발의 예상치를 그 경기 실점 배수로
            return base + DEF_SLOPE * (STARTER_SHARE * (sp - LEAGUE_MEAN.sp) + (1 - STARTER_SHARE) * (pen - LEAGUE_MEAN.rp))
        dfn[US] = level(sum(t[k] * gs[k] for k in names) / GAMES) - 1

        def pitching(k):    # 경기마다 선발을 등판 비율대로 뽑는다
            i = (rng.random((k, 1, n)) > cum[None]).sum(1).clip(0, len(names) - 1)
            return np.clip(level(q[i, col]), .4, 2.2)
        res = dict(t) | {k + "_pa": v for k, v in pa.items()} | {k + "_gs": v for k, v in gs.items()} | {k + "_ip": v for k, v in ip.items()}
        res |= dict(team_bat=bat, team_fld=fld, team_bsr=bsr, team_sp=sum(t[k] * gs[k] for k in names) / GAMES, team_rp=pen)
    W, RS, RA, H2H = simulate(off, dfn, pf, n, rng, pitching)
    place, seed_ = standings(W, rng)
    post = postseason(seed_, W, off, dfn, pf, rng)
    res |= dict(W=W[US], RS=RS[US], RA=RA[US], place=place[US], seed=seed_[US], **{k: v[US] for k, v in post.items()})
    return dict(W=W, place=place, seed=seed_, post=post, H2H=H2H), res


def summary(o):
    w = o["W"]
    p = lambda m: round(float(np.mean(m) * 100), 1)
    return dict(wins=round(float(w.mean()), 1), median=int(np.median(w)), p10=int(np.quantile(w, .1)), p90=int(np.quantile(w, .9)),
                playoffs=p(o["seed"] <= 6), division=p(o["place"] == 1), pennant=p(o["ws"]), title=p(o["champion"]),
                runs_scored=round(float(o["RS"].mean())), runs_allowed=round(float(o["RA"].mean())))
