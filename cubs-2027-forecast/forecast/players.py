"""선수별 2027시즌: 타자는 타석 단위, 투수는 시즌 자책점 단위로 성적을 만든다."""
import numpy as np
from .league import RUNS, US, park_factors
from .projections import history, params
from .season import HITTERS, LEAGUE_MEAN, PITCHERS, SEASON_RUNS, YEAR, playing_time, talent

EVENTS = ["bb", "hbp", "s1", "d2", "d3", "hr"]
WOBA = dict(bb=.70, hbp=.70, s1=.90, d2=1.25, d3=1.60, hr=2.00)     # Statcast woba_value
LG = dict(woba=.3157, scale=1.248, rpa=.1184, era=4.18)              # 2026년 메이저리그
ER_SPREAD = 2.1                                                       # 시즌 자책점의 분산/평균
RUNS_PER_WIN = 9.7
POSITION = dict(C=12.5, SS=7.5, CF=2.5, LF=-7.5, RF=-7.5, DH=-17.5) | {"2B": 2.5, "3B": 2.5, "1B": -12.5}    # 600타석당 포지션 조정 득점
REPLACEMENT = 18.5                                                    # 600타석당 대체 선수보다 나은 몫
REPLACEMENT_SP, REPLACEMENT_RP = 126, 112                             # 대체 수준 투수(100 = 리그 평균)
HALF = (1 + park_factors(YEAR - 1)[US]) / 2                           # 리글리필드에서 절반을 뛰는 효과


def rates(ids):
    """최근 3년의 타석당 결과 비율에 리그 평균을 prior 타석만큼 섞는다."""
    p, h = params()["bat"], history("bat")
    h = h.assign(s1=h.h - h.d2 - h.d3 - h.hr)
    lg = h[h.season >= YEAR - 3]
    base = {e: lg[e].sum() / lg.pa.sum() for e in EVENTS + ["so"]}
    out = {}
    for i in ids:
        a = h[(h.id == i) & h.season.between(YEAR - 3, YEAR - 1)]
        w = a.season.map({YEAR - 1: 1, YEAR - 2: p["y2"], YEAR - 3: p["y3"]})
        n = (w * a.pa).sum()
        out[i] = {e: ((w * a[e]).sum() + p["prior"] * base[e]) / (n + p["prior"]) for e in base}
    return out


def quant(x, digits):
    return [round(float(v), digits) for v in np.quantile(x, [.1, .25, .5, .75, .9])]


def pct(m):
    return round(float(np.mean(m) * 100)) if len(m) else None


def last_season(side):
    h = history(side)
    return h[h.season == YEAR - 1].set_index("id")


def hitters(n, rng):
    """예비 타자의 성적은 50타석 이상 나온 시즌만 모은다(played는 그런 시즌의 비율)."""
    pa, t, r, last = playing_time(rng, n)[0], talent(rng, n), rates(HITTERS.id), last_season("bat")
    rows, W, H, P = {}, {}, {}, {}
    for k, v in pa.items():
        h, m = HITTERS.loc[k], np.round(v).astype(int)
        q = np.array([r[h.id][e] for e in EVENTS])
        w8 = np.array([WOBA[e] for e in EVENTS])
        woba = LG["woba"] + (t[k] / 100 + HALF - 2) * LG["rpa"] * LG["scale"]     # 구장 보정을 되돌린다
        # 볼넷·사구는 두고 안타와 홈런 비율에 같은 배수를 곱해 그해의 실력에 맞춘다
        scale = np.clip((woba - (q[:2] * w8[:2]).sum()) / (q[2:] * w8[2:]).sum(), .3, 1.8)
        left, rest, num, hits, bases = m.copy(), np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n)
        on = np.zeros(n)
        for i, e in enumerate(EVENTS):
            p = np.full(n, q[i]) if i < 2 else q[i] * scale
            x = rng.binomial(left, np.clip(p / rest, 0, 1))
            left, rest, num, on = left - x, rest - p, num + x * w8[i], on + x
            if i >= 2:
                hits, bases = hits + x, bases + (i - 1) * x
        ok = m >= 50
        ab = np.maximum(m - (on - hits), 1)
        y = 100 * ((num / np.maximum(m, 1) - LG["woba"]) / LG["scale"] / LG["rpa"] + 2 - HALF)
        W[k], H[k], P[k] = y, x, m
        war = m * ((y - 100) / 100 * LG["rpa"] + (h.bsr + h.fld + POSITION[h.pos] + REPLACEMENT) / 600) / RUNS_PER_WIN
        a = last.loc[h.id] if h.id in last.index and last.pa[h.id] >= 50 else None
        y, hr = y[ok], x[ok]
        rows[k] = dict(name=h["name"], role=h.role, proj=round(float(h.proj)), pa=round(float(m.mean())), played=pct(ok), wrc=quant(y, 0),
                       avg=round(float((hits[ok] / ab[ok]).mean()), 3), obp=round(float((on[ok] / m[ok]).mean()), 3),
                       slg=round(float((bases[ok] / ab[ok]).mean()), 3), hr=[int(z) for z in np.quantile(hr, [.1, .5, .9])],
                       hr20=pct(hr >= 20), hr30=pct(hr >= 30), hr40=pct(hr >= 40), over100=pct(y >= 100), over120=pct(y >= 120), over140=pct(y >= 140),
                       fld=round(float(h.fld), 1), war=round(float(war.mean()), 1), war_range=[round(float(z), 1) for z in np.quantile(war, [.1, .9])], last=None if a is None else round(float(a.wrc)), better=None if a is None else pct(y > a.wrc))
    names = list(W)
    A, B, C = (np.array([d[k] for k in names]) for d in (W, H, P))
    reg = C >= 400
    best = np.where(reg, A, -999).argmax(0)
    return rows, dict(hr_mean=round(float(B.sum(0).mean())), three_20hr=pct((B >= 20).sum(0) >= 3), mean_120=round(float(((A >= 120) & reg).sum(0).mean()), 1),
                      best={k: pct(best == i) for i, k in enumerate(names) if pct(best == i)})


def to_era(minus, fld=0.0):
    """100 기준 예상치를 리글리필드와 컵스 수비를 넣은 평균자책점으로."""
    return np.asarray(minus) / 100 * LG["era"] * HALF * (1 - (fld - LEAGUE_MEAN.fld) / SEASON_RUNS)


def pitchers(n, rng):
    """선발과 구원을 겸하면 합친 성적으로 낸다. 15이닝 이상 던진 시즌만 모은다."""
    pa, gs, ip = playing_time(rng, n)
    t, last = talent(rng, n), last_season("pit")
    fld = sum(HITTERS.fld[k] * v for k, v in pa.items()) / 600
    rows, E, I = {}, {}, {}
    for k in dict.fromkeys([*gs, *ip]):
        p = PITCHERS.loc[k]
        s = np.round(gs.get(k, np.zeros(n)))
        inn = s * 5.27 * rng.normal(1, .06, n) + ip.get(k, np.zeros(n))
        mean = to_era(t[k], fld) * inn / 9
        er = rng.poisson(rng.gamma(np.maximum(mean / (ER_SPREAD - 1), 1e-9), ER_SPREAD - 1))
        e, ok = 9 * er / np.maximum(inn, 1e-9), inn >= 15
        E[k], I[k] = e, inn
        a = last.loc[p.id] if p.id in last.index and last.ip[p.id] >= 15 else None
        era = None if a is None else 9 * a.er / a.ip
        x = e[ok]
        start = s * 5.27
        relief = ip.get(k, np.zeros(n))
        war = ((REPLACEMENT_SP - t[k]) * start + (REPLACEMENT_RP - t[k]) * relief) / 100 * RUNS / 9 / RUNS_PER_WIN
        rows[k] = dict(name=p["name"], role=p.role, proj=round(float(p.proj)), proj_era=round(float(np.mean(to_era(p.proj, fld))), 2), starts=round(float(s.mean()), 1),
                       ip=round(float(inn.mean())), played=pct(ok), era=quant(x, 2), under3=pct(x < 3), under35=pct(x < 3.5), over5=pct(x >= 5),
                       ip150=pct(inn >= 150), war=round(float(war.mean()), 1), war_range=[round(float(z), 1) for z in np.quantile(war, [.1, .9])], last=None if a is None else round(float(era), 2), better=None if a is None else pct(x < era))
    s = [k for k in gs if PITCHERS.role[k] == "main"]
    return rows, dict(ace=pct(np.array([(E[k] < 3.25) & (I[k] >= 140) for k in s]).any(0)), two_150=pct(sum(I[k] >= 150 for k in s) >= 2),
                      none_150=pct(sum(I[k] >= 150 for k in s) == 0))


