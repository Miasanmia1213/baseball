"""선수별 2027시즌: 타자는 타석 단위, 투수는 시즌 자책점 단위로 성적을 만든다."""
import numpy as np
from .league import LEAGUE
from .projections import EVENTS, half, to_era
from .season import HITTERS, RELIEVERS, SD_HITTER, STARTERS, hitter_time, pitcher_talent, reliever_time, starter_time

NOW = LEAGUE["years"]["2026"]
DISP = LEAGUE["er_dispersion"]      # 2026년 등판별 자책점의 분산/평균
HOME = half(2026, "f")              # 홈 절반의 구장 효과


def quant(x, digits):
    return [round(float(v), digits) for v in np.quantile(x, [.1, .25, .5, .75, .9])]


def pct(mask):
    return round(float(mask.mean() * 100)) if len(mask) else None


def hitters(n, rng):
    """예비 타자의 성적은 30타석 이상 나온 시즌만 모아 낸다(played는 그런 시즌의 비율)."""
    w8 = np.array([NOW["w_" + e] for e in EVENTS])
    time = hitter_time(rng, n)
    rows, wrc, hrs = {}, {}, {}
    for name, h in HITTERS.iterrows():
        rate = np.array([h["r_" + e] for e in EVENTS], float)
        pa = np.round(time[name]).astype(int)
        time[name] = pa
        talent = rng.normal(h.proj, SD_HITTER, n)
        # 구장 보정 wRC+를 에스콘필드 홈을 넣은 wOBA로 되돌린다
        woba = NOW["woba"] + (talent / 100 + HOME - 2) * NOW["rpa"] * NOW["scale"]
        # 볼넷·사구는 두고 안타와 홈런 비율을 같은 배수로 움직여 그해의 실력에 맞춘다
        scale = np.clip((woba - (rate[:2] * w8[:2]).sum()) / (rate[2:] * w8[2:]).sum(), .2, 2)
        left, q, num = pa.copy(), np.ones(n), np.zeros(n)
        for i in range(6):
            p = np.full(n, rate[i]) if i < 2 else rate[i] * scale
            x = rng.binomial(left, np.clip(p / q, 0, 1))
            left, q, num = left - x, q - p, num + x * w8[i]
        y = 100 * ((num / np.maximum(pa, 1) - NOW["woba"]) / NOW["scale"] + NOW["rpa"] * (2 - HOME)) / NOW["rpa"]
        wrc[name], hrs[name] = y, x
        last, ok = h.wrc_2026, pa >= 30
        y, hr = y[ok], x[ok]
        rows[name] = dict(role=h.role, proj=round(float(h.proj)), pa=round(float(pa.mean())), played=pct(ok), wrc=quant(y, 0),
                          over100=pct(y >= 100), over120=pct(y >= 120), over150=pct(y >= 150),
                          last=None if last != last else round(float(last)),
                          better=None if last != last else pct(y > last),
                          hr=[int(v) for v in np.quantile(hr, [.1, .5, .9])], hr20=pct(hr >= 20), hr30=pct(hr >= 30))
    names = list(wrc)
    A, P, B = (np.array([d[k] for k in names]) for d in (wrc, time, hrs))
    regular = P >= 350
    best = np.where(regular, A, -999).argmax(0)
    team = dict(mean_120=round(float(((A >= 120) & regular).sum(0).mean()), 1),
                three_120=pct(((A >= 120) & regular).sum(0) >= 3),
                hr_mean=round(float(B.sum(0).mean())), hr_177=pct(B.sum(0) >= 177),
                three_20hr=pct((B >= 20).sum(0) >= 3),
                best={k: pct(best == i) for i, k in enumerate(names) if pct(best == i) > 0})
    return rows, team


def pitchers(n, rng):
    """선발과 구원을 겸하는 투수는 두 역할을 합친 성적으로 낸다. 예비 투수는 10이닝 이상 던진 시즌만 모은다."""
    gs, ip = starter_time(rng, n), reliever_time(rng, n)
    sp, rp = pitcher_talent(rng, n)

    def runs(minus, innings, kind):
        """감마-포아송으로 시즌 자책점을 뽑는다."""
        v = DISP[kind] - 1
        return rng.poisson(rng.gamma(np.maximum(to_era(minus) * innings / 9 / v, 1e-9), v))

    rows, E, IP = {}, {}, {}
    for name in dict.fromkeys([*STARTERS.index, *RELIEVERS.index]):
        er, inn, start, weight = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        if name in gs:
            start = np.round(gs[name])
            a = start * STARTERS.ip_per_start[name] * rng.normal(1, .05, n)
            er, inn, weight = er + runs(sp[name], a, "SP"), inn + a, weight + a * sp[name]
        if name in ip:
            er, inn, weight = er + runs(rp[name], ip[name], "RP"), inn + ip[name], weight + ip[name] * rp[name]
        ok = inn >= 10
        e = 9 * er / np.maximum(inn, 1e-9)
        E[name], IP[name] = e, inn
        frames = [f for f in (STARTERS, RELIEVERS) if name in f.index]
        last, e = frames[0].era_2026[name], e[ok]
        minus = float(weight.sum() / inn.sum())
        rows[name] = dict(role="main" if any(f.role[name] == "main" for f in frames) else "depth", minus=round(minus),
                          proj_era=round(float(to_era(minus)), 2), starts=round(float(start.mean()), 1), ip=round(float(inn.mean())),
                          played=pct(ok), era=quant(e, 2), under25=pct(e < 2.5), under3=pct(e < 3), over4=pct(e >= 4),
                          over5=pct(e >= 5), ip143=pct(inn >= 143),
                          last=None if not np.isfinite(last) else round(float(last), 2),
                          better=None if not np.isfinite(last) else pct(e < last))
    s = list(STARTERS.index[STARTERS.role == "main"])
    team = dict(ace=pct(np.array([(E[k] < 2.5) & (IP[k] >= 120) for k in s]).any(0)),
                two_143=pct(sum(IP[k] >= 143 for k in s) >= 2), none_143=pct(sum(IP[k] >= 143 for k in s) == 0))
    return rows, team
