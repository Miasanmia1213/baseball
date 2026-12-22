"""선수별 2027시즌: 타자는 타석 단위, 투수는 시즌 자책점 단위로 성적을 만든다."""
import numpy as np
from .season import (BENCH, FIFTH, HITTERS, LEAGUE, RELIEVERS, REST, SD_HITTER, SD_PITCHER, STARTERS,
                     playing_time, starts)

EVENTS = ["BB", "HBP", "1B", "2B", "3B", "HR"]
PRIOR_PA = 300          # 타석 결과 비율을 리그 평균 쪽으로 당기는 무게
NEW_PARK_SHARE = 0.45   # 새 구장에서 치는 홈런의 비율
AVG_PARK_MULT = 1.27    # 방향별 배수의 평균(선수별 배수를 이 값으로 나눠 쓴다)
ER_DISPERSION = {"SP": 1.4474, "RP": 1.6742}   # 2026년 등판별 자책점의 분산/평균


def quant(x, digits):
    return [round(float(v), digits) for v in np.quantile(x, [.1, .25, .5, .75, .9])]


def pct(mask):
    return round(float(mask.mean() * 100))


def hitters(n, rng):
    w8 = np.array([LEAGUE["weights"][e] for e in EVENTS])
    lg = np.array([LEAGUE["event_rates"][e] for e in EVENTS])
    park = rng.triangular(1.0, 1.3, 1.9, n)
    rows, wrc, pas, hrs = {}, {}, {}, {}
    for h in HITTERS[HITTERS.name != BENCH].to_dict("records"):
        seen = np.array([h[f"{e}_2026"] for e in EVENTS])
        rate = (seen + lg * PRIOR_PA) / (h["pa_2026"] + PRIOR_PA)
        rate[5] = h["hr"] / h["pa"]
        pa = np.round(playing_time(h["pa"], rng, n)).astype(int)
        talent = rng.normal(h["wrc_plus"], SD_HITTER, n)
        woba = LEAGUE["woba"] + (talent / 100 - 1) * LEAGUE["runs_per_pa"] * LEAGUE["woba_scale"]
        # 볼넷·사구는 두고, 안타와 홈런 비율을 같은 배수로 늘리거나 줄여 그해의 실력에 맞춘다
        scale = np.clip((woba - (rate[:2] * w8[:2]).sum()) / (rate[2:] * w8[2:]).sum(), .2, 2)
        left, q, num = pa.copy(), np.ones(n), np.zeros(n)
        for i in range(6):
            p = np.full(n, rate[i]) if i < 2 else rate[i] * scale
            x = rng.binomial(left, np.clip(p / q, 0, 1))
            left, q, num = left - x, q - p, num + x * w8[i]
        y = 100 * ((num / np.maximum(pa, 1) - LEAGUE["woba"]) / LEAGUE["woba_scale"]
                   + LEAGUE["runs_per_pa"]) / LEAGUE["runs_per_pa"]
        hr = x + rng.poisson(x * NEW_PARK_SHARE * (park - 1) * (h["park_hr_mult"] - 1) / (AVG_PARK_MULT - 1))
        name, last = h["name"], h["wrc_plus_2026"]
        wrc[name], pas[name], hrs[name] = y, pa, hr
        rows[name] = dict(wrc=quant(y, 0), over100=pct(y >= 100), over120=pct(y >= 120), under80=pct(y < 80),
                          better=None if last != last else pct(y > last),
                          hr=[int(v) for v in np.quantile(hr, [.1, .5, .9])], hr20=pct(hr >= 20))
    names = list(wrc)
    A, P, B = (np.array([d[k] for k in names]) for d in (wrc, pas, hrs))
    regular = P >= 350
    best, top_hr = np.where(regular, A, -99).argmax(0), B.argmax(0)
    y = wrc["양의지"]
    team = dict(any_120=pct(((A >= 120) & regular).any(0)), mean_120=round(float(((A >= 120) & regular).sum(0).mean()), 1),
                any_20hr=pct((B >= 20).any(0)),
                best={k: pct(best == i) for i, k in enumerate(names)},
                hr_leader={k: pct(top_hr == i) for i, k in enumerate(names)},
                both_repeat=pct((wrc["박준순"] > 122) & (wrc["김민석"] > 116)),
                three_rise=pct((wrc["안재석"] > 99) & (y > 109) & (wrc["박동원"] > 93)),
                yang=[pct(y >= 124.5), pct((y >= 104.5) & (y < 124.5)), pct(y < 104.5)])
    return rows, team


def pitchers(n, rng):
    def season(era, ip, kind):
        """감마-포아송으로 시즌 자책점을 뽑아 평균자책점으로 바꾼다."""
        v = ER_DISPERSION[kind] - 1
        return rng.poisson(rng.gamma(era * ip / 9 / v, v)) * 9 / ip

    rows, E, IP = {}, {}, {}
    for p in STARTERS.itertuples():
        talent = np.clip(rng.normal(p.era, SD_PITCHER, n), 1.5, 8)
        ip = np.round(starts(p.name, p.starts, rng, n)) * p.ip_per_start * rng.normal(1, .05, n)
        E[p.name], IP[p.name] = season(talent, ip, "SP"), ip
    for p in RELIEVERS[RELIEVERS.name != REST].itertuples():
        talent = np.clip(rng.normal(p.era, .85, n), 1, 9)
        ip = np.maximum(playing_time(p.ip, rng, n), 8)
        E[p.name], IP[p.name] = season(talent, ip, "RP"), ip
    last = {**dict(zip(STARTERS.name, STARTERS.era_2026)), **dict(zip(RELIEVERS.name, RELIEVERS.era_2026))}
    for k, e in E.items():
        rows[k] = dict(era=quant(e, 2), ip=round(float(IP[k].mean())), under3=pct(e < 3), under35=pct(e < 3.5),
                       over5=pct(e >= 5), ip144=pct(IP[k] >= 144),
                       better=None if last[k] != last[k] else pct(e < last[k]))
    trio = np.array([E[k] for k in ("이영하", "김택연", "김정우")])
    team = dict(trio_repeat=round(float(((E["이영하"] < 3.18) & (E["김택연"] < 2.54) & (E["김정우"] < 2.28)).mean() * 100), 1),
                trio_any5=pct((trio >= 5).any(0)),
                imports_any5=pct((E["수아레즈"] >= 5) | (E["비벤스"] >= 5)),
                imports_under4=pct((E["수아레즈"] < 4) & (E["비벤스"] < 4)),
                ace=pct(np.array([(E[k] < 3) & (IP[k] >= 120) for k in STARTERS.name if k != FIFTH]).any(0)))
    return rows, team
