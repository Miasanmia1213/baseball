"""선수별 2027시즌: 팀 시뮬레이션이 뽑은 그해의 실력과 출전량으로 전원의 개인 성적을 만든다."""
import numpy as np
import pandas as pd
from .league import DATA
from .season import HITTERS, LEAGUE, PITCHERS

EVENTS = ["BB", "HBP", "1B", "2B", "3B", "HR"]
PRIOR_PA = 300          # 타석 결과 비율을 리그 평균 쪽으로 당기는 무게
NEW_PARK_SHARE = 0.45   # 새 구장에서 치는 홈런의 비율
AVG_PARK_MULT = 1.27    # 방향별 배수의 평균(선수별 배수를 이 값으로 나눠 쓴다)
ER_DISPERSION = {"SP": 1.4474, "RP": 1.6742}   # 2026년 등판별 자책점의 분산/평균
MIN_PA, MIN_IP = 40, 5  # 평균 출전량이 이보다 적으면 비율 기록의 분포를 내지 않는다
LEAGUE_ERA = 4.68


def quant(x, digits):
    return [round(float(v), digits) for v in np.quantile(x, [.1, .25, .5, .75, .9])]


def pct(mask):
    return round(float(mask.mean() * 100))


def hitters(o, rng):
    n = len(o["W"])
    w8 = np.array([LEAGUE["weights"][e] for e in EVENTS])
    lg = np.array([LEAGUE["event_rates"][e] for e in EVENTS])
    rows, wrc, pas, hrs = {}, {}, {}, {}
    for j, h in enumerate(HITTERS.to_dict("records")):
        seen = np.array([h[f"{e}_2026"] for e in EVENTS])
        rate = (seen + lg * PRIOR_PA) / (h["pa_2026"] + PRIOR_PA)
        rate[5] = max(h["hr"] / h["pa"], .003)
        pa = np.round(o["pa"][j]).astype(int)
        woba = LEAGUE["woba"] + (o["talent"][j] / 100 - 1) * LEAGUE["runs_per_pa"] * LEAGUE["woba_scale"]
        # 볼넷·사구는 두고, 안타와 홈런 비율을 같은 배수로 늘리거나 줄여 그해의 실력에 맞춘다
        scale = np.clip((woba - (rate[:2] * w8[:2]).sum()) / (rate[2:] * w8[2:]).sum(), .2, 2)
        left, q, num = pa.copy(), np.ones(n), np.zeros(n)
        for i in range(6):
            p = np.full(n, rate[i]) if i < 2 else rate[i] * scale
            x = rng.binomial(left, np.clip(p / q, 0, 1))
            left, q, num = left - x, q - p, num + x * w8[i]
        y = 100 * ((num / np.maximum(pa, 1) - LEAGUE["woba"]) / LEAGUE["woba_scale"]
                   + LEAGUE["runs_per_pa"]) / LEAGUE["runs_per_pa"]
        hr = x + rng.poisson(x * NEW_PARK_SHARE * (o["park"] - 1) * (h["park_hr_mult"] - 1) / (AVG_PARK_MULT - 1))
        name, last = h["name"], h["wrc_plus_2026"]
        wrc[name], pas[name], hrs[name] = y, pa, hr
        rows[name] = dict(expected_wrc=h["wrc_plus"], pa=[int(v) for v in np.quantile(pa, [.1, .5, .9])],
                          pa_mean=round(float(pa.mean())),
                          hr=[int(v) for v in np.quantile(hr, [.1, .5, .9])], hr20=pct(hr >= 20))
        if pa.mean() >= MIN_PA:
            rows[name].update(wrc=quant(y, 0), over100=pct(y >= 100), over120=pct(y >= 120), under80=pct(y < 80),
                              better=None if pd.isna(last) else pct(y > last))
    names = list(wrc)
    A, P, B = (np.array([d[k] for k in names]) for d in (wrc, pas, hrs))
    regular = P >= 350
    best, top_hr = np.where(regular, A, -99).argmax(0), B.argmax(0)
    y = wrc["양의지"]
    team = dict(any_120=pct(((A >= 120) & regular).any(0)), mean_120=round(float(((A >= 120) & regular).sum(0).mean()), 1),
                any_20hr=pct((B >= 20).any(0)),
                best={k: pct(best == i) for i, k in enumerate(names) if pct(best == i)},
                hr_leader={k: pct(top_hr == i) for i, k in enumerate(names) if pct(top_hr == i)},
                both_repeat=pct((wrc["박준순"] > 122) & (wrc["김민석"] > 116)),
                three_rise=pct((wrc["안재석"] > 99) & (y > 109) & (wrc["박동원"] > 93)),
                yang=[pct(y >= 124.5), pct((y >= 104.5) & (y < 124.5)), pct(y < 104.5)])
    return rows, team


def pitchers(o, rng):
    n = len(o["W"])

    def earned_runs(era, ip, kind):
        """감마-포아송으로 시즌 자책점을 뽑는다."""
        v = ER_DISPERSION[kind] - 1
        return rng.poisson(rng.gamma(np.maximum(era * ip / 9 / v, 1e-9), v))

    rows, E, IP, GS = {}, {}, {}, {}
    for i, p in enumerate(PITCHERS.itertuples()):
        gs = np.round(o["gs"][i])
        start_ip = gs * np.nan_to_num(p.ip_per_start) * rng.normal(1, .05, n)
        ip = start_ip + o["relief"][i]
        er = earned_runs(o["era_start"][i], start_ip, "SP") + earned_runs(o["era_relief"][i], o["relief"][i], "RP")
        e = er * 9 / np.maximum(ip, 1 / 3)
        E[p.name], IP[p.name], GS[p.name] = e, ip, gs
        rows[p.name] = dict(role=p.role, expected_era=[None if pd.isna(v) else v for v in (p.era_start, p.era_relief)],
                            starts=[int(v) for v in np.quantile(gs, [.1, .5, .9])], starts_mean=round(float(gs.mean()), 1),
                            ip=[round(float(v)) for v in np.quantile(ip, [.1, .5, .9])], ip_mean=round(float(ip.mean()), 1),
                            era_mean=round(float(er.sum() * 9 / ip.sum()), 2))
        if ip.mean() >= MIN_IP:
            rows[p.name].update(era=quant(e, 2), under3=pct(e < 3), under35=pct(e < 3.5), over5=pct(e >= 5),
                                ip144=pct(ip >= 144),
                                better=pct(e < p.era_2026) if p.ip_2026 >= 20 else None)
    trio = np.array([E[k] for k in ("이영하", "김택연", "김정우")])
    fixed = PITCHERS[PITCHERS.role == "rotation"].name
    swing = PITCHERS[PITCHERS.role == "swing"].name
    S = np.array([GS[k] for k in swing])
    team = dict(trio_repeat=round(float(((E["이영하"] < 3.18) & (E["김택연"] < 2.54) & (E["김정우"] < 2.28)).mean() * 100), 1),
                trio_any5=pct((trio >= 5).any(0)),
                imports_any5=pct((E["수아레즈"] >= 5) | (E["비벤스"] >= 5)),
                imports_under4=pct((E["수아레즈"] < 4) & (E["비벤스"] < 4)),
                ace=pct(np.array([(E[k] < 3) & (IP[k] >= 120) for k in fixed]).any(0)),
                open_starts=round(float(S.sum(0).mean()), 1),
                most_open_starts={k: pct(S.argmax(0) == i) for i, k in enumerate(swing)})
    return rows, team


def ledger(rows_h, rows_p):
    """2026년 전원과 2027년 전원의 득점 기여(리그 평균 대비)를 나란히 놓는다."""
    last = pd.read_csv(DATA / "players_2026.csv")
    bat = lambda wrc, pa: (wrc / 100 - 1) * LEAGUE["runs_per_pa"] * pa
    pit = lambda era, ip: (LEAGUE_ERA - era) * ip / 9
    out = {}
    for r in last.itertuples():
        out[(r.name, r.kind)] = [round(bat(r.rate, r.amount) if r.kind == "타자" else pit(r.rate, r.amount), 1), 0.0]
    for k, r in rows_h.items():
        out.setdefault((k, "타자"), [0.0, 0.0])[1] = round(bat(r["expected_wrc"], r["pa_mean"]), 1)
    for k, r in rows_p.items():
        out.setdefault((k, "투수"), [0.0, 0.0])[1] = round(pit(r["era_mean"], r["ip_mean"]), 1)
    return [dict(name=k[0], kind=k[1], runs_2026=a, runs_2027=b, change=round(b - a, 1)) for k, (a, b) in out.items()]
