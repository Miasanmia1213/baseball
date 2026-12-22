"""선수별 2027년 예상치: 최근 3년 가중 평균 + 평균 회귀 + 나이. 100이 리그 평균, 구장 보정."""
import numpy as np
import pandas as pd
from .league import DATA, LEAGUE, park_factors

EVENTS = ["bb", "hbp", "s1", "d2", "d3", "hr"]
WEIGHT = {2026: 1.0, 2025: 0.8, 2024: 0.6}     # 5:4:3
PRIOR_PA, PRIOR_IP = 254, 100                  # 섞어 넣는 평균 성적의 양
FIP_SHARE = 0.5                                # 투수는 평균자책점과 FIP를 반씩 본다
PF = {y: park_factors(y) for y in WEIGHT}


def half(season, team):
    """시즌의 절반을 홈에서 뛴 선수에게 구장이 준 배수."""
    return (1 + PF[season][team]) / 2


def hitter_target(n):
    """섞어 넣을 평균 wRC+. 1군 타석이 적은 선수일수록 낮다(2019~2026년 NPB 타자로 맞춘 식)."""
    return 81.9 + 28.7 * (1 - np.exp(-n / 571))


def pitcher_target(n):
    """섞어 넣을 투수 평균(100이 리그 평균, 높을수록 나쁘다). 1군 이닝이 적으면 100보다 나쁘다."""
    return 100 + 8 * np.exp(-n / 60)


def hitter_age(age):
    """나이대별 평균 오차(2022~2026년)를 어림한 값(wRC+)."""
    return 4 if age < 28 else -1 if age < 32 else -5


def pitcher_age(age):
    return 0 if age < 24 else -4 if age < 28 else -1 if age < 32 else 2 if age < 34 else 8


def wrc_plus(woba, year, park_half=1.0):
    c = LEAGUE["years"][str(year)]
    return 100 * ((woba - c["woba"]) / c["scale"] + c["rpa"] * (2 - park_half)) / c["rpa"]


def hitter_seasons():
    h = pd.read_csv(DATA / "hitters_history.csv")
    c = pd.DataFrame([LEAGUE["years"][str(y)] for y in h.season])
    num = sum(c[f"w_{e}"] * h[e] for e in EVENTS)
    h["woba"] = num / h.den
    h["wrc"] = [wrc_plus(w, y, half(y, t)) for w, y, t in zip(h.woba, h.season, h.team)]
    return h


def hitter_projection():
    """name 색인. proj는 예상 wRC+, r_*은 타석당 결과 비율(홈런은 에스콘필드에서 친 몫이 들어 있다)."""
    h, plan = hitter_seasons(), pd.read_csv(DATA / "hitters.csv").set_index("name")
    rows = {}
    for name, p in plan.iterrows():
        g = h[h.name == name]
        k = g.season.map(WEIGHT) * g.pa
        n = k.sum()
        base = ((g.wrc * k).sum() + hitter_target(n) * PRIOR_PA) / (n + PRIOR_PA)
        r = dict(base=base, age=2027.25 - p.born, role=p.role, pa=p.pa, weight=p.weight, n=n)
        r["proj"] = base + hitter_age(r["age"]) + p.adjust
        for e in EVENTS:
            r["r_" + e] = ((g[e] * g.season.map(WEIGHT)).sum() + LEAGUE["rates"][e] * PRIOR_PA) / (n + PRIOR_PA)
        now = g[g.season == 2026]
        r["wrc_2026"] = (now.wrc * now.pa).sum() / now.pa.sum() if len(now) else np.nan
        r["hr_2026"], r["pa_2026"] = now.hr.sum(), now.pa.sum()
        rows[name] = r
    return pd.DataFrame(rows).T


def pitcher_seasons():
    p = pd.read_csv(DATA / "pitchers_history.csv")
    c = pd.DataFrame([LEAGUE["years"][str(y)] for y in p.season])
    p["ip"] = p.outs / 3
    p["era"] = 9 * p.er / p.ip
    p["fip"] = (13 * p.hr + 3 * (p.bb + p.hbp) - 2 * p.so) / p.ip + c.c_fip
    pk = np.array([half(y, t) for y, t in zip(p.season, p.team)])
    p["era_minus"], p["fip_minus"] = 100 * p.era / pk / c.era, 100 * p.fip / pk / c.era
    return p


def pitcher_projection(plan_file):
    """name 색인. minus는 리그 평균 100(낮을수록 좋다), era는 에스콘필드 홈을 넣은 2027년 예상 평균자책점."""
    p, plan = pitcher_seasons(), pd.read_csv(DATA / plan_file).set_index("name")
    rows = {}
    for name, q in plan.iterrows():
        g = p[p.name == name]
        k = g.season.map(WEIGHT) * g.ip
        v = (1 - FIP_SHARE) * g.era_minus + FIP_SHARE * g.fip_minus
        n = k.sum()
        base = ((v * k).sum() + pitcher_target(n) * PRIOR_IP) / (n + PRIOR_IP)
        minus = base + pitcher_age(2027.25 - q.born) + q.adjust
        now = g[g.season == 2026]
        rows[name] = dict(q, base=base, minus=minus, era=to_era(minus), n=n,
                          era_2026=9 * now.er.sum() / now.ip.sum() if len(now) else np.nan)
    return pd.DataFrame(rows).T


def to_era(minus):
    return minus / 100 * LEAGUE["era"] * half(2026, "f")
