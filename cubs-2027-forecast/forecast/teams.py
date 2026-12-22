"""명단만으로 계산한 팀 전력. 다른 29개 팀과 과거 점검에 같은 식을 쓴다."""
import numpy as np
import pandas as pd
from .league import IDS
from .overseas import newcomers
from .projections import DATA, opportunity, per_pa_runs, project

ROSTERS = pd.read_csv(DATA / "rosters.csv")
TEAM_PA, STARTER_SHARE = 6080, .585
COLS = ["bat", "bsr", "fld", "sp", "rp"]
OFF_SLOPE, DEF_SLOPE = 0.0090, 0.0144    # wRC+와 투수 예상치 1이 득점·실점에 주는 비율(2017~2026년 270개 팀 시즌)
SEASON_RUNS = 726                        # 수비·주루 득점을 비율로 바꿀 때 쓰는 팀 평균 득점


def strength(season):
    """팀별 예상 타선(wRC+), 주루, 수비(600타석당 득점의 합), 선발, 구원(100 기준)."""
    r = ROSTERS[ROSTERS.season == season]
    h, p = r[r.pos != "P"].copy(), r[r.pos == "P"].copy()
    h["v"], p["v"] = project("bat", h.id, h.born, season)[0], project("pit", p.id, p.born, season)[0]
    h["pa"] = opportunity("bat", h.id, h.born, season)
    h["fld"], h["bsr"] = per_pa_runs(h.id, season, "fld"), per_pa_runs(h.id, season, "bsr")
    p["gs"], p["ip"] = (opportunity("pit", p.id, p.born, season, k) for k in ("sp", "rp"))
    if season == 2027:
        for i, o in newcomers().iterrows():     # 메이저 기록이 없는 일본 출신 선수
            f = h if o.side == "bat" else p
            f.loc[f.id == i, "v"] = o.proj
            f.loc[f.id == i, "pa" if o.side == "bat" else "gs"] = float(o.chance_2027)
    rows = {}
    for t in IDS:
        a, b = h[h.team == t], p[p.team == t]
        # 출전량이 많은 선수에게 몰아준다: 팀 타석, 등판, 이닝을 채울 때까지 위에서부터
        w = fill(a.pa, TEAM_PA)
        s, q = fill(b.gs, 162), fill(b.ip, 162 * 9 * (1 - STARTER_SHARE))
        rows[t] = [(a.v * w).sum() / w.sum(), (a.bsr * w).sum() / 600, (a.fld * w).sum() / 600,
                   (b.v * s).sum() / s.sum(), (b.v * q).sum() / q.sum()]
    return pd.DataFrame(rows, index=COLS).T.loc[IDS]


def ratings(s):
    """팀 전력을 리그 평균 대비 공격(off)과 실점(dfn) 비율로 바꾼다."""
    s = s - s.mean()
    pitching = STARTER_SHARE * s.sp + (1 - STARTER_SHARE) * s.rp
    return (OFF_SLOPE * s.bat + s.bsr / SEASON_RUNS).to_numpy(), (DEF_SLOPE * pitching - s.fld / SEASON_RUNS).to_numpy()


def fill(x, total):
    """합이 total이 되도록 맞춘다. 모자라면 비례해서 늘리고, 넘치면 적게 나올 선수부터 줄인다."""
    x = x.astype(float)
    if x.sum() <= total:
        return x * total / x.sum()
    order = x.sort_values(ascending=False)
    return (order.cumsum().clip(upper=total) - (order.cumsum() - order).clip(upper=total)).reindex(x.index)
