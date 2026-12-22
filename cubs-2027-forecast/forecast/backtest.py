"""점검: 해마다 12월 22일의 40인 명단만 보고 같은 방식으로 이듬해 30개 팀을 예측해 본다."""
import numpy as np
import pandas as pd
from .league import IDS, SEASONS, TEAMS, neutral, park_factors, simulate, standings
from .season import SD_DEF, SD_OFF
from .teams import SEASON_RUNS, STARTER_SHARE, strength

YEARS = [2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]      # 60경기만 치른 2020년은 뺀다


def slopes(data, skip=None):
    """예상치 1이 득점·실점에 주는 비율. 예측하는 해(skip)는 빼고 구한다."""
    x, y, p, q = (np.concatenate([d[k] for t, d in data.items() if t != skip]) for k in ("bat", "off", "pit", "dfn"))
    return (x @ y) / (x @ x), (p @ q) / (p @ p)


def backtest(n=2000, seed=1):
    rng, data = np.random.default_rng(seed), {}
    for y in YEARS:
        s = strength(y)
        s = s - s.mean()
        o, d = neutral(y)
        bsr, fld = s.bsr.to_numpy() / SEASON_RUNS, s.fld.to_numpy() / SEASON_RUNS
        data[y] = dict(bat=s.bat.to_numpy(), pit=(STARTER_SHARE * s.sp + (1 - STARTER_SHARE) * s.rp).to_numpy(),
                       off=o - o.mean() - bsr, dfn=d - d.mean() + fld, bsr=bsr, fld=fld)
    rows = []
    for y, d in data.items():
        a, b = slopes(data, y)
        off = (a * d["bat"] + d["bsr"])[:, None] + rng.normal(0, SD_OFF, (30, n))
        dfn = (b * d["pit"] - d["fld"])[:, None] + rng.normal(0, SD_DEF, (30, n))
        W, *_ = simulate(off, dfn, park_factors(y - 1), n, rng)     # 일정은 2027년 것을 그대로 쓴다
        place, sd = standings(W, rng)
        t, last = (SEASONS[SEASONS.season == v].set_index("team").reindex(IDS) for v in (y, y - 1))
        real, before = 162 * t.wins / t.games, 162 * last.wins / last.games
        # 실제 순위도 지금의 포스트시즌 방식(리그당 6팀)으로 통일해 센다
        _, real_seed = standings(np.repeat(real.to_numpy()[:, None], 1, 1), np.random.default_rng(0))
        for i, k in enumerate(IDS):
            rows.append(dict(season=y, team=TEAMS.abbr[k], predicted=W[i].mean(), actual=real[k], last_year=before[k],
                             percentile=(W[i] < real[k]).mean(), playoffs=(sd[i] <= 6).mean(), made=bool(real_seed[i, 0] <= 6)))
    r = pd.DataFrame(rows)
    err, carry = r.predicted - r.actual, np.polyfit(r.last_year, r.actual, 1)
    bins = pd.cut(r.playoffs, [0, .15, .3, .45, .6, 1])
    a, b = slopes(data)
    mae = lambda e: round(float(np.abs(e).mean()), 2)
    return r, dict(off_slope=round(float(a), 4), def_slope=round(float(b), 4), team_seasons=len(r), mae=mae(err), mae_all_81=mae(81 - r.actual),
                   mae_last_year=mae(r.last_year - r.actual), mae_last_year_regressed=mae(np.polyval(carry, r.last_year) - r.actual),
                   correlation=round(float(np.corrcoef(r.predicted, r.actual)[0, 1]), 2),
                   cover80=round(float(r.percentile.between(.1, .9).mean()), 3), cover50=round(float(r.percentile.between(.25, .75).mean()), 3),
                   cubs=r[r.team == "CHC"][["season", "predicted", "actual"]].round(1).to_dict("records"),
                   playoff_calibration=[dict(bin=str(k), n=len(g), predicted=round(float(g.playoffs.mean()), 2), actual=round(float(g.made.mean()), 2))
                                        for k, g in r.groupby(bins, observed=True)])
