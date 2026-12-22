"""일본에서 건너온 선수의 예상치: 2016년 이후 같은 길을 간 선수들의 NPB 기록과 메이저 첫 2년으로 맞춘 직선."""
import numpy as np
import pandas as pd
from .projections import DATA

MOVERS = pd.read_csv(DATA / "npb_movers.csv")
ROLE = {"bat": "bat", "pit": "sp"}


def line(side):
    d = MOVERS[(MOVERS.side == side) & MOVERS.mlb.notna()]
    w = d.chance.to_numpy(float) ** .25           # polyfit은 가중치를 제곱하므로 출전량의 제곱근만큼 믿는다
    return np.polyfit(d.npb, d.mlb, 1, w=w)


def newcomers():
    d = MOVERS[MOVERS.mlb.isna()].copy()
    d["proj"] = [round(float(np.polyval(line(s), v)), 1) for s, v in zip(d.side, d.npb)]
    return d.set_index("id")
