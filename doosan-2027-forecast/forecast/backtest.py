"""점검: 다른 아홉 팀에 쓴 방식으로 2016~2026년을 하나씩 예측해 본다."""
import numpy as np
import pandas as pd
from .league import GAMES, SEASONS, neutral_ratings, ranks, simulate_league
from .season import SD_DEF, SD_OFF


def backtest(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    base = {y: neutral_ratings(y) for y in range(2015, 2027)}
    pairs = np.array([(base[y][j][k], base[y + 1][j][k], j, y)
                      for y in range(2015, 2026) for j in (0, 1) for k in base[y][0]])
    fit = {}
    for j, name in enumerate(("off", "def")):
        q = pairs[pairs[:, 2] == j]
        b = np.polyfit(q[:, 0], q[:, 1], 1)
        fit[name] = dict(carry=round(b[0], 3), resid_sd=round(float((q[:, 1] - np.polyval(b, q[:, 0])).std()), 4))
    rows = []
    for y in range(2015, 2026):
        train = pairs[pairs[:, 3] != y]     # 예측하는 해는 빼고 회귀 비율을 구한다
        c = [np.polyfit(train[train[:, 2] == j][:, 0], train[train[:, 2] == j][:, 1], 1)[0] for j in (0, 1)]
        teams = list(base[y][0])
        off = {k: base[y][0][k] * c[0] + rng.normal(0, SD_OFF, n) for k in teams}
        dfn = {k: base[y][1][k] * c[1] + rng.normal(0, SD_DEF, n) for k in teams}
        lg = 5.07                           # 승패에는 거의 영향이 없어 한 값으로 고정
        W, D, _, _ = simulate_league(teams, off, dfn, base[y][2], n, rng, lg)
        R = ranks(W, D, rng)
        real = SEASONS[SEASONS.season == y + 1].set_index("team")
        for i, k in enumerate(teams):
            won = real.wins[k] / (GAMES - real.ties[k])
            rows.append(dict(season=y + 1, team=k, predicted=round(W[i].mean(), 1), actual=int(real.wins[k]),
                             percentile=float((W[i] / (GAMES - D[i]) < won).mean()), top5=float((R[i] <= 5).mean())))
    r = pd.DataFrame(rows)
    real5 = r.groupby("season").actual.rank(ascending=False, method="first") <= 5
    bins = pd.cut(r.top5, [0, .35, .5, .65, 1])
    calib = [dict(bin=str(b), n=len(g), predicted=round(g.top5.mean(), 2), actual=round(float(real5[g.index].mean()), 2))
             for b, g in r.groupby(bins, observed=True)]
    err = r.predicted - r.actual
    return r, dict(fit=fit, mae=round(float(err.abs().mean()), 2),
                   mae_all_72=round(float((72 - r.actual).abs().mean()), 2),
                   cover80=round(float(r.percentile.between(.1, .9).mean()), 3),
                   cover50=round(float(r.percentile.between(.25, .75).mean()), 3), top5_calibration=calib)
