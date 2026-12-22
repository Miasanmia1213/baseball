"""계수 구하기: python fit.py → data/params.json. 데이터가 바뀌었을 때만 다시 돌리면 된다."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from forecast.projections import CLIP, DATA, PARAMS, SPEC, TARGET, features, history, predict

YEARS = [y for y in range(2018, 2027) if y != 2020]     # 맞힐 시즌. 60경기만 치른 2020년은 뺀다
NAMES = ["y2", "y3", "track", "aaa", "aaa_shift", "aa", "aa_shift", "prior", "mean", "thin", "tau", "young", "mid", "old"]
START = {"bat": [.6, .4, .5, .5, -20, .4, -30, 250, 105, -20, 300, 1, -.5, -.5],
         "pit": [.6, .4, .5, .4, 20, .2, 30, 100, 95, 10, 60, .3, .5, .5]}
BOUNDS = {"bat": [(0, 1), (0, 1), (0, 1), (0, 1), (-60, 20), (0, 1), (-80, 20), (20, 2000), (60, 130), (-60, 0), (100, 900), (-1, 3), (-4, 2), (-5, 2)],
          "pit": [(0, 1), (0, 1), (0, 1), (0, 1), (-10, 60), (0, 1), (-10, 80), (10, 1000), (60, 130), (0, 40), (20, 300), (-3, 3), (-3, 5), (-3, 5)]}


def table(side):
    h, out = history(side), []
    for y in YEARS:
        now = h[h.season == y].dropna(subset=["born"]).set_index("id")
        f = features(side, now.index, y)
        f["age"], f["t"] = y + .5 - now.born, now[TARGET[side]].clip(*CLIP[side])
        f["w"], f["season"] = now[SPEC[side][2]], y
        if side == "pit":
            f["gs_share"] = now.gs / now.g
        out.append(f.dropna(subset=["t"]))
    return pd.concat(out)


def solve(side, d, fixed=None):
    """이듬해 기록과의 차이를 타석(이닝)으로 가중한 제곱 오차가 가장 작은 계수."""
    scale = np.maximum(np.abs(START[side]), .1)
    bounds = [(v, v) if (v := (fixed or {}).get(k)) is not None else b for k, b in zip(NAMES, BOUNDS[side])]
    x0 = np.clip(START[side], [b[0] for b in bounds], [b[1] for b in bounds])
    c = {k: d[k].to_numpy(float) for k in d}

    def loss(z):
        e = predict(side, c, c["age"], dict(zip(NAMES, z * scale)))[0] - c["t"]
        return (c["w"] * e * e).sum() / c["w"].sum()
    r = minimize(loss, x0 / scale, method="L-BFGS-B", bounds=[(a / s, b / s) for (a, b), s in zip(bounds, scale)], options=dict(maxiter=500))
    return {k: round(float(v), 4) for k, v in zip(NAMES, r.x * scale)}, float(r.fun ** .5)


def runs_shrink(stat):
    """수비·주루 득점(타석당)의 이듬해 예측에 가장 좋은 회귀의 양."""
    h = history("bat")
    s = h.set_index(["season", "id"])
    best = None
    now = h[h.season.isin(YEARS) & (h.pa >= 100)]
    lag = [s.reindex(pd.MultiIndex.from_arrays([now.season - k, now.id]))[[stat, "pa"]].fillna(0).to_numpy(float) for k in (1, 2, 3)]
    for y2 in (.4, .6, .8, 1):
        for y3 in (0, .2, .4, .6, .8):
            num, n = (sum(w * a[:, j] for w, a in zip((1, y2, y3), lag)) for j in (0, 1))
            for prior in (100, 200, 300, 450, 600, 800, 1100, 1500):
                e = (num / (n + prior) - now[stat] / now.pa) ** 2 * now.pa
                if best is None or e.sum() < best[0]:
                    best = (e.sum(), dict(y2=y2, y3=y3, prior=prior))
    return best[1]


def chance():
    """12월 명단에 있던 선수가 이듬해 얼마나 나섰는지(최소제곱)."""
    from forecast.projections import history, minors, project
    R = pd.read_csv(DATA / "rosters.csv")
    out = {}
    for role, side in (("bat", "bat"), ("sp", "pit"), ("rp", "pit")):
        X, Y = [], []
        for y in YEARS:
            r = R[(R.season == y) & ((R.pos == "P") == (side == "pit"))]
            f, h = features(side, list(r.id), y), history(side)
            def lag(k):
                a = h[h.season == y - k].set_index("id").reindex(f.index)
                return (a.pa if role == "bat" else a.gs if role == "sp" else a.ip * (1 - (a.gs / a.g) ** .5)).fillna(0)
            m = minors(side)
            a = m[(m.season == y - 1) & (m.level == 11)].set_index("id").reindex(f.index)
            m1 = (a.pa if role == "bat" else a.gs if role == "sp" else a.g - a.gs).fillna(0)
            v, _ = project(side, r.id, r.born, y)
            X.append(np.column_stack([lag(1), lag(2), lag(3), m1, v - 100, np.clip(y + .5 - r.born - 30, 0, 12), np.ones(len(r))]))
            Y.append(lag(0))
        out[role] = [round(float(v), 4) for v in np.linalg.lstsq(np.vstack(X), np.concatenate(Y), rcond=None)[0]]
    return out


def main():
    p, report = {}, {}
    for side in ("bat", "pit"):
        d = table(side)
        p[side], full = solve(side, d)
        report[side] = dict(players=len(d), rmse=round(full, 2), rmse_without_tracking=round(solve(side, d, dict(track=0))[1], 2),
                            rmse_tracking_only=round(solve(side, d, dict(track=1))[1], 2),
                            rmse_same_for_everyone=round(float(np.sqrt(np.average((d.t - np.average(d.t, weights=d.w)) ** 2, weights=d.w))), 2))
        if side == "pit":     # FIP 자리에 지난해 평균자책점을 넣어 본다
            z = d.assign(**{f"v{k}": d[f"e{k}"] for k in (1, 2, 3)})
            report[side]["rmse_era_only"] = round(solve(side, z, dict(track=0))[1], 2)
            q, r = solve(side, z)
            report[side]["era_plus_xera"] = dict(rmse=round(r, 2), era_share=round(1 - q["track"], 2))
        e = d.t - predict(side, d, d.age, p[side])[0]
        cut = dict(regular=(d.w >= 400)) if side == "bat" else dict(starter=(d.gs_share > .7) & (d.w >= 100), reliever=(d.gs_share < .2) & (d.w >= 45))
        for k, m in cut.items():
            report[side][k] = dict(n=int(m.sum()), avg_chances=round(float(d.w[m].mean())), error_sd=round(float(e[m].std()), 1))
    p["glove"], p["legs"] = runs_shrink("fld"), runs_shrink("bsr")
    PARAMS.write_text(json.dumps(p), encoding="utf-8")
    p["chance"] = chance()
    p["report"] = report
    PARAMS.write_text(json.dumps(p, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(p, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
