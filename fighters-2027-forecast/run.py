"""전체 실행: python run.py [--n 40000] [--out results]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from forecast.backtest import backtest
from forecast.league import PACIFIC
from forecast.players import hitters, pitchers
from forecast.season import HITTERS, RELIEVERS, STARTERS, run, summary

NAMES = dict(f="닛폰햄", h="소프트뱅크", l="세이부", b="오릭스", e="라쿠텐", m="롯데")
SCENARIOS = {
    "다쓰 시즌 결장": dict(force={"다쓰": "out"}), "기타야마 시즌 결장": dict(force={"기타야마": "out"}),
    "레이예스 시즌 결장": dict(force={"레이예스": "out"}), "야나가와 시즌 결장": dict(force={"야나가와": "out"}),
    "다쓰 65": dict(force={"다쓰": 65}), "아리하라 125": dict(force={"아리하라": 125}),
    "호소노·후쿠시마 80": dict(force={"호소노": 80, "후쿠시마": 80}),
    "호소노·후쿠시마 125": dict(force={"호소노": 125, "후쿠시마": 125}),
    "레이예스 175": dict(force={"레이예스": 175}), "레이예스 120": dict(force={"레이예스": 120}),
    "기요미야·만나미 140": dict(force={"기요미야": 140, "만나미": 140}), "미즈노 100": dict(force={"미즈노": 100}),
    "이토가 남았다면": dict(keep_gone=True),
    "레이니 70": dict(force={"레이니": 70}), "레이니 115": dict(force={"레이니": 115}),
    "다른 팀 이적 없음": dict(drop_moves=True),
}


def base_case(n):
    W, R, o = run(n)
    w, r = o["W"], o["rank"]

    def when(c):
        return dict(share=round(float(c.mean() * 100), 1), wins=round(float(w[c].mean()), 1),
                    top3=round(float((r[c] <= 3).mean() * 100)), first=round(float((r[c] == 1).mean() * 100)))
    big = [k for k in STARTERS.index if STARTERS.starts[k] >= 19]
    depth = {k: round(float(o[k + "_gs"].mean()), 1) for k in STARTERS.index[STARTERS.role == "depth"]}
    healthy = sum(o[k + "_gs"] >= 20 for k in big) >= 4
    h = PACIFIC.index("h")
    table = [dict(team=NAMES[t], wins=round(float(W[i].mean()), 1), p10=int(np.quantile(W[i], .1)), p90=int(np.quantile(W[i], .9)),
                  top3=round(float((R[i] <= 3).mean() * 100)), first=round(float((R[i] == 1).mean() * 100))) for i, t in enumerate(PACIFIC)]
    return dict(fighters=summary(o), rank=[round(float((r == k).mean() * 100), 1) for k in range(1, 7)],
                team_wrc=round(float(o["team_wrc"].mean()), 1), depth_starts=round(float(o["depth_gs"].mean()), 1), depth_starts_by_name=depth,
                runs_scored_591=round(float((o["RS"] >= 591).mean() * 100)), runs_allowed_529=round(float((o["RA"] < 529).mean() * 100)),
                wins_85_plus=when(w >= 85), wins_65_less=when(w <= 65), hawks_under_80=when(W[h] < 80),
                above_hawks=round(float((r < R[h]).mean() * 100)),
                four_starters_20gs=when(healthy), tatsu_ace=when(o["다쓰"] <= 70),
                third_place_wins=round(float(np.sort(W, 0)[-3].mean()), 1), first_place_wins=round(float(W.max(0).mean()), 1),
                teams=sorted(table, key=lambda x: -x["wins"]),
                histogram={int(k): int((w == k).sum()) for k in range(w.min(), w.max() + 1)})


def scenario(args):
    name, kw, n = args
    return name, summary(run(n, **kw)[2])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=40000)
    a.add_argument("--out", default="results")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def save(name, obj):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with ProcessPoolExecutor() as ex:
        base, check = ex.submit(base_case, a.n), ex.submit(backtest)
        sc = dict(ex.map(scenario, [(k, v, a.n) for k, v in SCENARIOS.items()]))
        season, (detail, report) = base.result(), check.result()
    rng = np.random.default_rng(11)
    h, ht = hitters(a.n, rng)
    p, pt = pitchers(a.n, rng)
    save("season.json", season)
    save("scenarios.json", sc)
    save("players.json", dict(hitters=h, hitters_team=ht, pitchers=p, pitchers_team=pt))
    save("backtest.json", report)
    detail.round(3).to_csv(out / "backtest_teams.csv", index=False)
    HITTERS.drop(columns="role").astype(float).round(3).to_csv(out / "projections_hitters.csv", index_label="name")
    for name, frame in (("starters", STARTERS), ("relievers", RELIEVERS)):
        frame[["base", "adjust", "minus", "era", "era_2026"]].astype(float).round(3).to_csv(
            out / f"projections_{name}.csv", index_label="name")
    print("닛폰햄", season["fighters"])
    print("점검", {k: report[k] for k in ("mae", "mae_all_70", "cover80")})


if __name__ == "__main__":
    main()
