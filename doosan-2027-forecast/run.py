"""전체 실행: python run.py [--n 40000] [--out results]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from forecast.backtest import backtest
from forecast.players import hitters, pitchers
from forecast.season import run, summary

NAMES = dict(OB="두산", LG="LG", HT="KIA", SS="삼성", KT="KT", SK="SSG", HH="한화", NC="NC", LT="롯데", WO="키움")
SCENARIOS = {
    "홈런 그대로": dict(park=1.0), "홈런 +30%": dict(park=1.3), "홈런 +90%": dict(park=1.9),
    "곽빈 시즌 결장": dict(force={"곽빈": "out"}), "곽빈 2.24": dict(force={"곽빈": 2.24}),
    "외국인 선발 둘 다 5.20": dict(force={"수아레즈": 5.2, "비벤스": 5.2}),
    "외국인 선발 2.90·3.20": dict(force={"수아레즈": 2.9, "비벤스": 3.2}),
    "5선발 6.90": dict(force={"5선발": 6.9}), "5선발 4.30": dict(force={"5선발": 4.3}),
    "록클리어 85": dict(force={"록클리어": 85}), "록클리어 130": dict(force={"록클리어": 130}),
    "양의지 90": dict(force={"양의지": 90}), "양의지 130": dict(force={"양의지": 130}),
}


def base_case(n):
    teams, W, R, o = run(n)
    w, r = o["W"], o["rank"]
    five = r <= 5
    healthy = np.all([o[k + "_gs"] >= 25 for k in ("곽빈", "최민석", "수아레즈", "비벤스")], axis=0)
    trio = (o["록클리어"] >= 120) & (o["5선발"] <= 5) & (o["최민석"] <= 3.7)

    def when(c):
        return dict(share=round(float(c.mean() * 100), 1), wins=round(float(w[c].mean()), 1), top5=round(float(five[c].mean() * 100)))
    table = [dict(team=NAMES[t], wins=round(float(W[i].mean()), 1), p10=int(np.quantile(W[i], .1)), p90=int(np.quantile(W[i], .9)),
                  top5=round(float((R[i] <= 5).mean() * 100)), first=round(float((R[i] == 1).mean() * 100))) for i, t in enumerate(teams)]
    return dict(doosan=summary(o), rank=[round(float((r == k).mean() * 100), 1) for k in range(1, 11)],
                wins_82_plus=round(float((w >= 82).mean() * 100), 1), wins_65_less=round(float((w <= 65).mean() * 100), 1),
                fifth_place_wins=round(float(np.sort(W, 0)[-5].mean()), 1),
                four_starters_25gs=when(healthy), gwak_under_20gs=when(o["곽빈_gs"] < 20), three_things_right=when(trio),
                teams=sorted(table, key=lambda x: -x["wins"]),
                histogram={int(k): int((w == k).sum()) for k in range(w.min(), w.max() + 1)})


def scenario(args):
    name, kw, n = args
    o = run(n, **kw)[3]
    d = summary(o)
    if name == "홈런 그대로":     # 새 구장 효과를 빼고 2026년(688득점, 630실점)과 비교
        d["more_runs_than_2026"] = round(float((o["RS"] > 688).mean() * 100))
        d["fewer_allowed_than_2026"] = round(float((o["RA"] < 630).mean() * 100))
    return name, d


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
        base = ex.submit(base_case, a.n)
        check = ex.submit(backtest)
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
    print("두산", season["doosan"])
    print("점검", {k: report[k] for k in ("mae", "mae_all_72", "cover80")})


if __name__ == "__main__":
    main()
