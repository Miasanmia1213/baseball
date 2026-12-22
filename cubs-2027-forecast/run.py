"""전체 실행: python run.py [--n 40000] [--out results]"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from forecast.backtest import backtest
from forecast.league import GROUPS, IDS, TEAMS, US
from forecast.players import hitters, pitchers
from forecast.season import HITTERS, PITCHERS, run, summary
from forecast.teams import strength

SCENARIOS = {
    "크로우암스트롱 시즌 결장": dict(out=["크로우암스트롱"]), "브레그먼 시즌 결장": dict(out=["브레그먼"]),
    "부시 시즌 결장": dict(out=["부시"]), "로저스 시즌 결장": dict(out=["로저스"]),
    "크로우암스트롱 157(2026년 그대로)": dict(force={"크로우암스트롱": 157}), "크로우암스트롱 105": dict(force={"크로우암스트롱": 105}),
    "사토 130": dict(force={"사토": 130}), "사토 90": dict(force={"사토": 90}),
    "이토 95": dict(force={"이토": 95}), "이토 135": dict(force={"이토": 135}),
    "스틸·호턴 80": dict(force={"스틸": 80, "호턴": 80}), "스틸·호턴 시즌 결장": dict(out=["스틸", "호턴"]),
    "로저스·카브레라 85": dict(force={"로저스": 85, "카브레라": 85}),
    "햅이 돌아온다면": dict(back=["햅"]), "사토 대신 스즈키가 남았다면": dict(back=["스즈키"], out=["사토"]),
    "이마나가·보이드·홈스·가우스먼이 남았다면": dict(back=["이마나가", "보이드", "홈스", "가우스먼"], out=["이토", "개럿", "로저스"]),
    "수비가 리그 평균이라면": dict(no_glove=True), "다른 팀과 같은 자동 계산": dict(auto_us=True),
}


def base_case(n):
    L, o = run(n)
    w, seed = o["W"], o["seed"]

    def when(c):
        return dict(share=round(float(c.mean() * 100), 1), wins=round(float(w[c].mean()), 1), playoffs=round(float((seed[c] <= 6).mean() * 100)),
                    division=round(float((o["place"][c] == 1).mean() * 100)))
    s, W, S, post = strength(2027), L["W"], L["seed"], L["post"]
    pc = lambda m: round(float(m.mean() * 100), 1)
    teams = [dict(team=TEAMS.abbr[t], group=GROUPS[t], wins=round(float(W[i].mean()), 1), p10=int(np.quantile(W[i], .1)), p90=int(np.quantile(W[i], .9)),
                  playoffs=pc(S[i] <= 6), division=pc(L["place"][i] == 1), title=pc(post["champion"][i]), **s.loc[t].round(1).to_dict()) for i, t in enumerate(IDS)]
    us = {k: round(float(o["team_" + k].mean()), 1) for k in ("bat", "bsr", "fld", "sp", "rp")}
    next(t for t in teams if t["team"] == "CHC").update(us)
    nl = np.flatnonzero(TEAMS.league == "NL")
    last_in = np.where(S[nl] == 6, W[nl], 0).max(0)
    central = np.where(L["place"][GROUPS == GROUPS[IDS[US]]] == 1, W[GROUPS == GROUPS[IDS[US]]], 0).max(0)
    big = [k for k in PITCHERS.index[(PITCHERS.role == "main") & (PITCHERS.starts >= 14)]]
    depth = {k: round(float(o[k + "_gs"].mean()), 1) for k in PITCHERS.index if k + "_gs" in o}
    seasons = [{k: round(float(o[k][j])) for k in ["크로우암스트롱", "사토", "로저스", "이토", "스틸", *[b + "_gs" for b in big], "RS", "RA", "W", "place", "seed"]} for j in range(3)]
    return dict(cubs=summary(o), place=[pc(o["place"] == k) for k in range(1, 6)], rounds={k: pc(o[k]) for k in ("ds", "cs", "ws", "champion")},
                strength=us, starts_by_name=depth, last_wildcard_wins=round(float(last_in.mean()), 1), central_winner_wins=round(float(central.mean()), 1),
                last_wildcard_quantiles=[int(v) for v in np.quantile(last_in, [.1, .5, .9])],
                wins_95_plus=when(w >= 95), wins_75_less=when(w <= 75), runs_850=round(float((o["RS"] >= 850).mean() * 100), 1),
                four_starters_20gs=when(sum(o[k + "_gs"] >= 20 for k in big) >= 4), two_or_fewer_20gs=when(sum(o[k + "_gs"] >= 20 for k in big) <= 1),
                pca_mvp=when(o["크로우암스트롱"] >= 140), sato_120=when(o["사토"] >= 120), sato_95=when(o["사토"] <= 95),
                above_brewers=pc(W[US] > W[IDS.index(158)]), head_to_head={TEAMS.abbr[t]: round(float(L["H2H"][i].mean()), 1) for i, t in enumerate(IDS) if i != US},
                teams=sorted(teams, key=lambda x: -x["wins"]), first_seasons=seasons,
                histogram={int(k): int((w == k).sum()) for k in range(w.min(), w.max() + 1)})


def scenario(args):
    name, kw, n = args
    return name, summary(run(n, **kw)[1])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=40000)
    a.add_argument("--out", default="results")
    a = a.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def save(name, obj):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with ProcessPoolExecutor(4) as ex:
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
    pd.concat([HITTERS, PITCHERS])[["name", "role", "born", "proj", "n", "sd", "fld", "bsr"]].astype({"born": float}).round(2).to_csv(out / "projections.csv", index_label="name_ko")
    print("컵스", season["cubs"])
    print("점검", {k: report[k] for k in ("mae", "mae_all_81", "cover80")})


if __name__ == "__main__":
    main()
