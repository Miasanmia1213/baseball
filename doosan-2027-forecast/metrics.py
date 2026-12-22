"""2026년 KBO 선수 지표와 WAR, 2027년 예상 WAR.

python metrics.py  ->  results/metrics_hitters_2026.csv, metrics_pitchers_2026.csv, war_2027.csv,
                       fielding_positions_2026.csv, fielding_players_2026.csv
계산법과 한계는 METHODOLOGY.md 11번.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from forecast.league import park_factors

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "data" / "metrics_2026"
RUNS_PER_GAME = 5.07
RUNS_PER_WIN = RUNS_PER_GAME * 1.5 + 3
REPLACEMENT_PCT = .294
LEAGUE_WAR = (.5 - REPLACEMENT_PCT) * 1440      # 10팀 x 144경기
HITTER_SHARE = .57
STARTER_WEIGHT = 1.5                            # 같은 이닝에서 선발의 대체 수준 가치 / 구원
SB_RUNS, OUT_RUNS = .2, 2 * RUNS_PER_GAME / 27 + .075
FIELD_REGRESSION = .5                           # 타구 방향만 알기 때문에 절반만 믿는다
CATCH_CS, CATCH_PB = .65, .28
# 162경기 기준 포지션 조정
POSITION = {"포": 12.5, "유": 7.5, "二": 2.5, "三": 2.5, "중": 2.5, "좌": -7.5, "우": -7.5, "一": -12.5, "지": -17.5}
OFFICIAL = {"포수": "포", "유격수": "유", "2루수": "二", "3루수": "三", "중견수": "중", "좌익수": "좌", "우익수": "우", "1루수": "一"}
LG = json.loads((ROOT / "data" / "league_2026.json").read_text())
PF = park_factors(2026)


def half_park(team):
    return (1 + PF[team]) / 2


def position_games(starts, official):
    """선수별 포지션 경기 수와 수비 득점. 선발 기록보다 공식 이닝이 길면 이닝에 맞춘다."""
    games = {r.pos: r.starts for r in starts.itertuples()}
    runs = {r.pos: r.plays_runs * FIELD_REGRESSION for r in starts.itertuples()}
    for r in official.itertuples():
        pos, eq = OFFICIAL.get(r.pos), r.ip / 8.9
        if pos and eq > games.get(pos, 0):
            if games.get(pos, 0) > 0:
                runs[pos] *= eq / games[pos]
            games[pos] = eq
    return games, sum(runs.values())


def hitters():
    h = pd.read_csv(SRC / "hitters.csv")
    starts = pd.read_csv(SRC / "fielding_starts.csv")
    off = pd.read_csv(SRC / "fielding_official.csv")

    singles = h.h - h["2b"] - h["3b"] - h.hr
    h["avg"] = h.h / h.ab
    h["obp"] = (h.h + h.bb + h.hbp) / (h.ab + h.bb + h.hbp + h.sf)
    h["slg"] = (singles + 2 * h["2b"] + 3 * h["3b"] + 4 * h.hr) / h.ab
    h["ops"], h["iso"] = h.obp + h.slg, h.slg - h.avg
    h["babip"] = (h.h - h.hr) / (h.ab - h.so - h.hr + h.sf)
    h["k_pct"], h["bb_pct"] = 100 * h.so / h.pa, 100 * h.bb / h.pa

    # 주루: 도루와 주루사를 리그 평균 출루 선수와 비교
    sb = h.sb * SB_RUNS - (h.cs + h.oob + h.pko) * OUT_RUNS
    on_first = singles + h.bb + h.hbp - h.ibb
    h["bsr"] = sb - sb.sum() / on_first.sum() * on_first

    # 포수: 도루 저지와 포일
    c = off[off.pos == "포수"]
    cs_rate, pb_rate = c.CS.sum() / (c.CS + c.SB).sum(), c.PB.sum() / c.ip.sum()
    catch = ((c.CS - cs_rate * (c.CS + c.SB)) * CATCH_CS - (c.PB - pb_rate * c.ip) * CATCH_PB).groupby(c.player_id).sum()

    pos, fld = [], []
    for r in h.itertuples():
        games, runs = position_games(starts[(starts.team == r.team) & (starts.name == r.name)], off[off.player_id == r.player_id])
        pos.append(sum(POSITION[p] * g / 162 for p, g in games.items()))
        fld.append(runs + catch.get(r.player_id, 0))
    h["fld"], h["pos_adj"] = fld, pos
    h["bat"] = (h.wrc_plus / 100 / h.team.map(half_park) - 1) * LG["runs_per_pa"] * h.pa
    for col in ("bat", "pos_adj"):
        h[col] -= h[col].sum() / h.pa.sum() * h.pa
    h["rep"] = LEAGUE_WAR * HITTER_SHARE * RUNS_PER_WIN * h.pa / h.pa.sum()
    h["war"] = (h.bat + h.bsr + h.fld + h.pos_adj + h.rep) / RUNS_PER_WIN
    return h


def pitchers():
    p = pd.read_csv(SRC / "pitchers.csv")
    p["ip"] = p.outs / 3
    p["era"], p["whip"], p["hr9"] = 9 * p.er / p.ip, (p.h + p.bb) / p.ip, 9 * p.hr / p.ip
    p["k_pct"], p["bb_pct"] = 100 * p.so / p.bf, 100 * p.bb / p.bf
    p["k_bb_pct"] = p.k_pct - p.bb_pct
    runners = p.h + p.bb + p.hbp
    p["babip"] = (p.h - p.hr) / (p.bf - p.so - p.bb - p.hbp - p.hr)
    p["lob_pct"] = 100 * (runners - p.r) / (runners - 1.4 * p.hr)
    fly = p.ao + p.hr
    p["hr_fb"] = 100 * p.hr / fly
    p["xfip"] = p.fip + 13 * (fly * p.hr.sum() / fly.sum() - p.hr) / p.ip

    park = p.team.map(half_park)
    lg_ra, lg_era = 9 * p.r.sum() / p.ip.sum(), 9 * p.er.sum() / p.ip.sum()
    p["era_minus"] = 100 * p.era / park / lg_era
    p["fip_minus"] = 100 * p.fip / park / ((p.fip * p.ip).sum() / p.ip.sum())
    weight = (p.starter_share * STARTER_WEIGHT + 1 - p.starter_share) * p.ip
    rep = weight / weight.sum() * LEAGUE_WAR * (1 - HITTER_SHARE) * RUNS_PER_WIN
    for name, rate in (("fwar", (p.fip + lg_ra - lg_era) / park), ("ra9_war", 9 * p.r / p.ip / park)):
        runs = (lg_ra - rate) * p.ip / 9
        p[name] = (runs - runs.sum() / p.ip.sum() * p.ip + rep) / RUNS_PER_WIN
    p.attrs["rep_runs_per_weighted_ip"] = rep.sum() / weight.sum()
    return p


def fielding_ledger():
    """자리별·선수별 수비 손익(회귀 전). 순손익 = 실책 몫 + 범위 몫."""
    starts = pd.read_csv(SRC / "fielding_starts.csv")
    off = pd.read_csv(SRC / "fielding_official.csv").assign(pos=lambda d: d.pos.map(OFFICIAL)).dropna(subset="pos")
    c = off[off.pos == "포"]
    cs_rate, pb_rate = c.CS.sum() / (c.CS + c.SB).sum(), c.PB.sum() / c.ip.sum()
    catch = c[["team", "name", "pos"]].assign(
        runs=(c.CS - cs_rate * (c.CS + c.SB)) * CATCH_CS - (c.PB - pb_rate * c.ip) * CATCH_PB)
    field = starts[~starts.pos.isin(["포", "지"])].rename(columns={"plays_runs": "runs"})[["team", "name", "pos", "runs"]]
    players = pd.concat([field, catch])
    pos = players.groupby(["team", "pos"]).runs.agg(
        gain=lambda x: x[x > 0].sum(), loss=lambda x: x[x < 0].sum(), net="sum").reset_index()
    pos["rank"] = pos.groupby("pos").net.rank(ascending=False).astype(int)

    # 실책 몫: 같은 이닝을 뛴 리그 평균 야수보다 더하거나 덜한 실책
    f = off[off.pos != "포"].groupby(["team", "pos"])[["E", "ip"]].sum().reset_index()
    rate = f.groupby("pos").E.sum() / f.groupby("pos").ip.sum()
    f["error_runs"] = -(f.E - f.pos.map(rate) * f.ip) * f.pos.map(lambda x: .85 if x in "좌중우" else .75)
    pos = pos.merge(f[["team", "pos", "error_runs"]], how="left")
    pos["range_runs"] = pos.net - pos.error_runs
    return pos, players


# 2027년 예상 포지션. 여러 자리를 맡으면 평균을 쓴다.
POSITION_2027 = {"양의지": "포지", "록클리어": "一", "박준순": "二", "김민석": "좌", "안재석": "三", "박동원": "포", "박지훈": "三一",
                 "강승호": "一二", "박찬호": "유", "조수행": "좌우중", "정수빈": "중", "배정대": "우", "오명진": "二", "양석환": "一지",
                 "윤준호": "포", "김대한": "우", "류승민": "우", "이유찬": "二", "김인태": "지"}


def war_2027(h, p):
    """시뮬레이션의 평균 타석·이닝에 예상 wRC+, ERA와 줄인 주루·수비를 더한다. 팀 승수 계산에는 쓰지 않는다."""
    sim = json.loads((ROOT / "results" / "players.json").read_text())
    park, rows = half_park("OB"), []
    raw = pd.Series(0., h.index)
    starts = pd.read_csv(SRC / "fielding_starts.csv")
    off = pd.read_csv(SRC / "fielding_official.csv")
    for i, r in enumerate(h.itertuples()):
        games, _ = position_games(starts[(starts.team == r.team) & (starts.name == r.name)], off[off.player_id == r.player_id])
        raw.iloc[i] = sum(POSITION[x] * g / 162 for x, g in games.items())
    offset = -raw.sum() / h.pa.sum()
    rep = LEAGUE_WAR * HITTER_SHARE * RUNS_PER_WIN / h.pa.sum()
    for r in pd.read_csv(ROOT / "data" / "hitters.csv").itertuples():
        pa, seen = sim["hitters"][r.name]["pa_mean"], h[h.name == r.name]
        extra = 0
        if len(seen):
            s = seen.iloc[0]
            extra = s.bsr / (s.pa + 300) * pa + .5 * s.fld / (s.pa + 100) * pa
        where = POSITION_2027.get(r.name)
        adj = np.mean([POSITION[x] for x in where]) * pa / 600 * .93 + offset * pa if where else 0
        bat = (r.wrc_plus / 100 / park - 1) * LG["runs_per_pa"] * pa
        rows.append(("타자", r.name, pa, (bat + extra + adj + rep * pa) / RUNS_PER_WIN))
    lg_ra, lg_era = 9 * p.r.sum() / p.ip.sum(), 9 * p.er.sum() / p.ip.sum()
    for r in pd.read_csv(ROOT / "data" / "pitchers.csv").itertuples():
        s = sim["pitchers"][r.name]
        ip = s["ip_mean"]
        per_start = 0 if pd.isna(r.ip_per_start) else r.ip_per_start
        share = min(1, s["starts_mean"] * per_start / ip)
        runs = (lg_ra - s["era_mean"] * lg_ra / lg_era / park) * ip / 9
        rows.append(("투수", r.name, ip, (runs + (share * STARTER_WEIGHT + 1 - share) * ip * p.attrs["rep_runs_per_weighted_ip"]) / RUNS_PER_WIN))
    return pd.DataFrame(rows, columns=["role", "name", "pa_or_ip", "war"])


if __name__ == "__main__":
    h, p = hitters(), pitchers()
    out = ROOT / "results"
    h.round(3).to_csv(out / "metrics_hitters_2026.csv", index=False)
    p.round(3).to_csv(out / "metrics_pitchers_2026.csv", index=False)
    fp, fn = fielding_ledger()
    fp.round(2).to_csv(out / "fielding_positions_2026.csv", index=False)
    fn.round(2).to_csv(out / "fielding_players_2026.csv", index=False)
    w = war_2027(h, p)
    w.round(2).to_csv(out / "war_2027.csv", index=False)
    print(h[h.team == "OB"].nlargest(8, "war")[["name", "pa", "wrc_plus", "bat", "bsr", "fld", "war"]].round(1).to_string(index=False))
    print(p[p.team == "OB"].nlargest(8, "fwar")[["name", "ip", "era", "fip", "xfip", "fwar", "ra9_war"]].round(2).to_string(index=False))
    print(w.groupby("role").war.sum().round(1).to_dict())
