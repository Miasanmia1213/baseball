import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forecast.league import neutral_ratings, park_factors  # noqa: E402
from forecast.season import HITTERS, PITCHERS, RELIEF_IP, TEAM_PA, bullpen, lineup, rotation, run, summary  # noqa: E402


def test_every_season_is_complete():
    _, W, R, o = run(n=200)
    assert (np.sort(R, axis=0) == np.arange(1, 11)[:, None]).all()
    assert (W.sum(0) <= 720).all() and (W.sum(0) > 650).all()
    assert (o["W"] + o["D"] <= 144).all()


def test_every_game_has_a_named_starter():
    gs = rotation(np.random.default_rng(0), 5000)
    assert np.allclose(gs.sum(0), 144)
    assert gs.max() <= 30 + 1e-6


def test_playing_time_adds_up():
    rng = np.random.default_rng(0)
    assert np.allclose(lineup(rng, 2000).sum(0), TEAM_PA)
    assert np.allclose(bullpen(rng, 2000).sum(0), RELIEF_IP, rtol=.01)
    assert HITTERS.pa.sum() == TEAM_PA and PITCHERS.relief_ip.sum() == 547


def test_nobody_is_lumped_together():
    names = list(HITTERS.name) + list(PITCHERS.name)
    assert len(names) == len(set(names))
    assert not [k for k in names if "그 외" in k or "나머지" in k or "선발" in k]
    last = pd.read_csv(ROOT / "data/players_2026.csv")
    stay = last[last.status_2027.str.contains("잔류")]
    assert set(stay.name) <= set(names)


def test_park_factors_average_one():
    assert abs(np.mean(list(park_factors(2026).values())) - 1) < 1e-9
    assert neutral_ratings(2026)[2]["OB"] < 1       # 잠실은 투수 구장


def test_losing_the_ace_hurts():
    base, hurt = (summary(run(n=3000, force=f)[3]) for f in (None, {"곽빈": "out"}))
    assert hurt["wins"] < base["wins"] - 2


def test_matches_published_result():
    published = json.loads((ROOT / "results/season.json").read_text(encoding="utf-8"))["doosan"]
    now = summary(run(n=10000)[3])
    assert abs(now["wins"] - published["wins"]) < 0.5
    assert abs(now["top5"] - published["top5"]) < 2.5


def test_war_adds_up_to_the_league_total():
    import metrics
    h, p = metrics.hitters(), metrics.pitchers()
    # 수비 득점은 0으로 맞추지 않아 합계가 0.5승쯤 벗어난다
    for col in ("fwar", "ra9_war"):
        assert abs(h.war.sum() + p[col].sum() - metrics.LEAGUE_WAR) < 1
    assert abs(h.bat.sum()) < 1e-6 and abs(h.bsr.sum()) < 1e-6 and abs(h.pos_adj.sum()) < 1e-6


def test_war_2027_covers_every_simulated_player():
    import metrics
    w = metrics.war_2027(metrics.hitters(), metrics.pitchers())
    assert len(w) == len(HITTERS) + len(PITCHERS) and w.war.notna().all()


def test_fielding_ledger_balances():
    import metrics
    pos, players = metrics.fielding_ledger()
    # 자리별 합과 선수별 합이 같고, 순손익은 실책 몫과 범위 몫으로 나뉜다
    assert np.allclose(pos.groupby("team").net.sum(), players.groupby("team").runs.sum())
    assert np.allclose(pos.gain + pos.loss, pos.net)
    split = pos.dropna(subset="error_runs")
    assert np.allclose(split.error_runs + split.range_runs, split.net)
    assert abs(pos[pos.team == "OB"].net.sum() + 35.5) < .1
