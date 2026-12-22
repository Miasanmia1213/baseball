import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forecast.league import IDS, SCHEDULE, SEASONS, TEAMS, US, park_factors  # noqa: E402
from forecast.projections import history, params, project  # noqa: E402
from forecast.season import HITTERS, PEN_IP, PITCHERS, playing_time, run, starts, summary  # noqa: E402
from forecast.teams import ROSTERS, TEAM_PA, fill  # noqa: E402


def test_schedule_is_162_games():
    n = SCHEDULE.groupby("home").games.sum() + SCHEDULE.groupby("away").games.sum()
    assert (n == 162).all() and len(n) == 30


def test_2026_input_matches_official_record():
    c = SEASONS[(SEASONS.season == 2026) & (SEASONS.team == 112)].iloc[0]
    assert (c.games, c.wins, c.runs_scored, c.runs_allowed) == (162, 89, 850, 703)
    h = history("bat").query("season == 2026 and id == 691718").iloc[0]
    assert (h.pa, h.hr) == (726, 45)


def test_every_roster_player_is_named():
    """40인 명단 전원이 빠짐없이 들어 있다."""
    r = ROSTERS[(ROSTERS.season == 2027) & (ROSTERS.team == 112)]
    assert set(r.id) <= set(HITTERS.id) | set(PITCHERS.id)
    assert not set(HITTERS.index) & set(PITCHERS.index)


def test_named_players_cover_the_whole_season():
    pa, gs, ip = playing_time(np.random.default_rng(0), 500)
    for part, total in ((pa, TEAM_PA), (gs, 162), (ip, PEN_IP)):
        assert np.allclose(sum(part.values()), total)
    assert starts(30, np.random.default_rng(0), 5000).max() <= 33


def test_standings_and_postseason_are_complete():
    L, _ = run(n=300)
    assert (L["W"].sum(0) == 2430).all()
    assert ((L["seed"] <= 6).sum(0) == 12).all() and ((L["place"] == 1).sum(0) == 6).all()
    assert (L["post"]["champion"].sum(0) == 1).all() and (L["post"]["ds"].sum(0) == 8).all()


def test_more_evidence_means_less_regression():
    regular, rookie = project("bat", [691718, 691718], [2002.2, 2002.2], 2027), project("bat", [999999999], [2002.2], 2027)
    assert regular[1][0] > 1000 and rookie[1][0] == 0
    p = params()["bat"]
    assert abs(rookie[0][0] - (p["mean"] + p["thin"] + p["young"] * 0.7)) < 1


def test_fill_reaches_total():
    x = ROSTERS.head(5).id * 0 + [300, 200, 100, 50, 10]
    assert abs(fill(x, 1320).sum() - 1320) < 1e-6 and list(fill(x, 550).round()) == [300, 200, 50, 0, 0]


def test_parks():
    pf = park_factors(2026)
    assert abs(pf.mean() - 1) < 1e-9 and IDS[int(pf.argmax())] == 115 and TEAMS.abbr[IDS[US]] == "CHC"


def test_losing_the_best_player_hurts():
    assert summary(run(n=4000, out=["크로우암스트롱"])[1])["wins"] < summary(run(n=4000)[1])["wins"] - 2


def test_matches_published_result():
    published = json.loads((ROOT / "results/season.json").read_text(encoding="utf-8"))["cubs"]
    now = summary(run(n=10000)[1])
    assert abs(now["wins"] - published["wins"]) < 0.5 and abs(now["playoffs"] - published["playoffs"]) < 2.5
