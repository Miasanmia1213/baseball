import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forecast.league import CENTRAL, LEAGUE, PACIFIC, SEASONS, neutral_ratings, park_factors, schedule  # noqa: E402
from forecast.projections import hitter_seasons, pitcher_seasons  # noqa: E402
from forecast.season import (HITTERS, RELIEVERS, STARTERS, hitter_time, reliever_time, run, starter_time,  # noqa: E402
                             starts, summary)


def test_schedule_is_143_games():
    games = {t: 0 for t in PACIFIC + CENTRAL}
    pairs = {}
    for home, away, k in schedule():
        games[home] += k
        games[away] += k
        key = frozenset((home, away))
        pairs[key] = pairs.get(key, 0) + k
    assert all(games[t] == 143 for t in PACIFIC)
    assert all(v == (25 if k <= set(PACIFIC) else 3) for k, v in pairs.items())


def test_every_season_is_complete():
    W, R, o = run(n=200)
    assert (np.sort(R, axis=0) == np.arange(1, 7)[:, None]).all()
    assert (o["W"] + o["D"] <= 143).all()


def test_2026_input_matches_official_record():
    f = SEASONS[(SEASONS.season == 2026) & (SEASONS.team == "f")].iloc[0]
    assert (f.games, f.runs_scored, f.runs_allowed) == (143, 591, 529)
    h = hitter_seasons().query("season == 2026 and name == '레이예스'").iloc[0]
    assert (h.pa, h.hr) == (531, 32)
    p = pitcher_seasons().query("season == 2026 and name == '기타야마'").iloc[0]
    assert round(p.era, 2) == 2.56


def test_starts_are_capped():
    rng = np.random.default_rng(0)
    for name, p in STARTERS.iterrows():
        assert starts(p.starts, rng, 5000).max() <= 26


def test_named_players_cover_the_whole_season():
    """이름 없는 임시 선발이나 백업 묶음이 없다. 모든 몫이 이름 있는 선수에게 간다."""
    rng = np.random.default_rng(0)
    assert np.allclose(sum(starter_time(rng, 500).values()), 143)
    assert np.allclose(sum(hitter_time(rng, 500).values()), 5350)
    assert np.allclose(sum(reliever_time(rng, 500).values()), 143 * (9 - LEAGUE["starter_ip"]))


def test_depth_players_sit_at_replacement_level():
    for frame, column, level in ((HITTERS, "proj", "bench_wrc"), (STARTERS, "minus", "spare_minus"),
                                 (RELIEVERS, "minus", "spare_relief")):
        d = frame[frame.role == "depth"]
        assert abs(np.average(d[column].astype(float), weights=d.weight.astype(float)) - LEAGUE[level]) < 1e-6


def test_park_factors_average_one():
    pf = park_factors(2026)
    assert abs(np.mean(list(pf.values())) - 1) < 1e-9
    assert pf["f"] == max(pf.values())              # 에스콘필드가 가장 타자 친화적
    off, _, _ = neutral_ratings(2026)
    assert off["h"] > off["f"] > 0                  # 소프트뱅크, 닛폰햄 순으로 공격이 강했다


def test_losing_the_best_player_hurts():
    base = summary(run(n=3000)[2])
    for name in ("레이예스", "기타야마"):
        assert summary(run(n=3000, force={name: "out"})[2])["wins"] < base["wins"] - 1


def test_matches_published_result():
    published = json.loads((ROOT / "results/season.json").read_text(encoding="utf-8"))["fighters"]
    now = summary(run(n=10000)[2])
    assert abs(now["wins"] - published["wins"]) < 0.5
    assert abs(now["top3"] - published["top3"]) < 2.5
