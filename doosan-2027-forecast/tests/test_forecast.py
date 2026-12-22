import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from forecast.league import neutral_ratings, park_factors  # noqa: E402
from forecast.season import RELIEVERS, STARTERS, run, starts, summary  # noqa: E402


def test_every_season_is_complete():
    _, W, R, o = run(n=200)
    assert (np.sort(R, axis=0) == np.arange(1, 11)[:, None]).all()
    assert (W.sum(0) <= 720).all() and (W.sum(0) > 650).all()
    assert (o["W"] + o["D"] <= 144).all()


def test_starts_are_capped():
    rng = np.random.default_rng(0)
    for p in STARTERS.itertuples():
        assert starts(p.name, p.starts, rng, 5000).max() <= 30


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


def test_bullpen_covers_the_season():
    assert abs(RELIEVERS.ip.sum() - 592) < 1
