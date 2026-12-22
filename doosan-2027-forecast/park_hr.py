"""새 구장 홈런 배수 추정: 메이저리그 타구를 KBO 담장에 대입한다.

원자료(Statcast)는 저장소에 넣지 않았다. Baseball Savant에서 받은 투구 CSV 여러 개를 넘기면 된다.
    python park_hr.py savant_2024.csv savant_2025.csv ...
필요한 열: type, launch_speed, launch_angle, hit_distance_sc, hc_x, hc_y
칼럼의 값은 2024~2026년 타구 371,977개로 구했다(results/park_hr_grid.csv).
"""
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

ANGLES = [-45, -22.5, 0, 22.5, 45]
JAMSIL = ([100, 120, 125, 120, 100], 2.6)
JAMSIL_HR_2026 = 25.5      # 2026년 잠실, 인플레이 타구 1000개당 홈런


def load(paths):
    cols = ["type", "launch_speed", "launch_angle", "hit_distance_sc", "hc_x", "hc_y"]
    d = pd.concat([pd.read_csv(p, usecols=cols) for p in paths])
    return d[(d.type == "X")].dropna()


def new_park(alley_fraction, wall):
    alley = 95 + (124 - 95) * alley_fraction
    return [95, alley, 124, alley, 95], wall


def home_runs(d, park, scale):
    """타구 1000개당 홈런. scale은 메이저리그 비거리를 KBO에 맞추는 배수."""
    fence, wall = park
    th = np.degrees(np.arctan2(d.hc_x - 125.42, 198.27 - d.hc_y)).values
    ok = d.launch_angle.between(10, 60, inclusive="neither").values & (d.hit_distance_sc > 200).values & (np.abs(th) <= 46)
    la, dist, th = d.launch_angle.values[ok], d.hit_distance_sc.values[ok] * .3048, np.clip(th[ok], -45, 45)
    descent = np.radians(np.minimum(80, 1.45 * la + 3))          # 발사각으로 어림한 낙하각
    clears = dist * scale - wall / np.tan(descent) > CubicSpline(ANGLES, fence)(th)
    return clears.sum() / len(d) * 1000


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    d = load(sys.argv[1:])
    s = brentq(lambda k: home_runs(d, JAMSIL, k) - JAMSIL_HR_2026, .85, 1.1)
    base = home_runs(d, JAMSIL, s)
    print("alley_m,wall_m,hr_multiplier")
    for f, m in ((.6, 112), (.7, 115), (.78, 118)):
        for wall in (2.6, 4, 6):
            print(f"{m},{wall},{home_runs(d, new_park(f, wall), s) / base:.2f}")
