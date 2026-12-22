"""선수별 예상치: 최근 3년 메이저 기록 + 마이너 기록 + 평균 회귀 + 나이. 100이 리그 평균.

타자 v = wRC+와 xwRC+(xwOBA를 wRC+ 눈금으로 바꾼 값)의 가중 평균. 높을수록 좋다.
투수 v = xERA와 FIP를 리그 평균자책점으로 나눈 값의 가중 평균. 낮을수록 좋다.
계수는 fit.py가 2018~2026년 기록으로 구해 data/params.json에 넣는다.
"""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
PARAMS = DATA / "params.json"
SPEC = {  # 기록 파일, 마이너 파일, 기회(타석/이닝), 결과 지표, 추적 지표, 마이너 지표
    "bat": ("hitters_history.csv", "minors_hitters.csv", "pa", "wrc", "xwrc", "mw"),
    "pit": ("pitchers_history.csv", "minors_pitchers.csv", "ip", "fm", "xm", "fm"),
}
TARGET = {"bat": "wrc", "pit": "em"}      # 맞히려는 값: 이듬해 wRC+, 이듬해 평균자책점(ERA-)
CLIP = {"bat": (-100, 300), "pit": (0, 300)}


@lru_cache
def history(side):
    d = pd.read_csv(DATA / SPEC[side][0])
    if side == "pit":
        d["ip"] = d.outs / 3
    return d


@lru_cache
def minors(side):
    return pd.read_csv(DATA / SPEC[side][1])


def params():
    return json.loads(PARAMS.read_text(encoding="utf-8"))


def features(side, ids, season):
    """season에 대한 예상에 쓰는 직전 3년 기록. 행은 ids 순서."""
    _, _, n, v, x, mv = SPEC[side]
    h, m, out = history(side), minors(side), pd.DataFrame(index=pd.Index(ids, name="id"))
    for k in (1, 2, 3):
        a = h[h.season == season - k].set_index("id").reindex(out.index)
        out[f"n{k}"] = a[n].fillna(0)
        out[f"v{k}"], out[f"x{k}"] = (a[c].fillna(100).clip(*CLIP[side]) for c in (v, x))
        if side == "pit":
            out[f"e{k}"] = a.em.fillna(100).clip(0, 300)
        for level in (11, 12):            # 11 = 트리플에이, 12 = 더블에이
            b = m[(m.season == season - k) & (m.level == level)].set_index("id").reindex(out.index)
            out[f"m{level}_{k}"] = b[n].fillna(0)
            out[f"mv{level}_{k}"] = b[mv].fillna(100).clip(*CLIP[side])
    return out


def predict(side, f, age, p):
    """p: y2, y3(지난 해의 비중), track(추적 지표의 몫), aaa/aa(마이너의 비중과 보정),
    prior(섞는 평균의 양), mean/thin/tau(섞는 평균), young/mid/old(나이)."""
    year = (1.0, p["y2"], p["y3"])
    num = n = minor = 0.0
    for k, w in zip((1, 2, 3), year):
        val = (1 - p["track"]) * f[f"v{k}"] + p["track"] * f[f"x{k}"]
        num = num + w * f[f"n{k}"] * val
        n = n + w * f[f"n{k}"]
        for level, name in ((11, "aaa"), (12, "aa")):
            q = w * p[name] * f[f"m{level}_{k}"]
            num = num + q * (f[f"mv{level}_{k}"] + p[name + "_shift"])
            minor = minor + q
    target = p["mean"] + p["thin"] * np.exp(-n / p["tau"])
    base = (num + p["prior"] * target) / (n + minor + p["prior"])
    curve = p["young"] * np.clip(26 - age, 0, 6) + p["mid"] * np.clip(age - 26, 0, 6) + p["old"] * np.clip(age - 32, 0, 10)
    return base + curve, n + minor


def project(side, ids, born, season):
    """예상치와 근거의 양(가중 타석·이닝)."""
    p = params()[side]
    f = features(side, list(ids), season)
    v, n = predict(side, f, season + .5 - np.asarray(born, float), p)
    return v.to_numpy(float), n.to_numpy(float)


def per_pa_runs(ids, season, stat):
    """수비(fld)·주루(bsr) 득점을 600타석당으로. 기록이 적을수록 0으로 당긴다."""
    p = params()["glove" if stat == "fld" else "legs"]
    h, num, n = history("bat"), 0.0, 0.0
    for k, w in ((1, 1.0), (2, p["y2"]), (3, p["y3"])):
        a = h[h.season == season - k].set_index("id").reindex(ids)
        num, n = num + w * a[stat].fillna(0).to_numpy(float), n + w * a.pa.fillna(0).to_numpy(float)
    return 600 * num / (n + p["prior"])


def opportunity(side, ids, born, season, role=None):
    """명단만 보고 짐작한 출전량(다른 29개 팀과 과거 점검에 쓴다). bat: 타석, sp: 선발 등판, rp: 구원 이닝."""
    p, f = params()["chance"][role or side], features(side, list(ids), season)
    age = season + .5 - np.asarray(born, float)
    if side == "bat":
        cols = [f.n1, f.n2, f.n3, f.m11_1]
    else:
        h = history("pit")
        cols = []
        for k in (1, 2, 3):
            a = h[h.season == season - k].set_index("id").reindex(f.index)
            relief = a.ip * (1 - (a.gs / a.g) ** .5)          # 선발·구원 이닝을 등판 구성으로 어림
            cols.append((a.gs if role == "sp" else relief).fillna(0))
        m = minors("pit")
        a = m[(m.season == season - 1) & (m.level == 11)].set_index("id").reindex(f.index)
        cols.append((a.gs if role == "sp" else a.g - a.gs).fillna(0))
    v, _ = project(side, ids, born, season)
    X = np.column_stack([*cols, v - 100, np.clip(age - 30, 0, 12), np.ones(len(f))])
    return np.clip(X @ np.array(p), 0, None)
