# server.py (updated survival + knock summary)
from __future__ import annotations
from typing import Dict, List, Optional
from fastapi import FastAPI, Query
from pydantic import BaseModel
import uvicorn
import os
import json
import math
import pandas as pd

import depth_hist_cache as dhc  # your existing enumerator/cache


# ----------------- Load opponent baselines from point_progression.csv -----------------
# Expect columns: n_players, round, player, points (integers)
# We build, for each (n_players, round), an empirical opponent CDF: p_lt(s) = P(score < s)

BASELINE = None
BASELINE_PATH = os.getenv("SURVIVAL_CSV", "point_progression.csv")

_opponent_p_lt: Dict[tuple, Dict[int, float]] = {}   # key: (n_players, round) -> {points -> p_lt(points)}
_points_sorted: Dict[tuple, List[int]] = {}          # keep sorted support per (n_players, round)

def _build_opponent_tables():
    global BASELINE, _opponent_p_lt, _points_sorted
    if not os.path.exists(BASELINE_PATH):
        print(f"[server] Baseline not found at {BASELINE_PATH}; survival will be null.")
        return
    try:
        df = pd.read_csv(BASELINE_PATH)
        # coerce types
        for c in ["n_players","round","player","points"]:
            df[c] = df[c].astype(int)
        # build per (n_players, round) empirical counts (we treat all players as “opponents” i.i.d.)
        for (np, rd), grp in df.groupby(["n_players","round"]):
            counts = grp["points"].value_counts().sort_index()
            total = counts.sum()
            if total == 0:
                continue
            # cumulative strictly-less cdf
            running = 0
            p_lt_map = {}
            xs = []
            for pts, cnt in counts.items():
                xs.append(int(pts))
                p_lt_map[int(pts)] = running / total
                running += cnt
            _opponent_p_lt[(int(np), int(rd))] = p_lt_map
            _points_sorted[(int(np), int(rd))] = xs
        BASELINE = df
        print(f"[server] Loaded baseline table: {len(df):,} rows from {BASELINE_PATH}")
    except Exception as e:
        print(f"[server] Failed to load baseline from {BASELINE_PATH}: {e}")

def _p_lt(np: int, rd: int, s: int) -> Optional[float]:
    """Return P(opponent_score < s) for given (n_players, round) from empirical baseline."""
    key = (np, rd)
    table = _opponent_p_lt.get(key)
    if not table:
        return None
    # For scores below min support: p_lt = 0
    xs = _points_sorted[key]
    if not xs:
        return None
    if s <= xs[0]:
        return 0.0
    # For s exactly at a support point, we want strictly-less mass
    if s in table:
        return table[s]
    # For s between support points, use left neighbor (still strictly-less)
    # Find max x < s
    # Since xs is sorted, traverse from right (fast enough for tiny support)
    prev = xs[0]
    for x in xs:
        if x >= s:
            return table.get(prev, 0.0)
        prev = x
    # s above max support: everyone is < s
    last = xs[-1]
    # strictly-less than s includes entire mass
    return 1.0

def survival_not_last(np: int, rd: int, s: int) -> Optional[float]:
    """1 - P(all opponents >= s) = 1 - (1 - p_lt(s))^(n-1)."""
    m = np - 1
    if m <= 0:
        return 1.0
    p = _p_lt(np, rd, s)
    if p is None:
        return None
    return 1.0 - (1.0 - p) ** m

def expected_survival_from_hist_not_last(hist: Dict[int, int], np: int, rd: int) -> Optional[float]:
    denom = sum(hist.values())
    if denom == 0:
        return None
    acc = 0.0
    used = False
    for pts, cnt in hist.items():
        w = cnt / denom
        if int(pts) == 31:
            acc += 1.0 * w              # terminal auto-win
            used = True
        else:
            s = survival_not_last(np, rd, int(pts))
            if s is not None:
                acc += s * w
                used = True
    return acc if used else None


# ----------------- API models -----------------

class RouteSummary(BaseModel):
    route: str
    total: int
    mean: float
    p25: int
    p50: int
    p75: int
    survival: Optional[float] = None
    survival_change: Optional[float] = None  # vs current hand at current round

class HistResponse(BaseModel):
    state: dict
    depth: int
    policy: str
    routes: Dict[str, Dict[int, int]]
    summaries: List[RouteSummary]

# ----------------- helpers -----------------

def _expand_percentiles(dist: Dict[int, int]):
    total = sum(dist.values())
    if total == 0:
        return 0, 0, 0, 0.0
    items = sorted(dist.items())
    seq = []
    for pts, n in items:
        seq.extend([int(pts)] * int(n))
    n = len(seq)
    def q(p):
        if n == 0: return 0
        idx = int(p * (n - 1))
        return int(seq[idx])
    mean = float(sum(seq)) / n if n else 0.0
    return q(0.25), q(0.50), q(0.75), mean

def _parse_hand(hand: str) -> List[int]:
    toks = [t for t in hand.replace(" ", "").split(",") if t]
    if len(toks) != 3:
        raise ValueError("hand must have exactly 3 cards like 'Kh,8s,4d'")
    return [dhc.parse_card(t) for t in toks]

# ----------------- FastAPI -----------------

app = FastAPI(title="31 Depth Histograms API", version="0.2.0")
from fastapi.staticfiles import StaticFiles
app.mount("/static", StaticFiles(directory="static"), name="static")
@app.on_event("startup")
def _boot():
    dhc._ensure_db()
    _build_opponent_tables()

@app.get("/api/hist", response_model=HistResponse)
def api_hist(
    
    hand: str = Query(..., description="e.g. Kh,8s,4d"),
    up: str = Query(..., description="e.g. 9d"),
    depth: int = Query(2, ge=1, le=3),
    policy: str = Query("uniform", pattern="^(uniform|greedy|topk)$"),
    topk: Optional[int] = Query(None, ge=1, le=4),
    time_limit: float = Query(12.0, ge=1.0, le=30.0),
    n_players: int = Query(4, ge=2, le=9),
    round_ix: int = Query(1, ge=0, le=20),
):
    """
    Returns 5 histograms (4× upcard initial drops + 1× downcard) and summary stats.
    Survival = probability you are NOT last-or-tied-lowest at the horizon round (round_ix + depth).
    Also includes a 'knock' summary: survival at round_ix+1 using current hand score.
    """
    hand3 = _parse_hand(hand)
    upcard = dhc.parse_card(up)

    # Core histograms for the 5 routes at requested depth/policy
    routes = dhc.histograms_for_state(
        hand3, upcard, depth=depth, policy=policy,
        topk=topk, time_limit=time_limit
    )

    # current hand score at current round (for survival baseline and knock)
    cur_points = dhc.score3(hand3[0], hand3[1], hand3[2])

    # Summaries for each route @ horizon (round_ix + depth)
    horizon = round_ix + depth
    summaries: List[RouteSummary] = []
    # baseline survival at current round for delta
    cur_surv_now = survival_not_last(n_players, round_ix, cur_points)

    for name, dist in routes.items():
        p25, p50, p75, mean = _expand_percentiles(dist)
        surv = expected_survival_from_hist_not_last(dist, n_players, horizon)
        delta = None
        if surv is not None and cur_surv_now is not None:
            delta = surv - cur_surv_now
        summaries.append(RouteSummary(
            route=name, total=sum(dist.values()),
            mean=round(mean, 3), p25=p25, p50=p50, p75=p75,
            survival=(None if surv is None else round(surv, 6)),
            survival_change=(None if delta is None else round(delta, 6)),
        ))

    # Add a 'knock' summary (if you were to knock now): evaluate survival at round_ix+1 with current score
    knock_surv = survival_not_last(n_players, round_ix + 1, cur_points)
    if knock_surv is not None:
        summaries.append(RouteSummary(
            route="knock",
            total=1,  # dummy
            mean=float(cur_points), p25=cur_points, p50=cur_points, p75=cur_points,
            survival=round(knock_surv, 6),
            survival_change=(None if cur_surv_now is None else round(knock_surv - cur_surv_now, 6)),
        ))

    return HistResponse(
        state={
            "hand": [dhc.card_str(c) for c in hand3],
            "up": dhc.card_str(upcard),
            "n_players": n_players,
            "round": round_ix,
        },
        depth=depth,
        policy=policy,
        routes=routes,
        summaries=summaries
    )

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)


# ----------------- UI at site root (replaces the old nginx rewrites for 31.ptaylor.online) -----------------
# ui.html references ui.css, ui.js and "Playing Cards/..." relative to "/", so serve:
#   /            -> static/ui.html
#   /<anything>  -> static/<anything>   (fallback mount; /api/* and /static/* above take precedence)
from fastapi.responses import FileResponse

@app.get("/", include_in_schema=False)
def _ui_root():
    return FileResponse("static/ui.html")

app.mount("/", StaticFiles(directory="static"), name="static-root")
