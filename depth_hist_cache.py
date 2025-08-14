# depth_hist_cache.py
# Uniform depth-2/3 histograms for 31 (Scat) with persistent on-disk caching.
# - 5 routes per state: 4× upcard (specific initial drop), 1× downcard.
# - Uniform branching (all 4 discards) or pruned top-K per node.
# - Time limit per query; results cached in SQLite (compressed JSON).
# - Integer-encoded cards for speed; O(1) scoring/trips.

from __future__ import annotations
import sqlite3, json, zlib, os, sys, time, math, random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Iterable, Optional

# =========================
# Card encoding: 0..51
# suit = c // 13 in [0..3]  (0=♥,1=♦,2=♣,3=♠)
# rank = c % 13 in [0..12]  (0=2 ... 8=10, 9=J, 10=Q, 11=K, 12=A)
# =========================

SUIT_CHARS = ['♥','♦','♣','♠']
RANK_STR = ['2','3','4','5','6','7','8','9','10','J','Q','K','A']
VALS = [2,3,4,5,6,7,8,9,10,10,10,10,11]  # 2..A

def suit(c:int)->int: return c//13
def rank(c:int)->int: return c%13
def value(c:int)->int: return VALS[rank(c)]

def card_str(c:int)->str:
    return f"{RANK_STR[rank(c)]}{SUIT_CHARS[suit(c)]}"

def parse_card(tok:str)->int:
    tok = tok.strip().lower()
    s = tok[-1]
    rtxt = tok[:-1]
    if rtxt in ('t','10'): r = 8
    else:
        mapr = {'2':0,'3':1,'4':2,'5':3,'6':4,'7':5,'8':6,'9':7,'j':9,'q':10,'k':11,'a':12}
        r = mapr[rtxt]
    maps = {'h':0,'d':1,'c':2,'s':3, '♥':0,'♦':1,'♣':2,'♠':3}
    return 13*maps[s] + r

DECK = list(range(52))

# ============== scoring for 3-card hand ==============

def score3(a:int,b:int,c:int)->int:
    ra, rb, rc = rank(a), rank(b), rank(c)
    # trips = 30
    if ra==rb==rc: return 30
    totals = [0,0,0,0]
    totals[suit(a)] += value(a)
    totals[suit(b)] += value(b)
    totals[suit(c)] += value(c)
    return max(totals)

# ============== best drop for 4-card hand (points) ==============

def best_drop_points(h4:Tuple[int,int,int,int])->Tuple[int,int]:
    # returns (best_points, drop_card_int)
    a,b,c,d = h4
    candidates = [(score3(b,c,d), a),
                  (score3(a,c,d), b),
                  (score3(a,b,d), c),
                  (score3(a,b,c), d)]
    # Drop the one that yields max points; tie-break by dropping lowest-value, then lower rank
    candidates.sort(key=lambda t: (t[0], value(t[1]), rank(t[1])), reverse=True)
    return candidates[0]

def all_drops_points(h4:Tuple[int,int,int,int])->List[Tuple[int,int]]:
    a,b,c,d = h4
    return [(score3(b,c,d), a),
            (score3(a,c,d), b),
            (score3(a,b,d), c),
            (score3(a,b,c), d)]

# ============== state canonicalization (suit relabeling) ==============
# map suits (0..3) to canonical S0..S3 by:
#   - sum of values in hero hand (+ upcard) desc
#   - tie-break by sorted rank tuples desc
# This collapses suit-symmetric states in cache.

def canonicalize(hand3:Tuple[int,int,int], up:int)->Tuple[Tuple[int,int,int],int,Tuple[int,int,int,int]]:
    cards = list(hand3) + [up]
    # compute per-suit features
    agg = []
    for s in range(4):
        vals = [value(c) for c in cards if suit(c)==s]
        rs = sorted([rank(c) for c in cards if suit(c)==s], reverse=True)
        agg.append((s, sum(vals), tuple(rs)))
    agg.sort(key=lambda x: (x[1], x[2]), reverse=True)
    smap = {agg[i][0]: i for i in range(4)}  # old suit -> canonical suit index
    def remap(c:int)->int:
        return 13*smap[suit(c)] + rank(c)
    h = tuple(sorted([remap(c) for c in hand3]))
    u = remap(up)
    # also provide the suit map as a tuple for info (old->new)
    smapt = tuple(smap[s] for s in range(4))
    return h,u,smapt

# ============== SQLite cache ==============

DB_PATH = os.path.join(os.path.dirname(__file__) if "__file__" in globals() else ".", "depth_hist_cache.sqlite")

def _ensure_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
    CREATE TABLE IF NOT EXISTS hist (
        key TEXT PRIMARY KEY,
        data BLOB
    )""")
    con.commit()
    return con

def cache_key(hand3, up, route_kind, depth, policy, topk, initial_drop=None):
    h, u, smap = canonicalize(hand3, up)
    if route_kind == "down":
        route = "down"
    else:
        # initial_drop is required for up routes
        assert initial_drop is not None
        # remap drop via smap
        remapped = 13*smap[suit(initial_drop)] + rank(initial_drop)
        route = f"up_drop:{card_str(remapped)}"
    return json.dumps({
        "h": h, "u": u, "route": route, "depth": depth, "policy": policy, "topk": topk
    }, separators=(",",":"))


def cache_get(key:str)->Optional[Dict]:
    con = _ensure_db()
    cur = con.execute("SELECT data FROM hist WHERE key=?", (key,))
    row = cur.fetchone()
    con.close()
    if not row: return None
    try:
        return json.loads(zlib.decompress(row[0]).decode("utf-8"))
    except Exception:
        return None

def cache_put(key:str, obj:Dict):
    blob = zlib.compress(json.dumps(obj, separators=(",",":")).encode("utf-8"))
    con = _ensure_db()
    con.execute("INSERT OR REPLACE INTO hist(key,data) VALUES(?,?)", (key, blob))
    con.commit()
    con.close()

# ============== progress line ==============

def progress(tag:str, done:int, total:int, start:float, every:float=0.25, last:[float]=[0.0]):
    now = time.time()
    if last[0]==0.0 or now - last[0] >= every:
        elapsed = now - start
        msg = f"\r[{tag}] {done}/{total} steps  elapsed {elapsed:5.1f}s"
        sys.stdout.write(msg); sys.stdout.flush()
        last[0] = now

# ============== enumeration core (depth 2/3) ==============

def unseen(start_known:set[int])->List[int]:
    return [c for c in DECK if c not in start_known]

def add_hist(hist:Dict[int,int], pts:int, w:int=1):
    hist[pts] = hist.get(pts, 0) + w

def enumerate_upcard_route(hand3:Tuple[int,int,int], up:int, initial_drop:int,
                           depth:int=2, policy:str="uniform", topk:Optional[int]=None,
                           time_limit:float=15.0, tag:str="upcard")->Dict[int,int]:
    """
    Uniform/pruned enumeration for 'take upcard then drop INITIAL_DROP' route.
    depth = 2 or 3.
    policy:
      - "uniform": branch across all 4 discards at later nodes (depth>=1)
      - "greedy": choose argmax points (ignores topk)
      - "topk": branch across top-K discards by points (K=topk)
    """
    start = time.time()
    hist: Dict[int,int] = {}
    # apply initial action
    h4 = tuple(sorted(hand3 + (up,)))
    # enforce chosen initial drop (even if not point-max)
    kept = tuple(sorted([c for c in h4 if c != initial_drop]))
    known0 = set(kept) | {up, initial_drop}
    # Depth-1 loop
    d1_list = unseen(known0)
    total_steps = len(d1_list)
    for i,d1 in enumerate(d1_list, 1):
        if time.time() - start > time_limit: break
        h4_1 = tuple(sorted(kept + (d1,)))
        opts1 = all_drops_points(h4_1)
        if policy == "greedy":
            choices1 = [max(opts1, key=lambda t:t[0])]
        elif policy == "topk" and topk:
            choices1 = sorted(opts1, key=lambda t:t[0], reverse=True)[:topk]
        else:
            choices1 = opts1  # uniform
        for pts1, drop1 in choices1:
            kept1 = tuple(sorted([c for c in h4_1 if c != drop1]))
            known1 = set(kept1) | {up, initial_drop, d1, drop1}
            if depth == 1:
                add_hist(hist, score3(*kept1))
                continue
            # Depth-2
            d2_list = unseen(known1)
            for d2 in d2_list:
                h4_2 = tuple(sorted(kept1 + (d2,)))
                opts2 = all_drops_points(h4_2)
                if policy == "greedy":
                    choices2 = [max(opts2, key=lambda t:t[0])]
                elif policy == "topk" and topk:
                    choices2 = sorted(opts2, key=lambda t:t[0], reverse=True)[:topk]
                else:
                    choices2 = opts2
                if depth == 2:
                    for pts2, drop2 in choices2:
                        kept2 = tuple(sorted([c for c in h4_2 if c != drop2]))
                        add_hist(hist, score3(*kept2))
                else:
                    # Depth-3
                    known2_base = set(h4_2)
                    for pts2, drop2 in choices2:
                        kept2 = tuple(sorted([c for c in h4_2 if c != drop2]))
                        known2 = set(kept2) | {up, initial_drop, d1, drop1, d2, drop2}
                        d3_list = unseen(known2)
                        for d3 in d3_list:
                            if time.time() - start > time_limit: break
                            h4_3 = tuple(sorted(kept2 + (d3,)))
                            opts3 = all_drops_points(h4_3)
                            if policy == "greedy":
                                choices3 = [max(opts3, key=lambda t:t[0])]
                            elif policy == "topk" and topk:
                                choices3 = sorted(opts3, key=lambda t:t[0], reverse=True)[:topk]
                            else:
                                choices3 = opts3
                            for pts3, drop3 in choices3:
                                kept3 = tuple(sorted([c for c in h4_3 if c != drop3]))
                                add_hist(hist, score3(*kept3))
        if (i & 7) == 0: progress(tag, i, total_steps, start)
    progress(tag, min(i, total_steps), total_steps, start); sys.stdout.write("\n"); sys.stdout.flush()
    return dict(sorted(hist.items()))

def enumerate_downcard_route(hand3:Tuple[int,int,int], up:int,
                             depth:int=2, policy:str="uniform", topk:Optional[int]=None,
                             time_limit:float=15.0, tag:str="downcard")->Dict[int,int]:
    start = time.time()
    hist: Dict[int,int] = {}
    known_start = set(hand3) | {up}
    d0_list = unseen(known_start)  # first draw
    total_steps = len(d0_list)
    for i,d0 in enumerate(d0_list, 1):
        if time.time() - start > time_limit: break
        h4_0 = tuple(sorted(hand3 + (d0,)))
        opts0 = all_drops_points(h4_0)
        if policy == "greedy":
            choices0 = [max(opts0, key=lambda t:t[0])]
        elif policy == "topk" and topk:
            choices0 = sorted(opts0, key=lambda t:t[0], reverse=True)[:topk]
        else:
            choices0 = opts0
        for pts0, drop0 in choices0:
            kept0 = tuple(sorted([c for c in h4_0 if c != drop0]))
            known0 = set(kept0) | {up, d0, drop0}
            if depth == 1:
                add_hist(hist, score3(*kept0)); continue
            d1_list = unseen(known0)
            for d1 in d1_list:
                h4_1 = tuple(sorted(kept0 + (d1,)))
                opts1 = all_drops_points(h4_1)
                if policy == "greedy":
                    choices1 = [max(opts1, key=lambda t:t[0])]
                elif policy == "topk" and topk:
                    choices1 = sorted(opts1, key=lambda t:t[0], reverse=True)[:topk]
                else:
                    choices1 = opts1
                if depth == 2:
                    for pts1, drop1 in choices1:
                        kept1 = tuple(sorted([c for c in h4_1 if c != drop1]))
                        add_hist(hist, score3(*kept1))
                else:
                    for pts1, drop1 in choices1:
                        kept1 = tuple(sorted([c for c in h4_1 if c != drop1]))
                        known1 = set(kept1) | {up, d0, drop0, d1, drop1}
                        d2_list = unseen(known1)
                        for d2 in d2_list:
                            if time.time() - start > time_limit: break
                            h4_2 = tuple(sorted(kept1 + (d2,)))
                            opts2 = all_drops_points(h4_2)
                            if policy == "greedy":
                                choices2 = [max(opts2, key=lambda t:t[0])]
                            elif policy == "topk" and topk:
                                choices2 = sorted(opts2, key=lambda t:t[0], reverse=True)[:topk]
                            else:
                                choices2 = opts2
                            for pts2, drop2 in choices2:
                                kept2 = tuple(sorted([c for c in h4_2 if c != drop2]))
                                add_hist(hist, score3(*kept2))
        if (i & 7) == 0: progress(tag, i, total_steps, start)
    progress(tag, min(i, total_steps), total_steps, start); sys.stdout.write("\n"); sys.stdout.flush()
    return dict(sorted(hist.items()))

# ============== high-level: compute-and-cache for 5 routes ==============

def histograms_for_state(hand3:List[int], up:int, depth:int=2, policy:str="uniform",
                         topk:Optional[int]=None, time_limit:float=15.0)->Dict[str,Dict[int,int]]:
    """
    Returns dict with 5 histograms:
      - 'downcard'
      - 'up_drop:<cardstr>' for each possible initial drop (4 of them)
    Uses suit-canonical cache keys; each route cached separately.
    """
    h3 = tuple(sorted(hand3))
    # compute 4 initial drop choices for upcard route in current suit-labels
    h4 = tuple(sorted(h3 + (up,)))
    init_options = all_drops_points(h4)
    init_drops = [drop for pts, drop in init_options]  # keep all 4, even if "bad" now

    out: Dict[str,Dict[int,int]] = {}

    # Downcard route
    k_down = cache_key(h3, up, "down", depth, policy, topk)
    cached = cache_get(k_down)
    if cached: out["downcard"] = {int(k):int(v) for k,v in cached.items()}
    else:
        dist_down = enumerate_downcard_route(h3, up, depth, policy, topk, time_limit, tag="downcard")
        out["downcard"] = dist_down
        cache_put(k_down, dist_down)

    # Upcard routes (one per specific initial drop)
    for d in init_drops:
        tag = f"up:{card_str(d)}"
        route = f"up_drop:{card_str(d)}"
        k = cache_key(h3, up, "up", depth, policy, topk, initial_drop=d)
        cached = cache_get(k)
        if cached:
            out[route] = {int(k2):int(v2) for k2,v2 in cached.items()}
        else:
            dist = enumerate_upcard_route(h3, up, d, depth, policy, topk, time_limit, tag=tag)
            out[route] = dist
            cache_put(k, dist)
    return out

# ===================== CLI demo =====================

def demo():
    # Example:
    #   hand = ["2h","3s","4h"], up = "Td"
    hand = ["2h","3s","4h"]
    up = "Td"
    h3 = [parse_card(x) for x in hand]
    u = parse_card(up)

    # Choose settings:
    depth = 3            # 2 or 3
    policy = "uniform"   # "uniform" | "greedy" | "topk"
    topk = None          # e.g., 2 if policy == "topk"
    time_limit = 15.0    # seconds per route

    print(f"State: hand={[card_str(c) for c in h3]}, up={card_str(u)} | depth={depth}, policy={policy}, topk={topk}")
    res = histograms_for_state(h3, u, depth=depth, policy=policy, topk=topk, time_limit=time_limit)

    # Pretty print summaries
    def summarize(name:str, dist:Dict[int,int]):
        total = sum(dist.values())
        items = sorted(dist.items())
        mean = sum(p*c for p,c in items)/total if total else 0.0
        # build CDF to get 25/50/75
        expanded = []
        for p,c in items:
            expanded.extend([p]*c)
        def pct(q):
            if not expanded: return 0
            k = int(q*(len(expanded)-1))
            return expanded[k]
        p25, p50, p75 = pct(0.25), pct(0.50), pct(0.75)
        print(f"- {name:16s} total={total:,}  mean={mean:.2f}  p25/p50/p75={p25}/{p50}/{p75}")

    for k,dist in res.items():
        summarize(k, dist)

if __name__ == "__main__":
    # Ensure DB exists
    _ensure_db()
    demo()
