# advisor_survival.py
# Empirical, no-rollout advisor for 31 (Scat) that optimizes SURVIVAL
# (probability of NOT finishing last). Uses your simulated history CSV.
#
# Usage:
#   python advisor_survival.py
# Or import:
#   from advisor_survival import SurvivalAdvisor
#   adv = SurvivalAdvisor("point_progression.csv")
#   res = adv.advise(hand=["Ah","Qs","9h"], upcard="Td", n_players=4, round_num=3)

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import pandas as pd
import numpy as np
import collections

# ---------------- Cards ----------------

SUITS = ['♥','♦','♣','♠']
RANKS = ['2','3','4','5','6','7','8','9','10','J','Q','K','A']
VALUES = {'A':11,'K':10,'Q':10,'J':10,'10':10,'9':9,'8':8,'7':7,'6':6,'5':5,'4':4,'3':3,'2':2}

@dataclass(frozen=True)
class Card:
    suit: str
    rank: str
    def __repr__(self): return f"{self.rank}{self.suit}"
    @property
    def value(self): return VALUES[self.rank]

def parse_card(s: str) -> Card:
    s = s.strip().lower()
    suit_map = {"h":"♥","d":"♦","c":"♣","s":"♠","♥":"♥","♦":"♦","♣":"♣","♠":"♠"}
    if s[:-1] in ("10","t"): rank = "10"
    else: rank = s[:-1].upper()
    suit = suit_map[s[-1]]
    if rank not in RANKS: raise ValueError(f"Bad rank: {rank}")
    return Card(suit, rank)

def full_deck() -> List[Card]:
    return [Card(s, r) for s in SUITS for r in RANKS]

# ---------------- Scoring ----------------
# Trips (any suit) = 30; otherwise score = max suit sum with A=11, faces=10

def score_hand(hand: List[Card]) -> int:
    assert len(hand) == 3
    if hand[0].rank == hand[1].rank == hand[2].rank:
        return 30
    totals = collections.defaultdict(int)
    for c in hand:
        totals[c.suit] += c.value
    return max(totals.values())

# choose the discard that maximizes points (simple & consistent)
def best_drop_by_points(hand4: List[Card]) -> Tuple[int, Card]:
    best = -1
    best_drop = None
    for drop in sorted(hand4, key=lambda c: (c.value, RANKS.index(c.rank))):
        keep = [c for c in hand4 if c is not drop]
        s = score_hand(keep)
        if s > best:
            best = s
            best_drop = drop
    return best, best_drop

# ---------------- CSV → game ids & last-place labels ----------------

# REPLACE the whole _assign_game_ids body with this version
def _assign_game_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["row_id"] = np.arange(len(df))
    df = df.sort_values(["n_players", "row_id"]).reset_index(drop=True)

    # A new game begins when (round==0 and player==1)
    df["is_new_game"] = ((df["round"] == 0) & (df["player"] == 1)).astype(int)

    # game_local: cumulative count of new-game markers within each n_players bucket
    df["game_local"] = df.groupby("n_players")["is_new_game"].cumsum()
    # (optional) drop rows before the first marker, if any existed
    df = df[df["game_local"] > 0].reset_index(drop=True)

    df["game_id"] = df["n_players"].astype(str) + "-" + df["game_local"].astype(int).astype(str)
    return df


def _label_last_place(df: pd.DataFrame) -> pd.DataFrame:
    # Find final round per game
    last_round = (df.groupby(["n_players","game_id"])["round"]
                    .max().rename("last_round").reset_index())
    fin = df.merge(last_round, on=["n_players","game_id"])
    fin = fin[fin["round"] == fin["last_round"]].copy()

    # Min points (last place) per game; ties count as last
    minpts = (fin.groupby(["n_players","game_id"])["points"]
              .min().rename("min_points").reset_index())
    fin = fin.merge(minpts, on=["n_players","game_id"])
    fin["is_last"] = (fin["points"] == fin["min_points"]).astype(int)
    fin = fin[["n_players","game_id","player","is_last"]]

    # Join last-place flags back to all snapshots
    df2 = df.merge(fin, on=["n_players","game_id","player"], how="left")
    df2["is_last"] = df2["is_last"].fillna(0).astype(int)
    return df2

def _build_survival_table(df: pd.DataFrame, round_max: int = 8) -> pd.DataFrame:
    # limit to early rounds as requested
    df = df[df["round"] <= round_max].copy()
    # For each (n_players, round, points): P(lose) = mean(is_last at game end)
    lose = (df.groupby(["n_players","round","points"])["is_last"]
              .mean()
              .rename("p_lose")
              .reset_index())
    # Survival = 1 - P(lose)
    lose["survival"] = 1.0 - lose["p_lose"]
    return lose  # columns: n_players, round, points, p_lose, survival

# ---------------- Advisor ----------------

class SurvivalAdvisor:
    def __init__(self, csv_path: str, round_max: int = 8):
        df = pd.read_csv(csv_path)
        req = {"n_players","round","player","points"}
        if not req.issubset(df.columns):
            raise ValueError(f"CSV must contain columns: {req}")
        df = _assign_game_ids(df)
        df = _label_last_place(df)
        self.round_max = round_max
        surv = _build_survival_table(df, round_max=round_max)
        # quick lookup: (n, round, points) -> survival
        self.lookup: Dict[Tuple[int,int,int], float] = {}
        for _, r in surv.iterrows():
            self.lookup[(int(r["n_players"]), int(r["round"]), int(r["points"]))] = float(r["survival"])

    def _survival(self, n_players: int, round_num: int, points: int) -> float:
        # clamp round into [0, round_max]
        r = int(max(0, min(self.round_max, round_num)))
        key = (int(n_players), r, int(points))
        if key in self.lookup:
            return self.lookup[key]
        # fallback: nearest points seen for that (n, r)
        candidates = [k for k in self.lookup.keys() if k[0]==n_players and k[1]==r]
        if not candidates:
            return 0.0
        nearest = min(candidates, key=lambda k: abs(k[2]-points))
        return self.lookup[nearest]

    def _parse_hand(self, hand: List[str|Card]) -> List[Card]:
        out = []
        for c in hand:
            out.append(c if isinstance(c, Card) else parse_card(str(c)))
        if len(out) != 3:
            raise ValueError("Hand must have exactly 3 cards.")
        return out

    def _all_unseen_cards(self, known: List[Card]) -> List[Card]:
        deck = full_deck()
        known_set = set(known)
        return [c for c in deck if c not in known_set]

    def advise(self, hand: List[str|Card], upcard: str|Card, n_players: int, round_num: int):
        """
        Returns a dict with survival-oriented EV for:
          - knock
          - take_upcard (best discard among 4)
          - draw_downcard (expected survival averaging over all unseen draws; per-draw use best discard)
        """
        hero = self._parse_hand(hand)
        up = upcard if isinstance(upcard, Card) else parse_card(upcard)

        # ---- Knock survival ----
        my_points = score_hand(hero)
        knock_surv = self._survival(n_players, round_num, my_points)

        # ---- Take upcard: evaluate 4 discards, pick best survival ----
        best_up_surv = -1.0
        best_up_drop = None
        best_up_points = None
        up_drop_surv_map: Dict[str, float] = {}
        for drop in hero + [up]:
            keep = [c for c in (hero + [up]) if c is not drop]
            pts = score_hand(keep)
            s = self._survival(n_players, round_num, pts)
            up_drop_surv_map[repr(drop)] = s
            if s > best_up_surv:
                best_up_surv = s
                best_up_drop = drop
                best_up_points = pts

        # ---- Draw downcard: average survival over all unseen draws ----
        unseen = self._all_unseen_cards(hero + [up])
        total_surv = 0.0
        freq_best_drop: Dict[str,int] = collections.defaultdict(int)

        for drawn in unseen:
            # For this drawn card, choose discard maximizing survival now.
            best_s = -1.0
            best_drop = None
            for drop in hero + [drawn]:
                keep = [c for c in (hero + [drawn]) if c is not drop]
                pts = score_hand(keep)
                s = self._survival(n_players, round_num, pts)
                if s > best_s:
                    best_s = s
                    best_drop = drop
            total_surv += best_s
            freq_best_drop[repr(best_drop)] += 1

        avg_down_surv = (total_surv / len(unseen)) if unseen else 0.0

        # Recommendation: maximize survival
        options = [
            ("knock", knock_surv),
            ("take_upcard", best_up_surv),
            ("draw_downcard", avg_down_surv),
        ]
        options.sort(key=lambda x: x[1], reverse=True)

        return {
            "knock": {"points": my_points, "survival": knock_surv},
            "take_upcard": {
                "survival": best_up_surv,
                "best_drop": repr(best_up_drop) if best_up_drop else None,
                "result_points": best_up_points,
                "per_drop_survival": dict(sorted(up_drop_surv_map.items(), key=lambda kv: kv[1], reverse=True)),
            },
            "draw_downcard": {
                "expected_survival": avg_down_surv,
                "best_drop_frequencies": dict(sorted(freq_best_drop.items(), key=lambda kv: kv[1], reverse=True)),
                "unseen_draw_count": len(unseen),
            },
            "recommended": options[0][0],
            "context": {"n_players": n_players, "round": round_num}
        }

# ---------------- Demo ----------------

if __name__ == "__main__":
    CSV_PATH = "point_progression.csv"  # ensure this is in the working dir
    adv = SurvivalAdvisor(CSV_PATH, round_max=8)

    # Example state (edit these as you like)
    hand = ["2h","3s","4h"]
    upcard = "Td"
    n_players = 3
    round_num = 3

    from pprint import pprint
    pprint(adv.advise(hand=hand, upcard=upcard, n_players=n_players, round_num=round_num))
