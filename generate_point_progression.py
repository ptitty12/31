# simulate_baselines_fixed.py
# Baseline simulations for 31 (Scat) with corrected scoring and CSV schema:
# CSV columns: game_id, n_players, round, player, points
# - round 0 snapshot is logged immediately after deal (before any actions)
# - Each subsequent round snapshot is logged AFTER a full table lap
# - Game ends on 31 (instant) OR a knock (>= threshold) after one lap
# - Players use a simple heuristic: maximize immediate points this turn

from dataclasses import dataclass
from typing import List, Tuple, Optional
import random, collections, csv, time

# ---------- Cards / Deck ----------

@dataclass(frozen=True)
class Card:
    suit: str   # '♥','♦','♣','♠'
    rank: str   # '2'..'10','J','Q','K','A'

    RANKS = ['2','3','4','5','6','7','8','9','10','J','Q','K','A']
    SUITS = ['♥','♦','♣','♠']
    VALUES = {'A':11,'K':10,'Q':10,'J':10,'10':10,'9':9,'8':8,'7':7,'6':6,'5':5,'4':4,'3':3,'2':2}
    RANK_VALUES = {rank: i+2 for i, rank in enumerate(RANKS)}

    @property
    def value(self) -> int:
        return self.VALUES[self.rank]

    @property
    def rank_value(self) -> int:
        return self.RANK_VALUES[self.rank]

    def __repr__(self) -> str:
        return f"{self.rank}{self.suit}"

class Deck:
    def __init__(self, rnd: random.Random):
        self.rnd = rnd
        self.cards: List[Card] = [Card(s, r) for s in Card.SUITS for r in Card.RANKS]
        self.rnd.shuffle(self.cards)

    def deal(self) -> Optional[Card]:
        if self.cards:
            return self.cards.pop()
        return None

    def __len__(self) -> int:
        return len(self.cards)

    def reshuffle_from_discard(self, discard: List[Card]):
        # keep top of discard, shuffle rest into deck
        if not discard:
            return
        top = discard.pop()
        self.cards = discard[:]
        self.rnd.shuffle(self.cards)
        discard.clear()
        discard.append(top)

# ---------- Scoring (trips = 30; else BEST-SUIT sum only) ----------

def score_hand(hand: List[Card]) -> int:
    """
    3 cards:
      - If rank triples (any suits): 30
      - Else: sum values within each suit; score = max suit sum.
    Min possible = 4 (e.g., 2♦,3♣,4♠ => max suit sum is 4).
    """
    assert len(hand) == 3
    if hand[0].rank == hand[1].rank == hand[2].rank:
        return 30
    totals = collections.defaultdict(int)
    for c in hand:
        totals[c.suit] += c.value
    return max(totals.values())

def best_drop_by_points(hand4: List[Card]) -> Tuple[int, Card]:
    """
    Return (best_score_after_drop, card_to_drop).
    Tie-break by dropping the "weaker" card (lower value, then lower rank_value).
    """
    best = -1
    best_drop = None
    for drop in sorted(hand4, key=lambda c: (c.value, c.rank_value)):
        keep = [c for c in hand4 if c is not drop]
        s = score_hand(keep)
        if s > best:
            best = s
            best_drop = drop
    return best, best_drop

# ---------- One game (logs round 0; returns rows WITH game_id) ----------

def play_game(game_id: int, n_players: int, rnd: random.Random,
              knock_threshold: int = 27) -> List[Tuple[int,int,int,int,int]]:
    """
    Return rows: (game_id, n_players, round, player_index(1..n), points)
    - round 0 snapshot logged immediately after deal (before any actions)
    - Each subsequent round snapshot is logged AFTER a full table lap
    - Game ends on:
        * any player hits 31 (immediate), OR
        * someone knocks (>= knock_threshold); then exactly one more full lap
    Notes:
      * If 31 occurs mid-lap, we do NOT manufacture a partial end-of-round snapshot.
        Final points for players who haven’t acted again remain their last logged values.
    """
    players = [[] for _ in range(n_players)]
    deck = Deck(rnd)
    discard: List[Card] = []

    # Deal 3 each
    for _ in range(3):
        for i in range(n_players):
            players[i].append(deck.deal())
    # Start discard
    discard.append(deck.deal())

    # points cache
    points = [score_hand(players[i]) for i in range(n_players)]

    rows: List[Tuple[int,int,int,int,int]] = []

    # --- Round 0 snapshot (initial, before any turns) ---
    for j in range(n_players):
        rows.append((game_id, n_players, 0, j+1, points[j]))

    # Early 31? (rare)
    if any(p == 31 for p in points):
        return rows

    turn_index = 0
    round_no = 1
    knocker: Optional[int] = None
    after_knock_remaining = 0  # number of turns for others after a knock

    while True:
        # reshuffle if needed
        if len(deck) == 0:
            deck.reshuffle_from_discard(discard)

        i = turn_index
        hand = players[i]
        up = discard[-1]
        now = points[i]

        # Maximize immediate points this turn
        score_if_take, drop_if_take = best_drop_by_points(hand + [up])
        if score_if_take > now:
            drawn = discard.pop()
            if drop_if_take is drawn:
                discard.append(drawn)
            else:
                hand.remove(drop_if_take)
                hand.append(drawn)
                discard.append(drop_if_take)
            points[i] = score_hand(hand)
        else:
            drawn = deck.deal()
            if drawn is None:
                deck.reshuffle_from_discard(discard)
                drawn = deck.deal()
            score_if_draw, drop_if_draw = best_drop_by_points(hand + [drawn])
            if drop_if_draw is drawn:
                discard.append(drawn)
            else:
                hand.remove(drop_if_draw)
                hand.append(drawn)
                discard.append(drop_if_draw)
            points[i] = score_hand(hand)

        # Immediate 31 ends the game
        if points[i] == 31:
            # If we just completed a lap, log that round snapshot
            if (turn_index + 1) % n_players == 0:
                for j in range(n_players):
                    rows.append((game_id, n_players, round_no, j+1, points[j]))
            break

        # Trigger knock if threshold reached and nobody has knocked yet
        if knocker is None and points[i] >= knock_threshold:
            knocker = i
            after_knock_remaining = n_players - 1  # others get one more turn each

        # Advance turn
        turn_index = (turn_index + 1) % n_players

        # End-of-round snapshot (after everyone acted once this lap)
        if turn_index == 0:
            for j in range(n_players):
                rows.append((game_id, n_players, round_no, j+1, points[j]))
            round_no += 1

        # If knock in effect, count down other players' turns
        if knocker is not None:
            if i != knocker:
                after_knock_remaining -= 1
                if after_knock_remaining == 0:
                    # Knock ended the game mid-round; do not append partial snapshot
                    break

    return rows

# ---------- Batch runner ----------

def simulate_and_write_csv(out_path: str,
                           games_per_n: int = 2000,
                           seed: int = 42,
                           knock_threshold: int = 27,
                           quiet: bool = False):
    rnd = random.Random(seed)
    start = time.time()
    gid = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # NOTE: includes game_id so survival builder can compute losers
        w.writerow(["game_id", "n_players", "round", "player", "points"])
        for n in range(2, 10):
            for _ in range(games_per_n):
                gid += 1
                rows = play_game(gid, n, rnd, knock_threshold=knock_threshold)
                w.writerows(rows)
            if not quiet:
                elapsed = time.time() - start
                print(f"n={n}: {games_per_n} games  elapsed {elapsed:6.1f}s")

if __name__ == "__main__":
    # Adjust games_per_n to taste.
    simulate_and_write_csv(
        out_path="point_progression.csv",
        games_per_n=30000,   # 25k per player-count => 200k games total
        seed=123,
        knock_threshold=27,
        quiet=False
    )
    print("Wrote point_progression.csv")
