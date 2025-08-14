# make_survival_csv.py
# Build survival_baseline.csv from point_progression.csv produced by simulate_baselines_fixed.py
# Input schema: game_id, n_players, round, player, points
# Output schema: n_players, round, points, survival_rate, samples, games

import pandas as pd
import os



IN = "point_progression.csv"
OUT = "survival_baseline.csv"

def main():
    df = pd.read_csv(IN)
    need = {"game_id","n_players","round","player","points"}
    if set(df.columns) & need != need:
        raise SystemExit(f"Expected columns {sorted(need)}, got {list(df.columns)}")

    # Ensure integer dtypes where appropriate
    df["game_id"]   = df["game_id"].astype(int)
    df["n_players"] = df["n_players"].astype(int)
    df["round"]     = df["round"].astype(int)
    df["player"]    = df["player"].astype(int)
    df["points"]    = df["points"].astype(int)

    # For each (game_id, n_players), find the final snapshot: the rows with the max round in that game
    last_round = df.groupby(["game_id","n_players"], as_index=False)["round"].max().rename(columns={"round":"final_round"})
    final_df = df.merge(last_round, on=["game_id","n_players"])
    final_df = final_df[final_df["round"] == final_df["final_round"]]

    # Identify losers (players with the MIN points at final_round) — ties => all tied are losers
    # Mark loser flag per (game_id, player)
    final_df["min_final"] = final_df.groupby(["game_id"])["points"].transform("min")
    losers = final_df[final_df["points"] == final_df["min_final"]][["game_id","player"]].copy()
    losers["is_loser"] = 1

    # Join loser flags back to ALL snapshots in that game to know whether that player eventually lost
    df2 = df.merge(losers, on=["game_id","player"], how="left")
    df2["is_loser"] = df2["is_loser"].fillna(0).astype(int)
    df2["survive"]  = 1 - df2["is_loser"]  # 1 if player did NOT finish last

    # Aggregate to P(survive | n_players, round, points)
    grp = df2.groupby(["n_players","round","points"], as_index=False).agg(
        survival_rate=("survive","mean"),
        samples=("survive","size"),
        games=("game_id", "nunique"),
    )

    # (Optional) keep only rounds you care about (<= 8)
    # grp = grp[grp["round"] <= 8]

    grp = grp.sort_values(["n_players","round","points"]).reset_index(drop=True)
    grp.to_csv(OUT, index=False)
    print(f"Wrote {OUT} with {len(grp):,} rows")

if __name__ == "__main__":
    main()
