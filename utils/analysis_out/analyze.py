# build_report.py
# Creates a clean, phone-friendly PDF report from point_progression.csv
# Requirements: pandas, numpy, matplotlib, reportlab
#
# Usage:
#   python build_report.py
#
# Output:
#   analysis_out/report.pdf  (plus PNG charts in analysis_out/)

import os
import math
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------- Config ---------
INPUT_CSV = "point_progression.csv"
OUTDIR = "analysis_out"
PDF_PATH = os.path.join(OUTDIR, "report.pdf")

# Visual config (targeting phone readability)
FIG_W, FIG_H = 6.0, 8.0  # portrait, tall charts for phone
DPI = 160
ROUND_MAX = 8  # trim analysis to rounds <= 8

# --------- Helpers: plotting (pure matplotlib, no seaborn) ---------
def ensure_outdir():
    os.makedirs(OUTDIR, exist_ok=True)

def save_fig(fig, filename):
    path = os.path.join(OUTDIR, filename)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path

def integer_round_axis(ax, x_min, x_max):
    ticks = list(range(int(x_min), int(x_max) + 1))
    ax.set_xticks(ticks)

# --------- Load & basic checks ---------
def load_data():
    df = pd.read_csv(INPUT_CSV)
    required = {"n_players", "round", "player", "points"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")
    # sort by original order (implicit) if present; else keep as-is
    df = df.reset_index(drop=True)
    return df

# --------- Reconstruct game IDs ---------
def assign_game_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["row_id"] = np.arange(len(df))
    df = df.sort_values(["n_players", "row_id"]).reset_index(drop=True)

    def _assign(group):
        gids = []
        current_id = None
        local_id = 0
        for _, r in group.iterrows():
            if (r["round"] == 0) and (r["player"] == 1):
                local_id += 1
                current_id = local_id
            gids.append(current_id)
        return pd.Series(gids, index=group.index)

    df["game_local_id"] = df.groupby("n_players", group_keys=False).apply(_assign)
    # make a global game_id for convenience
    df["game_id"] = (df["n_players"].astype(str) + "-" + df["game_local_id"].astype(int).astype(str))
    # drop any rows before first marker (NaN)
    df = df.dropna(subset=["game_local_id"]).reset_index(drop=True)
    return df

# --------- Trim rounds ---------
def trim_rounds(df: pd.DataFrame, max_round: int) -> pd.DataFrame:
    return df[df["round"] <= max_round].copy()

# --------- Metrics ---------
def per_round_percentiles(df: pd.DataFrame):
    # 25th / 50th (median) / 75th percentiles per round (overall)
    stats = (df.groupby("round")["points"]
               .quantile([0.25, 0.5, 0.75])
               .unstack())
    stats = stats.rename(columns={0.25: "p25", 0.5: "median", 0.75: "p75"})
    return stats

def per_round_gain_percentiles(df: pd.DataFrame):
    # Diff per (n_players, game_id, player), then percentiles per round (for the delta)
    def _deltify(g):
        g = g.sort_values("round")
        g["delta"] = g["points"].diff()
        return g

    with_d = (df.groupby(["n_players", "game_id", "player"], group_keys=False)
                .apply(_deltify))

    # some deltas will be NaN at round 0; drop them for percentile calc
    valid = with_d.dropna(subset=["delta"])
    stats = (valid.groupby("round")["delta"]
                 .quantile([0.25, 0.5, 0.75])
                 .unstack())
    stats = stats.rename(columns={0.25: "p25", 0.5: "median", 0.75: "p75"})
    return stats

def game_length_stats(df_games: pd.DataFrame):
    # last_round per game (approx; true mid-round endings aren’t logged)
    lengths = (df_games.groupby(["n_players", "game_id"])["round"].max().rename("last_round").reset_index())
    summary = (lengths.groupby("n_players")["last_round"]
               .agg(["count", "mean", "median", "std", "min", "max"])
               .reset_index())
    return summary, lengths

def percent_games_with_31(df_games: pd.DataFrame):
    hit31 = (df_games.assign(hit=(df_games["points"] == 31).astype(int))
                      .groupby(["n_players", "game_id"])["hit"]
                      .max()
                      .reset_index())
    pct = (hit31.groupby("n_players")["hit"].mean() * 100.0).reset_index()
    pct = pct.rename(columns={"hit": "pct_games_with_31"})
    return pct, hit31

def percent_games_with_trips(df_games: pd.DataFrame):
    trips = (df_games.assign(is30=(df_games["points"] == 30).astype(int))
                      .groupby(["n_players", "game_id"])["is30"]
                      .max()
                      .reset_index())
    pct = (trips.groupby("n_players")["is30"].mean() * 100.0).reset_index()
    pct = pct.rename(columns={"is30": "pct_games_with_any_30"})
    return pct, trips

def final_scores_distribution(df_games: pd.DataFrame):
    # Approx final score per game: take the max(round) snapshot per (n_players, game_id, player)
    # then take max across players in that final round (proxy for winner’s score)
    last_rounds = (df_games.groupby(["n_players", "game_id"])["round"].max().reset_index()
                   .rename(columns={"round": "last_round"}))
    merged = df_games.merge(last_rounds, on=["n_players", "game_id"])
    finals = merged[merged["round"] == merged["last_round"]].copy()
    # We don't know exact winner tie-breaks; show distribution of all final player scores
    return finals  # has n_players, game_id, player, points, round==last_round

# --------- Plot builders ---------
def plot_points_per_round_iqr(stats_round: pd.DataFrame):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_subplot(111)
    x = stats_round.index.values
    ax.plot(x, stats_round["median"], marker="o", linewidth=2)
    ax.fill_between(x, stats_round["p25"], stats_round["p75"], alpha=0.2)
    ax.set_title("Points per Round — Median with 25th–75th Percentile")
    ax.set_xlabel("Round")
    ax.set_ylabel("Points")
    integer_round_axis(ax, int(x.min()), int(x.max()))
    ax.grid(True, linestyle="--", alpha=0.4)
    return save_fig(fig, "points_per_round_iqr.png")

def plot_gain_per_round_iqr(stats_gain: pd.DataFrame):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_subplot(111)
    x = stats_gain.index.values
    ax.plot(x, stats_gain["median"], marker="o", linewidth=2)
    ax.fill_between(x, stats_gain["p25"], stats_gain["p75"], alpha=0.2)
    ax.set_title("Gain per Round — Median with 25th–75th Percentile")
    ax.set_xlabel("Round")
    ax.set_ylabel("Points Gained since Previous Round")
    integer_round_axis(ax, int(x.min()), int(x.max()))
    ax.grid(True, linestyle="--", alpha=0.4)
    return save_fig(fig, "gain_per_round_iqr.png")

def plot_game_length_by_n(summary_lengths: pd.DataFrame):
    # Bar: median last_round per n_players, plus annotate mean
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_subplot(111)
    xs = summary_lengths["n_players"].values
    med = summary_lengths["median"].values
    ax.bar(xs, med)
    ax.set_title("Game Length (Rounds) vs Number of Players")
    ax.set_xlabel("Number of Players")
    ax.set_ylabel("Median Last Round")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    # annotate mean above bars
    means = summary_lengths["mean"].values
    for x, y, m in zip(xs, med, means):
        ax.text(x, y + 0.05, f"mean {m:.2f}", ha="center", va="bottom", fontsize=10)
    return save_fig(fig, "game_length_by_n.png")

def plot_pct_games_with_31_by_n(pct31: pd.DataFrame):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_subplot(111)
    xs = pct31["n_players"].values
    ys = pct31["pct_games_with_31"].values
    ax.bar(xs, ys)
    ax.set_title("% of Games with a 31")
    ax.set_xlabel("Number of Players")
    ax.set_ylabel("% of Games")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    return save_fig(fig, "pct_games_with_31_by_n.png")

def plot_pct_games_with_trips_by_n(pct30: pd.DataFrame):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_subplot(111)
    xs = pct30["n_players"].values
    ys = pct30["pct_games_with_any_30"].values
    ax.bar(xs, ys)
    ax.set_title("% of Games with ≥1 Trips (30)")
    ax.set_xlabel("Number of Players")
    ax.set_ylabel("% of Games")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    return save_fig(fig, "pct_games_with_any_30_by_n.png")

def plot_final_scores_hist(finals: pd.DataFrame):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_subplot(111)
    # Histogram of all final-round scores
    ax.hist(finals["points"].values, bins=range(0, 33), edgecolor="black")
    ax.set_title("Final-Round Score Distribution (All Games/Players)")
    ax.set_xlabel("Points")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    return save_fig(fig, "final_scores_hist.png")

# --------- PDF assembly via ReportLab ---------
def build_pdf(charts, tables):
    """
    charts: list of (title, caption, image_path)
    tables: list of (title, dataframe)  # rendered as simple tables
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.lib import colors

    doc = SimpleDocTemplate(PDF_PATH, pagesize=letter,
                            topMargin=36, bottomMargin=36, leftMargin=28, rightMargin=28)
    styles = getSampleStyleSheet()

    # Modern-ish styles
    title_style = ParagraphStyle(
        "Title",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=28,
        leading=32,
        alignment=TA_CENTER,
        textColor=colors.black,
        spaceAfter=12,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=14,
        leading=18,
        alignment=TA_CENTER,
        textColor=colors.grey,
        spaceAfter=24,
    )
    h2 = ParagraphStyle(
        "Heading2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.black,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=11.5,
        leading=15,
        textColor=colors.black,
        spaceAfter=10,
    )
    small = ParagraphStyle(
        "Small",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.grey,
        spaceAfter=6,
    )

    elems = []

    # Cover page
    today = datetime.date.today().strftime("%B %d, %Y")
    elems.append(Spacer(1, 120))
    elems.append(Paragraph("31 (Scat) — Baseline Progression Report", title_style))
    elems.append(Paragraph("Empirical round-by-round benchmarks under a “maximize this turn” policy", subtitle_style))
    elems.append(Spacer(1, 24))
    elems.append(Paragraph("Authors: Patrick Taylor & GPT-5", body))
    elems.append(Paragraph(today, small))
    elems.append(PageBreak())

    # Charts with captions, one per page for phone readability
    for title, caption, img_path in charts:
        elems.append(Paragraph(title, h2))
        if caption:
            elems.append(Paragraph(caption, body))
        # scale image to page width
        im = Image(img_path)
        im._restrictSize(doc.width, 9*72)  # max height ~9 inches
        elems.append(im)
        elems.append(PageBreak())

    # Tables (optional)
    for title, df in tables:
        elems.append(Paragraph(title, h2))
        # render a small table (limit rows for readability)
        max_rows = 25
        df_disp = df.copy()
        if len(df_disp) > max_rows:
            df_disp = df_disp.head(max_rows)

        data = [df_disp.columns.tolist()] + df_disp.values.tolist()
        t = Table(data, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("GRID", (0,0), (-1,-1), 0.25, colors.lightgrey),
            ("BACKGROUND", (0,0), (-1,0), colors.whitesmoke),
            ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTSIZE", (0,0), (-1,-1), 9.5),
            ("ALIGN", (0,0), (-1,0), "LEFT"),
            ("ALIGN", (0,1), (-1,-1), "LEFT"),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.Color(0.98,0.98,0.98)]),
        ]))
        elems.append(t)
        elems.append(PageBreak())

    doc.build(elems)

# --------- Main ---------
def main():
    ensure_outdir()
    df = load_data()
    df = assign_game_ids(df)
    df = trim_rounds(df, ROUND_MAX)

    # Core stats
    stats_round = per_round_percentiles(df)  # p25, median, p75 per round
    stats_gain = per_round_gain_percentiles(df)  # p25, median, p75 for deltas per round

    len_summary, lengths_all = game_length_stats(df)
    pct31_by_n, hit31_by_game = percent_games_with_31(df)
    pct30_by_n, trips_by_game = percent_games_with_trips(df)
    finals = final_scores_distribution(df)

    # Charts
    p1 = plot_points_per_round_iqr(stats_round)
    p2 = plot_gain_per_round_iqr(stats_gain)
    p3 = plot_game_length_by_n(len_summary)
    p4 = plot_pct_games_with_31_by_n(pct31_by_n)
    p5 = plot_pct_games_with_trips_by_n(pct30_by_n)
    p6 = plot_final_scores_hist(finals)

    # Tables to include (trimmed, readable)
    # 1) Round percentiles
    t1 = stats_round.reset_index()
    # 2) Gain percentiles
    t2 = stats_gain.reset_index()
    # 3) Game length summary
    t3 = len_summary.copy()
    # 4) % games with 31
    t4 = pct31_by_n.copy()
    # 5) % games with any trips
    t5 = pct30_by_n.copy()

    charts = [
        ("Points per Round — Median with 25th–75th Percentile",
         "Benchmarks for what a typical hand looks like by round. Use this to judge whether your current total is ahead or behind pace.",
         p1),
        ("Gain per Round — Median with 25th–75th Percentile",
         "How much hands tend to improve from lap to lap. Useful for setting expectations about chasing vs. knocking.",
         p2),
        ("Game Length (Rounds) vs Number of Players",
         "Median final round by table size (approximate; end-of-round snapshots only). Larger tables often go slightly longer before a knock/31 ends it.",
         p3),
        ("% of Games with a 31 (by Number of Players)",
         "Shows how often someone hits a perfect 31 under the baseline policy. Larger tables give more chances per lap but also more competition.",
         p4),
        ("% of Games with ≥1 Trips (30) (by Number of Players)",
         "Trips (30) are strong but not rare. This helps calibrate how often you should expect to see 30 at showdown.",
         p5),
        ("Final-Round Score Distribution (All Games/Players)",
         "A broad view of how strong endgame hands usually are. Good reference for what wins at your table size.",
         p6),
    ]

    tables = [
        ("Points per Round — Percentiles (≤ Round 8)", t1),
        ("Gain per Round — Percentiles (≤ Round 8)", t2),
        ("Game Length — Summary by # Players", t3),
        ("% of Games with a 31 — by # Players", t4),
        ("% of Games with ≥1 Trips (30) — by # Players", t5),
    ]

    # Build PDF
    try:
        build_pdf(charts, tables)
        print(f"Wrote {PDF_PATH}")
    except ImportError as e:
        print("ReportLab is required to build the PDF (pip install reportlab).")
        print("Charts have been saved as PNGs in analysis_out/.")
        raise

if __name__ == "__main__":
    main()
