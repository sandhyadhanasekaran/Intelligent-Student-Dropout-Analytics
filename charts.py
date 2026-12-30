"""
charts.py - every figure used by the dashboard (matplotlib, no extra dependencies).
Each function returns a Figure; the app displays it with st.pyplot and closes it.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from explain import label

C = {"critical": "#dc2626", "high": "#d97706", "moderate": "#0369a1", "low": "#16a34a",
     "primary": "#6366f1", "violet": "#8b5cf6", "grey": "#94a3b8", "dark": "#1e293b", "amber": "#f59e0b"}
LEVEL_COLORS = {"Low": C["low"], "Moderate": C["moderate"], "High": C["high"], "Critical": C["critical"]}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "600",
    "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})


def _empty(msg="No data"):
    fig, ax = plt.subplots(figsize=(5, 2))
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=C["grey"])
    ax.axis("off")
    return fig


# ── Dashboard ────────────────────────────────────────────────────────────────
def fig_level_counts(df):
    counts = df["risk_level"].value_counts()
    levels = [l for l in ["Critical", "High", "Moderate", "Low"] if l in counts.index]
    fig, ax = plt.subplots(figsize=(4.5, 3))
    bars = ax.bar(levels, [counts[l] for l in levels], color=[LEVEL_COLORS[l] for l in levels], alpha=0.9)
    ax.bar_label(bars, fontsize=8)
    ax.set_title("Students by risk level")
    ax.set_ylabel("Students")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def fig_risk_hist(df, threshold):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(df["risk_score"], bins=30, color=C["primary"], alpha=0.75, edgecolor="white")
    ax.axvline(threshold * 100, color=C["critical"], lw=2, ls="--", label=f"Alert threshold ({threshold * 100:.0f}%)")
    ax.set_xlabel("Risk score (%)")
    ax.set_ylabel("Students")
    ax.set_title("Distribution of dropout risk scores")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_group_trend(weekly, roster, threshold):
    """Average engagement per week: flagged vs not flagged students."""
    hi = set(roster.loc[roster["risk_score"] >= threshold * 100, "student_id"])
    w = weekly.assign(group=np.where(weekly["student_id"].isin(hi), "At-risk (flagged)", "Not flagged"))
    g = w.groupby(["group", "week"])["engagement"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(6, 3))
    colors = {"At-risk (flagged)": C["critical"], "Not flagged": C["low"]}
    for col in g.columns:
        ax.plot(g.index, g[col], "o-", lw=2.2, ms=4, color=colors[col], label=col)
    if g.shape[1] == 2:
        ax.fill_between(g.index, g.iloc[:, 0], g.iloc[:, 1], alpha=0.08, color=C["primary"])
    ax.set_xlabel("Week")
    ax.set_ylabel("Average engagement (0-100)")
    ax.set_title("Engagement over time: flagged vs not flagged")
    ax.legend()
    fig.tight_layout()
    return fig


# ── Student 360 ──────────────────────────────────────────────────────────────
def fig_student_behaviour(ws, cohort_weekly=None, who="Student", ref="Cohort avg"):
    """4 small panels: attendance, LMS logins, assignments, engagement - with cohort average for context."""
    if ws is None or ws.empty:
        return _empty("No weekly history for this student")
    panels = [("attendance", "Attendance %", C["primary"]), ("lms_logins_weekly", "LMS logins / week", C["violet"]),
              ("assignments_submitted", "Assignments %", C["amber"]), ("engagement", "Engagement index", C["critical"])]
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.6))
    for ax, (col, title, color) in zip(axes, panels):
        if cohort_weekly is not None and col in cohort_weekly:
            avg = cohort_weekly.groupby("week")[col].mean()
            ax.plot(avg.index, avg.values, color=C["grey"], lw=1.4, ls="--", label=ref)
        ax.plot(ws["week"], ws[col], "o-", color=color, lw=2.2, ms=4, label=who)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Week", fontsize=8)
    axes[0].legend(loc="best")
    fig.tight_layout()
    return fig


def fig_forecast(history, fc, future_weeks, title="Risk forecast"):
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(history["week"], history["risk"], "o-", color=C["primary"], lw=2.2, ms=4, label="Weekly risk (model)")
    xs = np.concatenate([[history["week"].iloc[-1]], future_weeks])
    ys = np.concatenate([[history["risk"].iloc[-1]], fc["mean"]])
    lo = np.concatenate([[history["risk"].iloc[-1]], fc["lower"]])
    hi = np.concatenate([[history["risk"].iloc[-1]], fc["upper"]])
    ax.plot(xs, ys, "o--", color=C["critical"], lw=2.2, ms=4, label=f"Forecast ({fc['method']})")
    ax.fill_between(xs, lo, hi, color=C["critical"], alpha=0.15, label="80% range")
    ax.axhline(70, color=C["amber"], lw=1.3, ls=":", label="Critical (70%)")
    ax.set_ylim(0, 100)
    ax.set_xlabel("Week")
    ax.set_ylabel("Dropout risk %")
    ax.set_title(title)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def fig_shap(contrib, title="Why is this student at risk?"):
    if not contrib:
        return _empty("Explanation not available")
    s = pd.Series(contrib)
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.barh([label(f) for f in s.index], s.values,
            color=[C["critical"] if v > 0 else C["low"] for v in s.values], alpha=0.88)
    ax.axvline(0, color=C["grey"], lw=0.8)
    ax.set_xlabel("Contribution to risk (red = raises, green = lowers)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fig_whatif(before, after):
    fig, ax = plt.subplots(figsize=(4, 2.6))
    vals = [before, after]
    bars = ax.bar(["Current", "After changes"], vals,
                  color=[C["critical"] if before >= 50 else C["amber"], C["low"] if after < before else C["critical"]], alpha=0.9)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals], fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Dropout risk %")
    ax.set_title("What-If result")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


# ── Engagement and behaviour ─────────────────────────────────────────────────
def fig_velocity_hist(vel):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(vel["velocity"], bins=35, color=C["primary"], alpha=0.75, edgecolor="white")
    for x, col, txt in [(-3, C["critical"], "rapid decline"), (-1, C["amber"], "declining"), (1, C["low"], "improving")]:
        ax.axvline(x, color=col, ls="--", lw=1.4)
        ax.text(x, ax.get_ylim()[1] * 0.93, txt, rotation=90, va="top", ha="right", fontsize=7, color=col)
    ax.set_xlabel("Engagement velocity (points per week)")
    ax.set_ylabel("Students")
    ax.set_title("How fast is engagement changing?")
    fig.tight_layout()
    return fig


def fig_anomaly_scatter(roster):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    norm = roster[~roster["anomaly"]]
    ano = roster[roster["anomaly"]]
    ax.scatter(norm["velocity"], norm["recent_drop"], s=16, color=C["grey"], alpha=0.5, label="Normal")
    ax.scatter(ano["velocity"], ano["recent_drop"], s=42, color=C["critical"], alpha=0.9, edgecolor="white", label="Flagged by Isolation Forest")
    ax.set_xlabel("Engagement velocity (points / week)")
    ax.set_ylabel("Recent drop (baseline - last 2 weeks)")
    ax.set_title("Sudden behaviour changes")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_clusters(assign):
    names = list(dict.fromkeys(assign["cluster_name"]))
    palette = sns.color_palette("tab10", len(names))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, col in zip(names, palette):
        sub = assign[assign["cluster_name"] == name]
        ax.scatter(sub["pc1"], sub["pc2"], s=22, alpha=0.75, color=col, label=f"{name} ({len(sub)})")
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title("K-Means risk-pattern clusters (2-D view)")
    ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    return fig


def fig_silhouette(scan):
    fig, ax = plt.subplots(figsize=(4, 2.6))
    ax.plot(scan["k"], scan["silhouette"], "o-", color=C["primary"], lw=2)
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Which K separates best?")
    ax.set_xticks(scan["k"])
    fig.tight_layout()
    return fig


# ── Forecast / intervention ──────────────────────────────────────────────────
def fig_forecast_cohort(fm, steps):
    if fm is None or fm.empty:
        return _empty("No forecasts")
    col = f"risk_in_{steps}_weeks"
    d = fm.sort_values("change", ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(d["student_id"] + "  (" + d["risk_now"].round(0).astype(int).astype(str) + "% now)",
            d["change"], color=[C["critical"] if v >= 5 else (C["low"] if v <= -5 else C["grey"]) for v in d["change"]], alpha=0.9)
    ax.axvline(0, color=C["grey"], lw=0.8)
    ax.set_xlabel(f"Forecast change in risk over {steps} weeks (points)")
    ax.set_title("Who is expected to get worse?")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fig_before_after(done):
    if done is None or done.empty:
        return _empty("No follow-ups recorded yet")
    fig, ax = plt.subplots(figsize=(5, 4.2))
    cols = done["verdict"].map({"Effective": C["low"], "Slight improvement": C["moderate"],
                                "No change": C["grey"], "Worsened": C["critical"]}).fillna(C["grey"])
    ax.scatter(done["risk_before"], done["risk_after"], c=cols, s=60, edgecolor="white")
    ax.plot([0, 100], [0, 100], ls="--", color=C["grey"])
    ax.fill_between([0, 100], [0, 100], 0, color=C["low"], alpha=0.06)
    ax.text(70, 12, "improved", color=C["low"], fontsize=9)
    ax.text(10, 88, "worsened", color=C["critical"], fontsize=9)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("Risk BEFORE support (%)")
    ax.set_ylabel("Risk AFTER support (%)")
    ax.set_title("Before vs after intervention")
    fig.tight_layout()
    return fig


def fig_effect_by_type(by_type):
    if by_type is None or by_type.empty:
        return _empty("No follow-ups recorded yet")
    d = by_type.sort_values("avg_risk_drop")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(d["intervention_type"], d["avg_risk_drop"],
            color=[C["low"] if v > 0 else C["critical"] for v in d["avg_risk_drop"]], alpha=0.9)
    ax.axvline(0, color=C["grey"], lw=0.8)
    ax.set_xlabel("Average risk reduction (points)")
    ax.set_title("Which support works best?")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ── Cohort + model tabs (from the original project) ──────────────────────────
def fig_cohort(df):
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(14, 9))
    gs = GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    counts = df["risk_level"].value_counts()
    lv = [l for l in ["Critical", "High", "Moderate", "Low"] if l in counts.index]
    ax1.bar(lv, [counts[l] for l in lv], color=[LEVEL_COLORS[l] for l in lv], alpha=0.9)
    ax1.set_title("Risk level distribution"); ax1.set_ylabel("Students")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(df["attendance"], df["risk_score"], c=[LEVEL_COLORS.get(str(l), C["grey"]) for l in df["risk_level"]],
                alpha=0.5, s=16, edgecolors="none")
    ax2.set_xlabel("Attendance %"); ax2.set_ylabel("Risk score %"); ax2.set_title("Attendance vs risk")

    ax3 = fig.add_subplot(gs[0, 2])
    if "gender" in df.columns:
        g = df.groupby("gender")["predicted_dropout"].mean() * 100
        ax3.bar(["Female", "Male"], [g.get(0, 0), g.get(1, 0)], color=[C["primary"], C["violet"]], alpha=0.9)
        ax3.set_title("Predicted dropout rate by gender"); ax3.set_ylabel("%")

    ax4 = fig.add_subplot(gs[1, 0])
    for lab, col, nm in [(1, C["critical"], "Dropout"), (0, C["low"], "Retained")]:
        sub = df[df["dropout"] == lab]["marks"]
        if len(sub) > 2:
            sub.plot.kde(ax=ax4, color=col, lw=2, label=nm)
    ax4.set_title("Marks: dropout vs retained"); ax4.set_xlabel("Marks"); ax4.legend()

    ax5 = fig.add_subplot(gs[1, 1])
    if "income_bracket" in df.columns:
        inc = df.groupby("income_bracket")["predicted_dropout"].mean() * 100
        names = {0: "Low\n(<20k)", 1: "Mid\n(20-50k)", 2: "High\n(>50k)"}
        ax5.bar([names.get(int(i), str(i)) for i in inc.index], inc.values, color=[C["critical"], C["amber"], C["low"]][: len(inc)], alpha=0.9)
        ax5.set_title("Predicted dropout by income bracket"); ax5.set_ylabel("%")

    ax6 = fig.add_subplot(gs[1, 2])
    if "engagement_score" in df.columns:
        for lab, col, nm in [(1, C["critical"], "Dropout"), (0, C["low"], "Retained")]:
            sub = df[df["dropout"] == lab]["engagement_score"]
            if len(sub) > 2:
                sub.plot.kde(ax=ax6, color=col, lw=2, label=nm)
        ax6.set_title("Engagement score distribution"); ax6.set_xlabel("Engagement score"); ax6.legend()
    return fig


def fig_importance(series, title):
    if series is None:
        return _empty("Not available for this model")
    s = series.sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.barh([label(f) for f in s.index], s.values, color=plt.cm.viridis(np.linspace(0.2, 0.9, len(s))))
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def fig_confusion(cm):
    fig, ax = plt.subplots(figsize=(3.6, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=["Retained", "Dropout"], yticklabels=["Retained", "Dropout"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix")
    ax.grid(False)
    fig.tight_layout()
    return fig


def fig_missing(rep):
    """Missing values per column: before filling vs after."""
    if not rep.missing_before:
        return _empty("No missing values were found")
    cols = list(rep.missing_before)
    y = np.arange(len(cols))
    fig, ax = plt.subplots(figsize=(6, max(2.6, 0.38 * len(cols) + 1)))
    ax.barh(y + 0.2, [rep.missing_before[k] for k in cols], height=0.38, color=C["amber"], label="Before cleaning")
    ax.barh(y - 0.2, [rep.missing_after.get(k, 0) for k in cols], height=0.38, color=C["low"], label="After cleaning")
    ax.set_yticks(y)
    ax.set_yticklabels(cols)
    ax.invert_yaxis()
    ax.set_xlabel("Missing or unusable values")
    ax.set_title("Missing values: before vs after")
    ax.legend()
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
