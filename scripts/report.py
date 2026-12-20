#!/usr/bin/env python3
"""Report on a live session and the evaluations made of it: the same numbers and graphs every time.

Four panels: how much the person drove in each episode; success with no help as the network saw more
episodes; a map of the table showing success at each starting spot; and how the tries ended.

    python scripts/report.py results/sessions/<live session>

Writes <session>/report.png and <session>/report.json, and prints the headline numbers. Evaluations of the
session's final network and of its snapshots are found by their manifests. Given an evaluation session
instead, it reports that evaluation alone. Reads files only: safe to run while a session is running.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from live_imitation.evaluation import ON_TABLE, evaluated_name, read_tries, summarize  # noqa: E402
from live_imitation.placement import Layout  # noqa: E402
from live_imitation.report import (  # noqa: E402
    DROPPED, IN_TRAY, LEFT_ON_TABLE, MISSED, NEVER_GRASPED, NEVER_LET_GO, OTHER, count_endings, effort_summary, evaluations_of,
    learning_curve, live_episodes, with_endings,
)
from live_imitation.session_manifest import read_manifest  # noqa: E402
from live_imitation.table_objects import load_geometry  # noqa: E402

# Colours: one per thing, the same in every panel. Text is always ink, never a series colour.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ROLE = {"practice": "#257de0", "test": "#f47230", None: "#9c9c9c"}
DEMO = "#9dc8f7"   # a demonstration episode: the same blue, lighter
ENDED = [(IN_TRAY, "#00b894"), (MISSED, "#f2a600"), (DROPPED, "#6a4ce2"), (NEVER_LET_GO, "#ee7fac"),
         (NEVER_GRASPED, "#9c9c9c"), (LEFT_ON_TABLE, "#c2c2c2"), (OTHER, "#e7e7e7")]


def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=26)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def _empty(ax, title: str, why: str) -> None:
    _style(ax, title)
    ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    ax.text(0.5, 0.5, why, ha="center", va="center", fontsize=9, color=INK2, transform=ax.transAxes)


def _pct_axis(ax) -> None:
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])


def draw_effort(ax, rows: list[dict], demos: int) -> None:
    title = "Share of each episode driven by the person"
    if not rows:
        return _empty(ax, title, "no live episodes in this session")
    _style(ax, title, "ticks with the person in control")
    x = [r["episode_id"] for r in rows]
    seen = 0
    for r in rows:
        is_demo = seen < demos and r["outcome_y"] == 1
        seen += is_demo
        ax.bar(r["episode_id"], 100 * r["human_share"], width=0.7, color=DEMO if is_demo else ROLE["practice"],
               edgecolor="white", linewidth=1, hatch=None if r["outcome_y"] else "///")
        if r["human_share"] == 0:
            ax.text(r["episode_id"], 2, "0%", ha="center", fontsize=8, color=INK)   # no takeover at all: say so
    ax.set_xticks(x, [f"{r['episode_id']}\n{r['spot'] or ''}" for r in rows])
    ax.set_xlabel("episode, and the spot it started from", fontsize=9, color=INK2)
    _pct_axis(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=DEMO), plt.Rectangle((0, 0), 1, 1, color=ROLE["practice"])]
    labels = ["demonstration", "network drives, person corrects"]
    if any(r["outcome_y"] == 0 for r in rows):
        handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, hatch="///"))
        labels.append("marked as failed")
    ax.legend(handles, labels, fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, labelcolor=INK2)


def draw_curve(ax, curve: list[dict]) -> None:
    title = "Success with no help, as the network sees more episodes"
    if not curve:
        return _empty(ax, title, "no evaluations of this session yet\n(run_live.py --eval <session or snapshot>)")
    _style(ax, title, "tries that ended in the tray")
    ends = {role: 100 * curve[-1][role]["rate"] for role in ("practice", "test") if role in curve[-1]}
    close = len(ends) == 2 and abs(ends["practice"] - ends["test"]) < 9          # end labels would sit on each other
    nudge = {"practice": 9, "test": -9} if close and ends["practice"] >= ends["test"] else {"practice": -9, "test": 9} if close else {}
    for offset, role in ((-0.12, "practice"), (0.12, "test")):
        pts = [(p["after_episode"] + offset, p[role]) for p in curve if role in p]
        if not pts:
            continue
        xs, rate = [p[0] for p in pts], [100 * p[1]["rate"] for p in pts]
        low, high = [100 * p[1]["low"] for p in pts], [100 * p[1]["high"] for p in pts]
        ax.vlines(xs, low, high, color=ROLE[role], linewidth=1.5, alpha=0.45)
        ax.plot(xs, rate, color=ROLE[role], linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                clip_on=False, zorder=3)
        ax.annotate(f"{role} spots  {pts[-1][1]['successes']}/{pts[-1][1]['tries']}", (xs[-1], rate[-1]),
                    xytext=(12, nudge.get(role, 0)), textcoords="offset points", va="center", fontsize=8, color=INK)
    ticks = [p["after_episode"] for p in curve]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(0, max(ticks) * 1.35 + 1)
    ax.set_xlabel("episodes before the network was saved (thin lines: plausible range)", fontsize=9, color=INK2)
    _pct_axis(ax)


RATE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]   # one hue, light to dark: 0% to 100%


def draw_map(ax, summary: dict | None, tries: list[dict], label: str, layout: Layout | None) -> None:
    """The table from above, as the overhead camera and the placement guide show it: the arm is at the bottom."""
    title = f"Where it succeeded ({label})"
    if not summary or layout is None:
        return _empty(ax, title, "no evaluation yet" if not summary else "the layout used is not recorded")
    _style(ax, title)
    ax.grid(False)
    grid = load_geometry()["grid"]
    cell, cols, rows = grid["cell_mm"], grid["cols"], grid["rows"]
    for i in range(cols + 1):
        ax.plot([i * cell] * 2, [0, rows * cell], color=GRID, linewidth=1, zorder=1)
    for j in range(rows + 1):
        ax.plot([0, cols * cell], [j * cell] * 2, color=GRID, linewidth=1, zorder=1)
    for i in range(cols):
        ax.text((i + 0.5) * cell, -9, "ABCDEFGH"[i], ha="center", va="center", fontsize=8, color=INK2)
    for j in range(rows):
        ax.text(-9, (j + 0.5) * cell, str(j + 1), ha="center", va="center", fontsize=8, color=INK2)

    for goal in layout.goals:
        (gx, gy), (gw, gh) = goal.centre_mm, goal.size_mm
        ax.add_patch(plt.Rectangle((gx - gw / 2, gy - gh / 2), gw, gh, facecolor="#f4f4f4", edgecolor=INK2, linewidth=1.2, zorder=2))
        ax.text(gx, gy, goal.name, ha="center", va="center", fontsize=9, color=INK2, zorder=3)

    half = cell / 2 - 3
    for spot in layout.spots:
        c = summary["by_spot"].get(spot.name)
        x, y = spot.centre_mm
        if c is None:      # in the layout but not tried
            ax.add_patch(plt.Rectangle((x - half, y - half), 2 * half, 2 * half, facecolor="none", edgecolor=AXIS, linewidth=1, linestyle=":", zorder=2))
            ax.text(x, y, spot.name, ha="center", va="center", fontsize=8, color=INK2, zorder=4)
            continue
        step = int(round(c["rate"] * (len(RATE_RAMP) - 1)))
        test = spot.role == "test"
        ax.add_patch(plt.Rectangle((x - half, y - half), 2 * half, 2 * half, facecolor=RATE_RAMP[step], zorder=2,
                                   edgecolor=ROLE["test"] if test else "white", linewidth=2.5 if test else 1))
        ink = "#ffffff" if step >= 3 else INK
        ax.text(x, y - 9, f"{c['successes']}/{c['tries']}", ha="center", va="center", fontsize=11, color=ink, zorder=5)
        ax.text(x - half + 3, y + half - 3, spot.name, ha="left", va="top", fontsize=7, color=ink, zorder=5)

    left = [t["verdict"]["measured"]["object_mm"] for t in tries
            if t["verdict"]["where"] == ON_TABLE and t["verdict"]["measured"].get("object_mm")]
    if left:
        ax.scatter([p[0] for p in left], [p[1] for p in left], s=42, color="#f2a600", edgecolor="white", linewidth=1.5, zorder=6)

    ax.text(55, -34, "arm", ha="center", va="center", fontsize=8, color=INK2)
    ax.plot([-20, 130], [-24, -24], color=AXIS, linewidth=1)
    ax.set_xlim(-20, cols * cell + 20)
    ax.set_ylim(-42, rows * cell + 4)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.set_xticks([]), ax.set_yticks([])
    ax.spines["bottom"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=RATE_RAMP[0]), plt.Rectangle((0, 0), 1, 1, color=RATE_RAMP[-1]),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=ROLE["test"], linewidth=2),
               plt.Line2D([], [], marker="o", linestyle="", color="#f2a600", markeredgecolor="white", markersize=7)]
    ax.legend(handles, ["no tries succeeded", "all succeeded", "test-only spot", "where a failed try left the cube"], fontsize=8,
              frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), ncol=1, labelcolor=INK2, labelspacing=1.0)


def draw_endings(ax, tries: list[dict], label: str) -> None:
    title = f"How the tries ended ({label})"
    if not tries:
        return _empty(ax, title, "no evaluation yet")
    _style(ax, title)
    ax.grid(False)
    roles = [r for r in ("practice", "test") if any(t["role"] == r for t in tries)]
    for row, role in enumerate(roles):
        mine = [t for t in tries if t["role"] == role]
        left = 0
        for name, colour in ENDED:
            n = sum(t["ending"] == name for t in mine)
            if n:
                ax.barh(row, n, left=left, height=0.5, color=colour, edgecolor="white", linewidth=2)
                ax.text(left + n / 2, row, str(n), ha="center", va="center", fontsize=9, color="#ffffff" if name == DROPPED else INK)
                left += n
    ax.set_yticks(range(len(roles)), [f"{r} spots" for r in roles])
    ax.set_ylim(len(roles) - 0.4, -0.6)
    ax.set_xlabel("tries; grasps are read from the gripper's position and load", fontsize=8, color=INK2, loc="left")
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    present = [(name, c) for name, c in ENDED if any(t["ending"] == name for t in tries)]
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in present], [name for name, _ in present], fontsize=8,
              frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=2, labelcolor=INK2)
    left_on_table = [t["verdict"]["measured"] for t in tries if t["verdict"]["where"] == ON_TABLE and t["verdict"]["measured"]]
    if left_on_table:
        untouched = sum(m.get("moved_mm", 99) < 10 for m in left_on_table)
        ax.text(0.0, 1.0, f"Of the {len(left_on_table)} left on the table, {untouched} had moved less than 10 mm from the start.",
                fontsize=8, color=INK2, transform=ax.transAxes, va="bottom")


def build(session: Path, sessions_root: Path | None = None) -> dict:
    session = Path(session).resolve()
    manifest = read_manifest(session) or {}
    is_evaluation = bool((manifest.get("settings") or {}).get("eval_from"))
    summary_path = session / "session_summary.json"
    demos = json.loads(summary_path.read_text()).get("lock_after_episodes", 2) if summary_path.exists() else 2

    if is_evaluation:
        rows, effort = [], None
        tries = with_endings(session, read_tries(session))
        evaluations = [{"session": session.name, "after_episode": None, "tries": tries, "summary": summarize(tries)}] if tries else []
        curve, final_label = [], f"of {evaluated_name(manifest['settings']['eval_from'])}"
    else:
        rows = live_episodes(session)
        effort = effort_summary(rows, demos) if rows else None
        evaluations = evaluations_of(session, sessions_root)
        curve = learning_curve(evaluations, final_episode=max((r["episode_id"] for r in rows), default=0))
        final_label = "final network"
    finals = [e for e in evaluations if e["after_episode"] is None] or evaluations[-1:]
    final_tries = [t for e in finals for t in e["tries"]]
    if finals and finals[0]["after_episode"] is not None:
        final_label = f"network after episode {finals[0]['after_episode']}"
    final_summary = summarize(final_tries) if final_tries else None

    git = manifest.get("git") or {}
    code = (git.get("short") or "unknown code") + (" + uncommitted changes" if git.get("uncommitted") else "")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), facecolor="white")
    fig.suptitle(f"{session.name}   purpose: {manifest.get('purpose', 'not recorded')}   code: {code}   "
                 f"layout: {(manifest.get('layout') or {}).get('name') or 'not recorded'}", x=0.04, ha="left", fontsize=10, color=INK2)
    draw_effort(axes[0, 0], rows, demos) if not is_evaluation else _empty(axes[0, 0], "Share of each episode driven by the person", "this is an evaluation: the person never drives")
    draw_curve(axes[0, 1], curve) if not is_evaluation else _empty(axes[0, 1], "Success as the network sees more episodes", "report the live session to see its curve")
    # The layout as the evaluation used it (its session keeps a copy), else the live session's own copy.
    root = Path(sessions_root) if sessions_root else session.parent
    copies = [root / e["session"] / "layout.json" for e in finals] + [session / "layout.json"]
    layout = next((Layout.load(c) for c in copies if c.exists()), None)
    draw_map(axes[1, 0], final_summary, final_tries, final_label, layout)
    draw_endings(axes[1, 1], final_tries, final_label)
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.95), h_pad=3, w_pad=3)
    fig.savefig(session / "report.png", dpi=130)
    plt.close(fig)

    report = {
        "session": session.name, "purpose": manifest.get("purpose"), "code": code, "human_effort": effort, "episodes": rows,
        "learning_curve": curve, "final_evaluation": final_summary,
        "corrected_by_hand": [{"try": t["index"], "spot": t["spot"], "success": t["success"], "why": t["corrected"]} for t in final_tries if "corrected" in t], "final_endings": count_endings(final_tries),
        "final_tries": [{k: t[k] for k in ("index", "spot", "role", "ended_by", "seconds", "success", "ending", "grasp_stage", "holds")} | {"verdict": t["verdict"]} for t in final_tries],
        "evaluations": [{k: e[k] for k in ("session", "after_episode", "summary")} for e in evaluations],
    }
    (session / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session", type=Path)
    ap.add_argument("--sessions-root", type=Path, default=None, help="where to look for evaluations (default: next to the session)")
    args = ap.parse_args()
    report = build(args.session, args.sessions_root)
    e = report["human_effort"]
    print(f"{report['session']}  purpose={report['purpose']}  code={report['code']}")
    if e:
        print(f"  Episodes: {e['episodes']} ({e['demonstration_episodes']} demonstrations, {e['demonstration_seconds']} s of driving)")
        print(f"  Corrections while the network drove: {e['correction_seconds']} s over {e['live_episodes']} episodes "
              f"({e['takeovers']} takeovers, typical {e['takeover_seconds_median']} s, {e['episodes_without_takeover']} episodes with none)")
        print(f"  Human control per success: {e['correction_seconds_per_success']} s   share of live time: {e['human_share_live']}")
        if e["reviewed_episodes"]:
            print(f"  Reviews: {e['review_seconds']} s over {e['reviewed_episodes']} episodes (typical {e['review_seconds_median']} s), "
                  f"adding {e['learned_network_seconds']} s of the network's own driving to learn from")
            print(f"  Human time per success, driving plus reviewing: {e['human_seconds_per_success']} s")
    for point in report["learning_curve"]:
        parts = [f"{role} {point[role]['successes']}/{point[role]['tries']}" for role in ("practice", "test") if role in point]
        print(f"  After {point['after_episode']} episodes, no help: {', '.join(parts)}")
    f = report["final_evaluation"]
    if f and not report["learning_curve"]:
        print(f"  Evaluation: {f['all']['successes']}/{f['all']['tries']} (plausible range {f['all']['low']:.0%} to {f['all']['high']:.0%})")
    for c in report["corrected_by_hand"]:
        print(f"  Corrected by hand: try {c['try']} ({c['spot']}) counted as {'a success' if c['success'] else 'a failure'}: {c['why']}")
    if report["final_endings"]:
        print("  How the tries ended: " + ", ".join(f"{n} {name}" for name, n in report["final_endings"].items()))
    if e and e.get("grasps_lost"):
        print(f"  Grasps lost during the live episodes (the cube slipped out of the gripper): {e['grasps_lost']}")
    print(f"  Graphs: {args.session.resolve() / 'report.png'}")


if __name__ == "__main__":
    main()
