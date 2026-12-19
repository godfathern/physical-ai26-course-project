"""Summarize a throw trace (G10_THROW_TRACE, branch swing-toy): one block of lines per throw.

For every throw it reports, phase by phase, where the block was and whether it was in the hand, so a
failed throw can be traced to the step where it went wrong:

    grasp   fingers at the end of the grasp phase (0.04 = open, ~0.0 = closed on nothing)
    lift    block height gain during the lift, and whether the fingers are closed on it
    windup  block height at the end of the wind-up (about 1.4-1.6 m world when held overhead)
    swing   peak block speed, release step, predicted vs box distance
    flight  where the block came to rest, and its distance from the robot base along the throw

Usage:
    python tools/throw_trace_summary.py outputs/throw_trace.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

ROBOT_BASE_XY = (3.3, 0.35)  # toy-blocks robot base (env cfg: scene.robot.init_state.pos)


def _speed(row) -> float:
    return math.sqrt(sum(v * v for v in row["vel"]))


def summarize(rows: list[dict]) -> list[str]:
    by_throw: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_throw[row["throw"]][row["phase"]].append(row)

    out = []
    for t in sorted(by_throw):
        ph = by_throw[t]
        block = next(iter(next(iter(ph.values()))))["block"]
        out.append(f"throw {t} ({block})")
        if ph.get("grasp"):
            g = ph["grasp"][-1]
            out.append(f"  grasp : fingers {g.get('fingers')} | block z {g['pos'][2]:.3f}")
        if ph.get("lift"):
            first, last = ph["lift"][0], ph["lift"][-1]
            gain = last["pos"][2] - first["pos"][2]
            fingers = last.get("fingers")
            # Fingers closed on the block stay apart by its width (~1.5 cm each); closed on nothing: ~0.
            in_hand = min(fingers) > 0.005 if fingers else gain > 0.05
            held = "HELD" if in_hand and gain > 0.05 else "NOT IN HAND (grasp missed or slipped)"
            out.append(
                f"  lift  : block z {first['pos'][2]:.3f} -> {last['pos'][2]:.3f} ({gain:+.3f} m) {held}"
                f" | hand z {last.get('hand', [0, 0, float('nan')])[2]:.3f}"
            )
        if ph.get("windup"):
            last = ph["windup"][-1]
            out.append(
                f"  windup: block {last['pos']} | hand {last.get('hand')} | fingers {last.get('fingers')}"
            )
        if ph.get("swing"):
            sw = ph["swing"]
            rel = next((r for r in sw if r.get("released")), None)
            vmax = max(_speed(r) for r in sw)
            if rel is None:
                out.append(f"  swing : peak speed {vmax:.2f} m/s, never released")
            else:
                out.append(
                    f"  swing : peak speed {vmax:.2f} m/s | released at step {rel['step']}, speed {_speed(rel):.2f} m/s,"
                    f" pos {rel['pos']} | predicted {rel.get('d_land')} vs box {rel.get('d_box')}"
                )
        if ph.get("flight"):
            end = ph["flight"][-1]["pos"]
            d = math.hypot(end[0] - ROBOT_BASE_XY[0], end[1] - ROBOT_BASE_XY[1])
            out.append(f"  flight: came to rest at {end}, {d:.3f} m from the robot base")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", help="JSON-lines file written with G10_THROW_TRACE")
    args = parser.parse_args()
    with open(args.trace) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    print("\n".join(summarize(rows)))


if __name__ == "__main__":
    main()
