"""12/22: sums the 10-episode chunks of each v5x selection test and applies the UNCHANGED thresholds.

Why chunks: at 12-17 min per episode one 40-episode test cannot finish before the evening deadline. Block positions and
light depend only on (seed, episode id), so episodes 0-9, 10-19, ... can run in separate processes. This script also
proves that for every finished episode: its positions and light must equal M_lock's episode with the same id.
A stop is requested only when the summed failures already make a threshold unreachable, so it never changes a verdict.
Usage: python3 tools/_v5x_judge_1222.py   (prints the table, writes logs/q20/cancel/<TAG> files)
"""
import json, os, re
Q = "logs/q20"
# test -> (episodes, failures that make the threshold unreachable, M_lock reference tag)
T = {"dpos": (20, 6, "dpos_Bs2c160"), "dw97": (30, 6, "dw97_Bs2c160"), "rel43": (20, 7, "rel43_Bs2c160"),
     "dw95": (40, 7, "dw95_Bs2c160"), "dlight43": (20, 6, "dlight43_Bs2c160")}


def episodes(tag):
    """[(true episode id, record)] of the latest attempt written to this tag's log."""
    try:
        s = open(f"logs/_eval15_{tag}.log", errors="ignore").read()
    except OSError:
        return []
    p = re.findall(r"outputs/rollout/[\w-]+\.jsonl", s)
    if not p or not os.path.exists(p[-1]):
        return []
    m = re.search(r"DIAG replay episode ids = \[([\d, ]+)\]", s)
    ids = [int(x) for x in m[1].split(",")] if m else None
    out = []
    for line in open(p[-1]):
        try:
            e = json.loads(line)
        except ValueError:
            continue  # half-written last line
        if e.get("type") == "episode":
            out.append((ids[e["episode"]] if ids else e["episode"], e))
    return out


def same(a, b):
    return all(a["factors"].get(k) == b["factors"].get(k) for k in ("object_position", "lighting"))


def official(e):
    return ((e["factors"].get("diag") or {}).get("official_first_step", -1)) >= 0


def main():
    os.makedirs(f"{Q}/cancel", exist_ok=True)
    ref = {t: dict(episodes(r)) for t, (_, _, r) in T.items()}
    for t in T:
        for i, e in episodes(f"chk_{t}"):
            print(f"check {t} ep{i}: layout+light {'SAME' if same(e, ref[t][i]) else 'DIFFERENT'} as M_lock;"
                  f" outcome {e['status']} (12/18 run: {ref[t][i]['status']})")
    for k in "1234":
        c = f"v5xs{k}"
        res, dead12, dead34 = [], False, False
        for t, (n, fmax, _) in T.items():
            eps = [x for j in range(n // 10) for h in ("", "a", "b") for x in episodes(f"{t}_{c}_p{j}{h}")]
            assert len({i for i, _ in eps}) == len(eps), f"{t} {c}: an episode was counted twice"
            ok = sum(e["status"] == "succeeded" for _, e in eps)
            bad = sum(not same(e, ref[t][i]) for i, e in eps)
            fail = len(eps) - ok
            out = fail >= fmax
            txt = f"{t} {ok}/{len(eps)}"
            if t == "rel43":
                off = sum(official(e) for _, e in eps)
                out = out or len(eps) - off >= 4  # official needs >= 17/20
                txt += f" (official {off})"
            if bad:
                txt += f" !!{bad} LAYOUT MISMATCH"
            if out:
                txt += " FAIL"
            elif len(eps) == n:
                txt += " PASS"
            res.append(txt)
            if out and t in ("dpos", "dw97"):
                dead12 = True
            elif out:
                dead34 = True
        print(f"{c}: " + " | ".join(res))
        # dw97 of a candidate that failed only stage 3/4 keeps running: it still decides which candidate is "best".
        for t, (n, _, _) in T.items():
            if dead12 or (dead34 and t not in ("dpos", "dw97")):
                for j in range(n // 10):
                    for h in ("", "a", "b"):
                        open(f"{Q}/cancel/{t}_{c}_p{j}{h}", "w").close()
        if os.path.isdir(f"{Q}/todo"):
            for f in os.listdir(f"{Q}/todo"):  # not started yet: just take it out of the queue
                tag = f.split("_", 2)[-1]
                if os.path.exists(f"{Q}/cancel/{tag}"):
                    os.rename(f"{Q}/todo/{f}", f"{Q}/stopped/{f}.skipped")


def split_waiting():
    """Cut not-yet-started dw95/dlight43 chunks into 2 x 5 episodes (same ids), so the last stage finishes sooner."""
    for f in sorted(os.listdir(f"{Q}/todo")):
        if not re.search(r"(dw95|dlight43)_v5xs\d_p\d$", f):
            continue
        hold = f"{Q}/hold/{f}"
        try:
            os.rename(f"{Q}/todo/{f}", hold)  # atomic: a worker can no longer take it
        except FileNotFoundError:
            continue
        s = open(hold).read()
        ids = re.search(r"--episode_ids ([\d,]+)", s)[1].split(",")
        tag = re.search(r"TAG=(\w+);", s)[1]
        assert len(ids) == 10 and "R=10;" in s
        for h, part in (("a", ids[:5]), ("b", ids[5:])):
            t = s.replace(f"TAG={tag};", f"TAG={tag}{h};").replace("R=10;", "R=5;").replace(",".join(ids), ",".join(part))
            with open(f"{Q}/hold/{f}{h}.new", "w") as o:
                o.write(t)
            os.rename(f"{Q}/hold/{f}{h}.new", f"{Q}/todo/{f}{h}")
        os.remove(hold)


if __name__ == "__main__":
    split_waiting()
    main()
