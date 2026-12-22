"""Round 22 (12/22): sum the 5-episode chunks per test and apply the thresholds fixed at 16:30, before any candidate result."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _v5x_judge_1222 import episodes, same, official, Q
N = {"dpos": 20, "dwA": 30, "rel": 20, "dwB": 40, "light": 20}


def get(m, t):
    d = {}
    for c in range(N[t] // 5):
        for i, e in episodes(f"r22_{m}_{t}_p{c}"):
            assert i not in d, (m, t, i)
            d[i] = e
    return d


def main():
    M, C = ({t: get(m, t) for t in N} for m in ("mlock", "ft"))
    ok = lambda d, f=lambda e: e["status"] == "succeeded": sum(map(f, d.values()))
    # thresholds tied to M_lock only become stricter, and only once its baseline is complete
    full = lambda t: len(M[t]) == N[t]
    need = {"dpos": 15, "dwA": max(25, ok(M["dwA"]) + 3 if full("dwA") else 0), "official": 17,
            "strict": max(14, ok(M["rel"]) - 1 if full("rel") else 0), "dwB": 34,
            "light": max(15, ok(M["light"]) - 1 if full("light") else 0)}
    rows, dead, done = [], False, True
    for name, t, f in (("dpos", "dpos", None), ("dwA", "dwA", None), ("official", "rel", official), ("strict", "rel", None),
                       ("dwB", "dwB", None), ("light", "light", None)):
        a = (f,) if f else ()
        m, c = ok(M[t], *a), ok(C[t], *a)
        fail = len(C[t]) - c
        st = "FAIL" if fail > N[t] - need[name] else "PASS" if c >= need[name] and (t not in ("dwA", "rel", "light") or full(t)) else "..."
        dead |= st == "FAIL"; done &= st == "PASS"
        rows.append(f"{name:8s} need {need[name]}/{N[t]}  M_lock {m}/{len(M[t])}  candidate {c}/{len(C[t])}  {st}")
    print("\n".join(rows))
    for t in N:
        bad = [i for i, e in C[t].items() if i in M[t] and not same(e, M[t][i])]
        dup = len({str(e["factors"]["object_position"]) for e in C[t].values()}) != len(C[t])
        if bad or dup: print("!! LAYOUT PROBLEM", t, bad, "duplicate" if dup else "")
    print("VERDICT", "FAIL -> M_lock" if dead else "PASS -> candidate" if done else "undecided")


main()
