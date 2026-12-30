"""Aggregate summary of the H1 human check (300 blinded clips) for the ICWM draft. CPU only, standard library.

Per item the consensus is the strict majority of the raters who finished (both Yes with 2 raters, 2 or 3 Yes with 3).
Shares by pair stratum (candidate, near miss, far, all) carry Wilson 95% intervals; the occlusion share is also given per
pair box-overlap bin (render.pair_mean_iou of the private blinded manifest: 0, below the split, at or above it).
Agreement per question: Fleiss kappa of all raters, Cohen kappa (one value for 2 raters, one per rater pair for 3), and
the number of items on which every rater gave the same answer. The output holds aggregates only, never clip keys.

It replaces the scratch scripts that wrote h1_rater1_summary.json (Sun Dec 27 2026) and h1_raters12_summary.json
(Mon Dec 28 2026); run on the 2-rater export it reproduces the latter.

Inputs: --answers, a human-rating-yesno/v5 export (rounds, raters[{rater, answers[{item_id, answers, practice}]}]);
--manifest, data/human_check_v1_local/manifest_private_blinded.json (stratum and pair IoU per page id); --kit, the
rating page kit (question texts and the planned raters); --iou-split from configs/human_label_check.yaml
(analysis.occlusion_iou_split); --read-at, when the answers were read from the rating page database.

USAGE (repo root):
    /workspace/.venv_tools/bin/python -I src/utils/human_check_v1_summary.py \\
        --answers data/human_check_v1_local/h1_answers_raters123_20261229.json --round H1 \\
        --manifest data/human_check_v1_local/manifest_private_blinded.json \\
        --kit data/human_check_v1_local/rounds_kit/kit.json --iou-split 0.5 \\
        --read-at "Tue Dec 29 2026 8:05 PM PST" \\
        --out overleaf/v7_ICWM_2027/release/human_check_v1/h1_raters123_summary.json \\
        2>&1 | tee logs/human_check_v1_summary_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import itertools
import json
import sys
from statistics import NormalDist

STRATA = ("candidate", "near_negative", "far_negative")
ORDER = ("real", "occluded", "interact")  # key order of the summary (the page asks real, interact, occluded)


def wilson(k: int, n: int, z: float):
    if n == 0:
        raise ValueError("Wilson interval of an empty group")
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    # the bounds lie in [0, 1]; clamping only removes float error such as -1e-17 at k = 0 (printed -0.0)
    return [round(100 * max(mid - half, 0.0), 1), round(100 * min(mid + half, 1.0), 1)]


def fleiss(yes_counts, m: int) -> float:
    n = len(yes_counts)
    p_yes = sum(yes_counts) / (n * m)
    p_i = [(y * (y - 1) + (m - y) * (m - y - 1)) / (m * (m - 1)) for y in yes_counts]
    pe = p_yes ** 2 + (1 - p_yes) ** 2
    if pe == 1:
        raise ValueError("Fleiss kappa is undefined when every rating is the same answer")
    return (sum(p_i) / n - pe) / (1 - pe)


def cohen(a, b) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe == 1:
        raise ValueError("Cohen kappa is undefined when both raters give one answer to every item")
    return (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--answers", required=True)
    ap.add_argument("--round", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--kit", required=True)
    ap.add_argument("--iou-split", type=float, required=True)
    ap.add_argument("--read-at", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    exp = json.load(open(a.answers))
    if exp.get("format") != "human-rating-yesno/v5":
        sys.exit(f"FATAL: {a.answers} is {exp.get('format')}, expected human-rating-yesno/v5")
    rnd = exp["rounds"][a.round]
    items = list(rnd["item_ids"])
    qs = [q for q in ORDER if q in rnd["questions"]]
    if sorted(qs) != sorted(rnd["questions"]):
        sys.exit(f"FATAL: round {a.round} asks {rnd['questions']}, this summary knows {ORDER}")
    kit = json.load(open(a.kit))
    labels = {q["key"]: q["label"] for q in kit["questions"]}
    man = {it["id"]: it for it in json.load(open(a.manifest))["items"]}
    if set(items) != set(man):
        sys.exit(f"FATAL: round {a.round} items and manifest ids differ ({len(set(items) ^ set(man))} ids)")

    raters, ans = [], {}
    for r in exp["raters"]:
        got = {x["item_id"]: x["answers"] for x in r["answers"] if not x.get("practice") and x["item_id"] in man}
        if not got:
            continue
        if set(got) != set(items):
            sys.exit(f"FATAL: {r['rater']} answered {len(got)} of {len(items)} items; summarize finished raters only")
        for iid, x in got.items():
            for q in qs:
                if x.get(q) not in ("yes", "no"):
                    sys.exit(f"FATAL: {r['rater']} {iid} {q} = {x.get(q)!r}")
        raters.append(r["rater"])
        ans[r["rater"]] = {iid: {q: got[iid][q] == "yes" for q in qs} for iid in items}
    m = len(raters)
    if m < 1:
        sys.exit("FATAL: no rater finished the round")
    need = m // 2 + 1  # strict majority
    cons = {iid: {q: sum(ans[r][iid][q] for r in raters) >= need for q in qs} for iid in items}
    z = NormalDist().inv_cdf(0.975)

    def block(ids):
        out = {"n": len(ids)}
        for q in qs:
            k = sum(cons[i][q] for i in ids)
            out[q] = {"yes": k, "pct": round(100 * k / len(ids), 1), "ci95": wilson(k, len(ids), z)}
        return out

    agreement = {}
    for q in qs:
        cols = {r: [ans[r][i][q] for i in items] for r in raters}
        ent = {"fleiss_kappa": round(fleiss([sum(cols[r][j] for r in raters) for j in range(len(items))], m), 3)} if m > 1 else {}
        if m == 2:
            ent["cohen_kappa"] = round(cohen(cols[raters[0]], cols[raters[1]]), 3)
        elif m > 2:
            ent["cohen_kappa"] = {f"{x}-{y}": round(cohen(cols[x], cols[y]), 3) for x, y in itertools.combinations(raters, 2)}
        ent["same_answer"] = sum(len({ans[r][i][q] for r in raters}) == 1 for i in items)
        agreement[q] = ent

    split = a.iou_split
    bins = {"iou=0": lambda v: v == 0, f"0<iou<{split:g}": lambda v: 0 < v < split, f"iou>={split:g}": lambda v: v >= split}
    overlap = {}
    for name, test in bins.items():
        ids = [i for i in items if test(man[i]["render"]["pair_mean_iou"])]
        k = sum(cons[i]["occluded"] for i in ids)
        overlap[name] = {"n": len(ids), "occluded_yes": k, "pct": round(100 * k / len(ids), 1), "ci95": wilson(k, len(ids), z)}

    rule = {1: "the one rater's answer", 2: "both Yes with 2", 3: "2 or 3 Yes with 3"}[m] if m <= 3 else f"{need} of {m} Yes"
    who = {1: "rater 1", 2: "raters 1 and 2", 3: "raters 1, 2 and 3"}.get(m, f"{m} raters")
    summary = {
        "what": f"{a.round} human check ({len(items)} blinded clips), {who} of {len(kit['raters'])}: strict majority Yes, by pair stratum",
        "source": f"rating page database (answers/<owner>/items, round {a.round}, practice items dropped), read {a.read_at}; "
                  "strata and pair IoU from the private blinded manifest",
        "questions": {q: labels[q] for q in qs},
        "raters": raters,
        "raters_done": m,
        "raters_planned": len(kit["raters"]),
        "n_items": len(items),
        "consensus": f"strict majority of the raters done ({rule})",
        "interval": "Wilson 95%",
        "agreement": agreement,
        "all_three_same": sum(all(len({ans[r][i][q] for r in raters}) == 1 for q in qs) for i in items),
        "by_stratum": {**{s: block([i for i in items if man[i]["stratum"] == s]) for s in STRATA}, "all": block(items)},
        "occluded_by_pair_box_overlap": overlap,
    }
    if sum(summary["by_stratum"][s]["n"] for s in STRATA) != len(items):
        sys.exit("FATAL: an item has a stratum outside candidate, near_negative and far_negative")
    with open(a.out, "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    print(f"wrote {a.out}: {m} raters, {len(items)} items")
    for q in qs:
        print(f"  {q:9s} kappa {agreement[q]}  majority yes {summary['by_stratum']['all'][q]['yes']}")


if __name__ == "__main__":
    main()
