"""Score the human validation of the automatic road-user and interaction labels. CPU only.

Inputs: the rater answers exported from the private rating Artifact (owner panel "Export answers (JSON)", or the same
shape assembled from ArtifactData reads of answers/<rater>/items), the private sampling manifest written by
src/utils/human_label_kit.py build (strata, design weights, population counts; never shown to raters) and
configs/human_label_check.yaml (category groups, bootstrap settings).

Computes, with item-level bootstrap 95% intervals (BCa, analysis.n_boot resamples, stratified by sampling cell):
  agreement    Krippendorff alpha (nominal; missing ratings allowed) and Fleiss kappa (items rated by every rater)
               for: the interaction answer (yes / no / uncertain), the same with uncertain as missing, what the
               pair boxes sit on, presence of each listed road-user group, added (missed) groups, and each
               interaction kind.
  consensus    per item, strict majority of the raters who rated it ("uncertain" can win); ties are
               "ambiguous". Every item that is not a yes or no majority is kept: precision is reported with ambiguous counted as not confirmed
               (strict), as confirmed (lenient), and dropped (decided items only).
  precision    of the automatic interaction candidates against the consensus, plain and design-weighted
               (cluster-sampling weights from the manifest), overall and per crowd-density level.
  recall       detection-conditional: over all pairs of DETECTED road users that share the mining window
               (missed detections are outside its scope). Estimated as T_cand / (T_cand + T_near + T_far) with
               T_s = sum of design weight x consensus-yes over the sampled items of stratum s. Reported only when
               every negative stratum was sampled and carries weights (the field "valid" says so).
  road users   per listed group: share judged present by consensus; share of items where a majority added a
               group the system missed.
  boxes        consensus on what the red / blue boxes sit on, and how often a near-duplicate pair (box IoU > 0.5)
               is called the same road user.

USAGE:
    python -u src/utils/human_label_check.py --answers data/human_label_check/human_label_answers.json \\
        --manifest data/human_label_check/kit/manifest_private.json --config configs/human_label_check.yaml \\
        --out overleaf/v4_AAAI_workshop/common/results/human_label_check.json \\
        2>&1 | tee logs/human_label_check_$(date +%Y%m%d_%H%M%S).log
"""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import norm

INTERACTION = ("yes", "no", "uncertain")
BOXES = ("distinct", "same", "off", "unsure")
PRESENCE = ("present", "absent", "unsure")
KINDS = ("yield", "cross", "pass", "together", "other", "unclear")
STRATA = ("candidate", "near_negative", "far_negative")


# ── bootstrap over items (additive statistics) ───────────────────────────────

def boot_counts(groups: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_items) resample counts, items resampled with replacement inside each group."""
    C = np.zeros((n_boot, len(groups)), dtype=np.int32)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        C[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=n_boot)
    return C


def bca(X: np.ndarray, stat, C: np.ndarray, ci: float) -> dict:
    """BCa interval for stat(sum of item feature rows). X: (n_items, d); stat maps (..., d) -> (...)."""
    theta = float(stat(X.sum(0)))
    if not np.isfinite(theta):
        return {"value": None, "ci95": None, "note": "undefined on the full sample"}
    boots = stat(C @ X)
    ok = np.isfinite(boots)
    boots = boots[ok]
    if boots.size == 0 or np.all(boots == boots[0]):
        return {"value": theta, "ci95": [theta, theta], "n_boot_valid": int(boots.size), "note": "no spread"}
    jack = stat(X.sum(0)[None, :] - X)
    jack = jack[np.isfinite(jack)]
    z0 = norm.ppf(np.clip(np.mean(boots < theta) + 0.5 * np.mean(boots == theta), 1e-6, 1 - 1e-6))
    dj = jack.mean() - jack
    den = 6.0 * np.sum(dj ** 2) ** 1.5
    acc = float(np.sum(dj ** 3) / den) if den > 0 else 0.0
    zs = norm.ppf([(1 - ci) / 2, 1 - (1 - ci) / 2])
    adj = norm.cdf(z0 + (z0 + zs) / (1 - acc * (z0 + zs)))
    lo, hi = np.quantile(boots, adj)
    return {"value": theta, "ci95": [float(lo), float(hi)], "n_boot_valid": int(boots.size)}


def ratio(S):
    with np.errstate(invalid="ignore", divide="ignore"):
        return S[..., 0] / S[..., 1]


# ── agreement coefficients as additive per-item sums ─────────────────────────

def unit_counts(values: list, cats: tuple) -> np.ndarray:
    """Category counts of one unit's ratings (None = missing)."""
    v = np.zeros(len(cats))
    for x in values:
        if x is not None:
            v[cats.index(x)] += 1
    return v


def alpha_features(units_by_item: list, k: int) -> np.ndarray:
    """Per item: [sum_u (m_u^2 - sum_c n_uc^2)/(m_u-1), sum_u m_u, sum_u n_uc (k)] over pairable units (m_u >= 2)."""
    F = np.zeros((len(units_by_item), 2 + k))
    for i, units in enumerate(units_by_item):
        for n in units:
            m = n.sum()
            if m < 2:
                continue
            F[i, 0] += (m * m - np.sum(n * n)) / (m - 1)
            F[i, 1] += m
            F[i, 2:] += n
    return F


def alpha_stat(S):
    num, n, nc = S[..., 0], S[..., 1], S[..., 2:]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1.0 - (n - 1) * num / (n * n - np.sum(nc * nc, axis=-1))


def kappa_features(units_by_item: list, k: int, m: int) -> np.ndarray:
    """Per item over units rated by all m raters: [sum_u (sum_c n_uc^2 - m), #units, sum_u n_uc (k)]."""
    F = np.zeros((len(units_by_item), 2 + k))
    for i, units in enumerate(units_by_item):
        for n in units:
            if n.sum() != m:
                continue
            F[i, 0] += np.sum(n * n) - m
            F[i, 1] += 1
            F[i, 2:] += n
    return F


def make_kappa_stat(m: int):
    def stat(S):
        s, u, nc = S[..., 0], S[..., 1], S[..., 2:]
        with np.errstate(invalid="ignore", divide="ignore"):
            p_bar = s / (u * m * (m - 1))
            p = nc / (u * m)[..., None]
            pe = np.sum(p * p, axis=-1)
            return (p_bar - pe) / (1 - pe)
    return stat


# ── main ─────────────────────────────────────────────────────────────────────

def majority(values: list):
    v = [x for x in values if x is not None]
    if len(v) < 2:
        return "insufficient"
    top, cnt = Counter(v).most_common(1)[0]
    return top if cnt * 2 > len(v) else "ambiguous"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    acfg = cfg["analysis"]
    groups_all = list(cfg["category_groups"])
    man = json.loads(Path(args.manifest).read_text())
    exp = json.loads(Path(args.answers).read_text())
    items = [it for it in man["items"] if not it["id"].startswith("ex")]
    ids = [it["id"] for it in items]
    if sorted(exp["item_ids"]) != sorted(ids):
        raise RuntimeError("answers export lists other items than the manifest: wrong kit or manifest")
    by_id = {it["id"]: it for it in items}
    raters = sorted(exp["raters"], key=lambda r: r["rater_id"])
    raters = [r for r in raters if r["answers"]]
    if len(raters) < 2:
        raise RuntimeError(f"need at least 2 raters with answers, got {len(raters)}")
    m_exp = int(acfg["n_raters_expected"])
    R = [f"R{i + 1}" for i in range(len(raters))]
    ans = {it: [None] * len(raters) for it in ids}
    for j, r in enumerate(raters):
        for a in r["answers"]:
            if a["item_id"] not in ans:
                raise RuntimeError(f"rater {R[j]} answered unknown item {a['item_id']}")
            if a["interaction"] not in INTERACTION or a["boxes"] not in BOXES:
                raise RuntimeError(f"rater {R[j]} item {a['item_id']}: unexpected answer values")
            ans[a["item_id"]][j] = a
    n_r = len(raters)
    rng = np.random.default_rng(acfg["seed"])
    n_boot, ci = int(acfg["n_boot"]), float(acfg["ci"])
    cell = np.array([f"{by_id[i]['stratum']}|{by_id[i]['density']}" for i in ids])
    C_all = boot_counts(cell, n_boot, rng)

    def field(i, f):
        return [None if a is None else a[f] for a in ans[i]]

    # agreement
    agree = {}

    def add_agreement(name, units_by_item, cats, note):
        k = len(cats)
        Fa = alpha_features(units_by_item, k)
        Fk = kappa_features(units_by_item, k, n_r)
        agree[name] = {"categories": list(cats), "note": note,
                       "n_units_pairable": int(sum(1 for us in units_by_item for n in us if n.sum() >= 2)),
                       "n_units_all_raters": int(Fk[:, 1].sum()),
                       "krippendorff_alpha": bca(Fa, alpha_stat, C_all, ci),
                       "fleiss_kappa": bca(Fk, make_kappa_stat(n_r), C_all, ci)}

    add_agreement("interaction_3way", [[unit_counts(field(i, "interaction"), INTERACTION)] for i in ids],
                  INTERACTION, "unit = item")
    add_agreement("interaction_yes_no", [[unit_counts([x if x != "uncertain" else None
                                                       for x in field(i, "interaction")], ("yes", "no"))]
                                         for i in ids], ("yes", "no"), "unit = item; uncertain = missing")
    add_agreement("pair_boxes", [[unit_counts(field(i, "boxes"), BOXES)] for i in ids], BOXES, "unit = item")
    pres_units, miss_units = [], []
    for i in ids:
        auto = by_id[i]["render"]["auto_groups"]
        pres_units.append([unit_counts([None if a is None else a["present"][g] for a in ans[i]], PRESENCE)
                           for g in auto])
        miss_units.append([unit_counts([None if a is None else ("added" if g in a["missed"] else "not")
                                        for a in ans[i]], ("added", "not"))
                           for g in groups_all if g not in auto])
    add_agreement("road_user_presence", pres_units, PRESENCE, "unit = (item, listed group)")
    add_agreement("road_user_missed", miss_units, ("added", "not"), "unit = (item, group not listed)")
    for kd in KINDS:
        units = []
        for i in ids:
            vals = [None if a is None or a["interaction"] == "no" else (kd in a["types"]) for a in ans[i]]
            units.append([unit_counts([None if v is None else ("yes" if v else "no") for v in vals], ("yes", "no"))])
        add_agreement(f"kind_{kd}", units, ("yes", "no"),
                      "unit = item; a rater who answered no interaction is missing")

    # consensus
    cons = {i: majority(field(i, "interaction")) for i in ids}
    cons_box = {i: majority(field(i, "boxes")) for i in ids}
    cons_counts = {s: dict(Counter(cons[i] for i in ids if by_id[i]["stratum"] == s)) for s in STRATA}

    # precision of candidates
    cand = [i for i in ids if by_id[i]["stratum"] == "candidate"]
    ci_idx = np.array([ids.index(i) for i in cand])
    Cc = C_all[:, ci_idx]
    yes = np.array([cons[i] == "yes" for i in cand], float)
    amb = np.array([cons[i] not in ("yes", "no") for i in cand], float)   # majority uncertain, ties, too few
    no = np.array([cons[i] == "no" for i in cand], float)
    w = np.array([by_id[i]["weight"] for i in cand], float)
    prec = {
        "strict": bca(np.c_[yes, np.ones_like(yes)], ratio, Cc, ci),
        "lenient": bca(np.c_[yes + amb, np.ones_like(yes)], ratio, Cc, ci),
        "decided_only": bca(np.c_[yes, yes + no], ratio, Cc, ci),
        "design_weighted_strict": bca(np.c_[w * yes, w], ratio, Cc, ci),
        "n_candidates": len(cand), "n_yes": int(yes.sum()), "n_no": int(no.sum()), "n_ambiguous": int(amb.sum()),
        "by_density": {},
    }
    for dval in sorted({by_id[i]["density"] for i in cand}):
        sel = np.array([by_id[i]["density"] == dval for i in cand])
        prec["by_density"][dval] = {"n": int(sel.sum()),
                                    "strict": bca(np.c_[yes[sel], np.ones(sel.sum())], ratio, Cc[:, sel], ci)}
    distinct = np.array([cons_box[i] == "distinct" for i in cand])
    prec["among_pairs_on_two_distinct_road_users"] = {
        "n": int(distinct.sum()),
        "strict": bca(np.c_[yes[distinct], np.ones(distinct.sum())], ratio, Cc[:, distinct], ci)}

    # recall (detection-conditional, design-weighted)
    strata_present = {by_id[i]["stratum"] for i in ids}
    has_w = all("weight" in by_id[i] for i in ids)
    recall_valid = all(s in strata_present for s in STRATA) and has_w
    y_all = np.array([cons[i] == "yes" for i in ids], float)
    w_all = np.array([by_id[i]["weight"] for i in ids], float)
    is_c = np.array([by_id[i]["stratum"] == "candidate" for i in ids], float)
    X_rec = np.c_[w_all * y_all * is_c, w_all * y_all]
    recall = {"valid": bool(recall_valid),
              "definition": "share of interacting pairs (consensus yes) among all co-visible pairs of detected road "
                            "users that the miner flags; design-weighted; missed detections are out of scope",
              "estimate": bca(X_rec, ratio, C_all, ci) if recall_valid else None,
              "reason_if_invalid": None if recall_valid else "a negative stratum is unsampled or weights missing"}
    neg_rate = {}
    for s in ("near_negative", "far_negative"):
        sel = np.array([by_id[i]["stratum"] == s for i in ids])
        neg_rate[s] = {"n": int(sel.sum()), "n_yes": int(y_all[sel].sum()),
                       "share_judged_interaction": bca(np.c_[y_all[sel], np.ones(sel.sum())], ratio,
                                                       C_all[:, sel], ci)}

    # boxes
    box_counts = {s: dict(Counter(cons_box[i] for i in ids if by_id[i]["stratum"] == s)) for s in STRATA}
    dup = [i for i in cand if by_id[i]["render"]["pair_mean_iou"] > 0.5]
    box_dup = {"n_candidates_iou_gt_0.5": len(dup),
               "consensus_same_road_user": int(sum(cons_box[i] == "same" for i in dup))}

    # road users
    per_group = defaultdict(lambda: Counter())
    for i in ids:
        for g in by_id[i]["render"]["auto_groups"]:
            per_group[g][majority([None if a is None else a["present"][g] for a in ans[i]])] += 1
    pres_X = np.array([[sum(majority([None if a is None else a["present"][g] for a in ans[i]]) == "present"
                            for g in by_id[i]["render"]["auto_groups"]),
                        len(by_id[i]["render"]["auto_groups"])] for i in ids], float)
    miss_flag = np.array([[float(any(sum(a is not None and g in a["missed"] for a in ans[i]) * 2 >
                                     sum(a is not None for a in ans[i]) for g in groups_all)), 1.0] for i in ids])
    road = {"listed_group_judged_present": bca(pres_X, ratio, C_all, ci),
            "per_group_consensus": {g: dict(c) for g, c in sorted(per_group.items())},
            "items_with_majority_added_group": bca(miss_flag, ratio, C_all, ci),
            "added_groups_by_majority": dict(Counter(
                g for i in ids for g in groups_all
                if sum(a is not None and g in a["missed"] for a in ans[i]) * 2 > sum(a is not None for a in ans[i])))}

    kinds = {}
    for kd in KINDS:
        kinds[kd] = int(sum(1 for i in ids if cons[i] == "yes" and
                            sum(a is not None and kd in a["types"] for a in ans[i]) * 2 >
                            sum(a is not None for a in ans[i])))

    out = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "kit": exp["kit"], "exported_at": exp["exported_at"],
        "n_items": len(ids), "n_raters": n_r, "n_raters_expected": m_exp,
        "raters": [{"label": R[j], "n_answered": len(r["answers"]),
                    "median_seconds_per_item": float(np.median([a["seconds"] for a in r["answers"]]))}
                   for j, r in enumerate(raters)],
        "complete_items": int(sum(all(a is not None for a in ans[i]) for i in ids)),
        "sampling": {"items_by_stratum_density": dict(Counter(f"{by_id[i]['stratum']}|{by_id[i]['density']}"
                                                              for i in ids)),
                     "population": man["population"], "mining": man["mining"]},
        "bootstrap": {"n_boot": n_boot, "ci": ci, "method": "BCa, items resampled within (stratum, density) cells"},
        "agreement": agree,
        "consensus_interaction_by_stratum": cons_counts,
        "precision_auto_candidates": prec,
        "recall_detection_conditional": recall,
        "negatives_judged_interaction": neg_rate,
        "pair_boxes_consensus_by_stratum": box_counts,
        "near_duplicate_pairs": box_dup,
        "road_users": road,
        "interaction_kinds_among_consensus_yes": kinds,
    }
    if n_r != m_exp:
        out["warning"] = f"{n_r} raters answered, {m_exp} expected"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for name, a in agree.items():
        ka = a["krippendorff_alpha"]
        print(f"  alpha {name:22s} {ka['value'] if ka['value'] is None else round(ka['value'], 3)} {ka.get('ci95')}")
    p = prec["strict"]
    print(f"precision (strict) {p['value']:.3f} {p['ci95']}; consensus counts {cons_counts}")
    if recall_valid:
        print(f"recall (detection-conditional) {recall['estimate']['value']:.3f} {recall['estimate']['ci95']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
