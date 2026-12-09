"""Stage plan of the m09c1 surgery trainer: the stage list, each stage's optimizer steps and its LR warmup. CPU-only.

Pure python (no torch, no video stack), so a CPU test reads the exact numbers the GPU trainer runs
(tests/test_g10_g4_configs.py). Technique-agnostic (src/CLAUDE.md #49): every value comes from the train yaml's
`surgery` block, there is no per-technique branch.

    stage_list(surgery_cfg)        the yaml stages, with the LP-FT head-only stage 0 prepended when
                                   surgery.lp_ft_stage0.enabled (Kumar ICLR'22, arXiv:2202.10054)
    stage_steps(total_steps, pct)  optimizer steps of one stage = max(int(total_steps * pct), 1). `pct` may be a
                                   LIST of fractions: the stage then takes the SUM of the separately floored steps,
                                   i.e. exactly the budget of that many staged stages (G10, 2026-12-08: the one-stage
                                   RAW control runs the staged RAW step count, not one step more or less)
    warmup_steps(...)              the stage's linear LR warmup length (surgery.warmup_mode per_stage | single)
    warmup_lr_factor(step, n)      the per-stage LambdaLR multiplier: linear warmup over n steps, then 1.0

USAGE (CPU self-test of the step and warmup arithmetic):
    python -u src/utils/surgery_stages.py --self-test
"""
import argparse
import numbers


def stage_list(surgery_cfg: dict) -> list:
    """The stages m09c1 iterates: surgery.stages, plus the LP-FT head-only stage 0 in front when enabled."""
    stages = list(surgery_cfg["stages"])
    s0_cfg = surgery_cfg["lp_ft_stage0"]
    if s0_cfg["enabled"]:
        s0 = {
            "name": s0_cfg["name"],
            "unfreeze_below": 0.0,                # encoder frozen: head-only stage (no block is trainable)
            "max_epochs_pct": s0_cfg["max_epochs_pct"],
            "mode_mixture": s0_cfg["mode_mixture"],
        }
        stages = [s0] + stages
    return stages


def stage_steps(total_steps: int, max_epochs_pct) -> int:
    """Optimizer steps of one stage. A scalar fraction gives max(int(total_steps * pct), 1), the formula every
    staged arm has always used; a list of fractions sums that formula over its entries."""
    pcts = max_epochs_pct if isinstance(max_epochs_pct, list) else [max_epochs_pct]
    if not pcts:
        raise ValueError("stage max_epochs_pct is an empty list")
    bad = [p for p in pcts if isinstance(p, bool) or not isinstance(p, numbers.Real)]
    if bad:
        raise ValueError(f"stage max_epochs_pct entries must be numbers, got {bad!r} in {max_epochs_pct!r}")
    return sum(max(int(total_steps * p), 1) for p in pcts)


def warmup_steps(surgery_cfg: dict, stage_idx: int, n_stage_steps: int, total_steps: int) -> int:
    """LR warmup length of stage `stage_idx` (0 = no warmup, the LR starts at its base value).

    per_stage: every stage warms up over surgery.warmup_pct of its own steps.
    single:    stage 0 warms up over surgery.total_warmup_pct of ALL steps; later stages start at the base LR."""
    mode = surgery_cfg["warmup_mode"]
    if mode == "per_stage":
        return max(1, int(n_stage_steps * surgery_cfg["warmup_pct"]))
    if mode == "single":
        return max(1, int(total_steps * surgery_cfg["total_warmup_pct"])) if stage_idx == 0 else 0
    raise ValueError(f"surgery.warmup_mode={mode!r} invalid; expected 'per_stage' or 'single'")


def warmup_lr_factor(step: int, n_warmup: int) -> float:
    """LambdaLR multiplier at local `step` of a stage: (step + 1) / n_warmup during warmup, then 1.0."""
    if step < n_warmup:
        return (step + 1) / max(n_warmup, 1)
    return 1.0


def _self_test() -> None:
    """Scalar fractions keep the old formula; a list sums the floored parts; warmup modes as documented."""
    for total in range(1, 3000):
        for p in (0.10, 0.25, 0.30, 0.40, 0.45, 1.0):
            assert stage_steps(total, p) == max(int(total * p), 1), (total, p)
        assert stage_steps(total, [0.10, 0.40, 0.30, 0.30]) == sum(
            max(int(total * p), 1) for p in (0.10, 0.40, 0.30, 0.30)), total
    for bad in ([], ["0.1"], [True], None):
        try:
            stage_steps(100, bad)
        except ValueError:
            continue
        raise AssertionError(f"stage_steps accepted {bad!r}")
    cfg = {"warmup_mode": "single", "warmup_pct": 0.2, "total_warmup_pct": 0.1}
    assert warmup_steps(cfg, 0, 43, 438) == 43 and warmup_steps(cfg, 1, 175, 438) == 0
    assert warmup_steps({**cfg, "warmup_mode": "per_stage"}, 2, 131, 438) == 26
    assert [warmup_lr_factor(s, 4) for s in range(6)] == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    assert warmup_lr_factor(0, 0) == 1.0
    print("surgery_stages self-test: PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", required=True,
                    help="run the CPU arithmetic checks (the module has no other CLI)")
    ap.parse_args()
    _self_test()
