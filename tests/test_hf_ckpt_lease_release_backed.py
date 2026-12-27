"""CPU test of hf_ckpt_lease.release_backed: deletes only when HF lists every matching file (ICWM box, Sun Dec 27 2026).
USAGE: python -m pytest tests/test_hf_ckpt_lease_release_backed.py -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from utils.hf_ckpt_lease import release_backed  # noqa: E402


def _arm(tmp_path):
    d = tmp_path / "outputs" / "arm"
    (d / "sub").mkdir(parents=True)
    for name in ("m09c_ckpt_best.pt", "student_encoder.pt", "sub/motion_aux_head.pt", "loss_log.csv"):
        (d / name).write_bytes(b"x")
    return d


def test_all_backed_deletes_matches_only(tmp_path):
    d = _arm(tmp_path)
    n = release_backed(d, "*.pt", {"m09c_ckpt_best.pt", "student_encoder.pt", "sub/motion_aux_head.pt"}, "2")
    assert n == 3
    assert sorted(p.name for p in d.rglob("*") if p.is_file()) == ["loss_log.csv"]


def test_one_missing_deletes_nothing(tmp_path):
    d = _arm(tmp_path)
    with pytest.raises(SystemExit) as e:
        release_backed(d, "*.pt", {"m09c_ckpt_best.pt", "sub/motion_aux_head.pt"}, "2")
    assert "student_encoder.pt" in str(e.value)
    assert len([p for p in d.rglob("*.pt")]) == 3


def test_policy_keep_preserves(tmp_path):
    d = _arm(tmp_path)
    n = release_backed(d, "*.pt", {"m09c_ckpt_best.pt", "student_encoder.pt", "sub/motion_aux_head.pt"}, "1")
    assert n == 0
    assert len([p for p in d.rglob("*.pt")]) == 3


def test_missing_folder_fails(tmp_path):
    with pytest.raises(SystemExit):
        release_backed(tmp_path / "nope", "*.pt", set(), "2")
