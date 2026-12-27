"""CPU test of src/utils/remote_zip.py (HTTP Range-backed zip reader) and driving_ref.py plan-bdd100k. No network.

Built in a temp dir: a sparse zip64 archive whose first local header sits past 4.5 GiB (a hole, so no disk is used;
zipfile writes real zip64 offsets, zip64 extra fields and the zip64 end records), holding 6 fake BDD100K videos
(stored and deflated) under bdd100k/videos/{train,val}/, 65,540 tiny members (past the 65,535 entries of the classic
end record) and one member named ../evil.txt; and a small plain zip. A local threaded HTTP server serves both with
Range support and switchable faults.

Checks: the listing (member count, zip64 offsets, only a few MiB read), extraction byte-identical to the source
(parallel workers), resume (a second run fetches nothing), the list -> plan-bdd100k -> extract CLI chain on fake
image labels (split, daytime and label rules, seeded sample), retries (503s and a short body), and fail-loud cases:
a server that ignores Range, no Accept-Ranges, an ETag that changes mid-run, a corrupt byte (CRC), HTTP 404, a member
not in the archive, a member asked twice, an unsafe member path, a settings block with a key missing.

USAGE (repo root):
    set -o pipefail; /workspace/.venv_tools/bin/python -u tests/test_remote_zip.py \\
        2>&1 | tee logs/test_remote_zip_$(date +%Y%m%d_%H%M%S).log
"""
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
sys.path.insert(0, str(SRC))
from utils import remote_zip as rz  # noqa: E402
from utils.driving_ref import seeded_sample  # noqa: E402

PY = sys.executable
CFG = REPO / "configs" / "driving_ref.yaml"
HOLE = 4608 * 1024 * 1024          # 4.5 GiB of sparse zeros before the first local header
N_TINY = 65540                     # > zipfile.ZIP_FILECOUNT_LIMIT (65535)
FAILS = []
STATE = {}                         # server faults, set by reset()


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def expect_raise(name: str, fn, exc, needle: str) -> None:
    try:
        fn()
    except exc as e:
        check(name, needle in str(e), f"{type(e).__name__}: {str(e)[:140]}")
        return
    except Exception as e:      # a different exception type is a failed check, reported with its type
        check(name, False, f"raised {type(e).__name__}: {str(e)[:140]}")
        return
    check(name, False, "did not raise")


def reset(**kw) -> None:
    STATE.clear()
    STATE.update({"no_range": False, "no_accept": False, "fail_503": 0, "short_body": 0, "etag_after": None,
                  "corrupt_at": None, "n_get": 0, "n_bytes": 0})
    STATE.update(kw)


class Handler(BaseHTTPRequestHandler):
    files = {}                     # url path -> Path

    def log_message(self, *args):
        return None                # quiet server: the checks print the outcome

    def _target(self):
        if self.path not in self.files:
            self.send_error(404)
            return None
        return self.files[self.path]

    def _etag(self):
        late = STATE["etag_after"] is not None and STATE["n_get"] > STATE["etag_after"]
        return '"v2"' if late else '"v1"'

    def do_HEAD(self):
        p = self._target()
        if p is None:
            return
        self.send_response(200)
        self.send_header("Content-Length", str(p.stat().st_size))
        if not STATE["no_accept"]:
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", self._etag())
        self.end_headers()

    def do_GET(self):
        p = self._target()
        if p is None:
            return
        STATE["n_get"] += 1
        size = p.stat().st_size
        if STATE["fail_503"] > 0:
            STATE["fail_503"] -= 1
            self.send_error(503)
            return
        rng = self.headers["Range"]
        if STATE["no_range"] or rng is None:
            body = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        a, b = (int(x) for x in rng.split("=", 1)[1].split("-"))
        with open(p, "rb") as f:
            f.seek(a)
            body = bytearray(f.read(b - a + 1))
        c = STATE["corrupt_at"]
        if c is not None and a <= c <= b:
            body[c - a] ^= 0xFF
        STATE["n_bytes"] += len(body)
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", self._etag())
        self.end_headers()
        if STATE["short_body"] > 0:
            STATE["short_body"] -= 1
            self.wfile.write(bytes(body[: len(body) // 2]))
            return
        self.wfile.write(bytes(body))


def build_archives(td: Path) -> dict:
    rng = np.random.default_rng(0)
    vids = {  # member -> (bytes, compression)
        "bdd100k/videos/train/aaaa-1111.mov": (rng.bytes(3 * 1024 * 1024 + 17), zipfile.ZIP_STORED),
        "bdd100k/videos/train/bbbb-2222.mov": (rng.bytes(512 * 1024) + b"\x00" * (2 * 1024 * 1024),
                                               zipfile.ZIP_DEFLATED),
        "bdd100k/videos/train/cccc-3333.mov": (rng.bytes(700 * 1024), zipfile.ZIP_STORED),
        "bdd100k/videos/train/dddd-4444.mov": (rng.bytes(300 * 1024), zipfile.ZIP_STORED),
        "bdd100k/videos/val/eeee-5555.mov": (rng.bytes(400 * 1024), zipfile.ZIP_STORED),
        "bdd100k/videos/train/ffff-6666.mov": (rng.bytes(1024 * 1024 + 3), zipfile.ZIP_STORED),
    }
    big = td / "videos.zip"
    with open(big, "wb") as fo:
        fo.seek(HOLE)
        with zipfile.ZipFile(fo, "w", allowZip64=True) as zf:
            zf.writestr("bdd100k/videos/train/", b"")
            for n, (data, ct) in vids.items():
                zf.writestr(zipfile.ZipInfo(n, (2018, 1, 1, 0, 0, 0)), data, compress_type=ct)
            for i in range(N_TINY):
                zf.writestr(f"bdd100k/info/x{i:05d}.json", b"{}")
            zf.writestr("../evil.txt", b"x")
    small = td / "small.zip"
    with zipfile.ZipFile(small, "w") as zf:
        zf.writestr("a.txt", b"hello" * 100)
    return {"big": big, "small": small, "vids": {n: d for n, (d, _) in vids.items()}}


def settings(url: str, workers: int) -> dict:
    return {"url": url, "block_mib": 1, "cache_blocks": 4, "timeout_sec": 10, "retries": 3, "backoff_sec": 0.01,
            "workers": workers, "progress_every": 2}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def last_line(r) -> str:
    lines = (r.stdout + r.stderr).strip().splitlines()
    return lines[-1][:200] if lines else ""


def run(td: Path) -> None:
    arc = build_archives(td)
    big = arc["big"]
    print(f"  built {big.name}: apparent {big.stat().st_size / 2**30:.2f} GiB, on disk "
          f"{big.stat().st_blocks * 512 / 2**20:.1f} MiB")
    Handler.files = {"/videos.zip": big, "/small.zip": arc["small"]}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    s = settings(f"{base}/videos.zip", 3)

    print("== list")
    reset()
    idx = rz.list_members(s)
    n_exp = 1 + len(arc["vids"]) + N_TINY + 1
    check("member count", idx["n_members"] == n_exp, f"{idx['n_members']} vs {n_exp}")
    with open(big, "rb") as f:
        f.seek(-200, 2)
        end = f.read()
    check("archive has zip64 end records", b"PK\x06\x06" in end and b"PK\x06\x07" in end)
    offs = [m["header_offset"] for m in idx["members"]]
    check("every header offset past 4 GiB (zip64 extra fields)", min(offs) > 0xFFFFFFFF, f"min {min(offs)}")
    check("listing read a few MiB, not the archive", STATE["n_bytes"] < 16 * 2**20, f"{STATE['n_bytes']} bytes")
    check("zip64 flag in the index", idx["zip64_end_record"] is True)

    print("== extract (3 workers) and resume")
    reset()
    names = list(arc["vids"])
    out = td / "out1"
    summ = rz.extract_members(s, names, out)
    same = all(sha((out / n).read_bytes()) == sha(d) for n, d in arc["vids"].items())
    check("extracted bytes identical to the source (stored and deflated)", same)
    check("summary counts", summ["n_fetched"] == len(names) and summ["n_already_on_disk"] == 0,
          f"fetched {summ['n_fetched']}")
    check("no .part file left", not list(out.rglob("*.part")))
    reset()
    summ2 = rz.extract_members(s, names, out)
    check("resume: second run fetches nothing", summ2["n_fetched"] == 0 and summ2["n_already_on_disk"] == len(names))

    print("== retries")
    reset(fail_503=2)
    summ3 = rz.extract_members(settings(s["url"], 1), names[:1], td / "out_503")
    check("two HTTP 503 answers are retried", summ3["n_http_retries"] >= 2 and summ3["n_fetched"] == 1,
          f"retries {summ3['n_http_retries']}")
    reset(short_body=1)
    f = rz.HttpRangeFile(s["url"], 2**20, 4, 10, 3, 0.01)
    f.seek(HOLE)
    got = f.read(64)
    check("a short body is retried", f.n_retries >= 1 and got[:2] == b"PK", f"retries {f.n_retries}")

    print("== CLI: list -> plan-bdd100k -> extract")
    reset()
    labels = td / "labels.json"
    labels.write_text(json.dumps([
        {"name": "aaaa-1111.jpg", "attributes": {"timeofday": "daytime", "weather": "clear", "scene": "city street"}},
        {"name": "bbbb-2222.jpg", "attributes": {"timeofday": "daytime", "weather": "rainy", "scene": "highway"}},
        {"name": "cccc-3333.jpg", "attributes": {"timeofday": "night", "weather": "clear", "scene": "city street"}},
        {"name": "eeee-5555.jpg", "attributes": {"timeofday": "daytime", "weather": "clear", "scene": "residential"}},
        {"name": "ffff-6666.jpg", "attributes": {"timeofday": "daytime", "weather": "clear", "scene": "residential"}},
    ]))
    cfg = yaml.safe_load(CFG.read_text())
    cfg["datasets"]["bdd100k"]["videos_zip"].update(settings(s["url"], 2))
    cfg["datasets"]["bdd100k"]["max_videos"] = 2
    tcfg = td / "driving_ref_test.yaml"
    tcfg.write_text(yaml.safe_dump(cfg))
    key = "datasets.bdd100k.videos_zip"
    r1 = subprocess.run([PY, "-u", str(SRC / "utils" / "remote_zip.py"), "list", "--config", str(tcfg), "--key", key,
                         "--out", str(td / "index.json")], capture_output=True, text=True)
    check("CLI list exits 0", r1.returncode == 0, last_line(r1))
    r2 = subprocess.run([PY, "-u", str(SRC / "utils" / "driving_ref.py"), "plan-bdd100k", "--config", str(tcfg),
                         "--index", str(td / "index.json"), "--labels", str(labels), "--out", str(td / "plan.json")],
                        capture_output=True, text=True)
    check("CLI plan-bdd100k exits 0", r2.returncode == 0, last_line(r2))
    plan = json.loads((td / "plan.json").read_text())
    passing = ["bdd100k/videos/train/aaaa-1111.mov", "bdd100k/videos/train/bbbb-2222.mov",
               "bdd100k/videos/train/ffff-6666.mov"]
    check("plan: 3 train daytime videos pass (night, unlabeled and val dropped)", plan["n_pass"] == 3,
          f"n_pass {plan['n_pass']}, skipped {plan['skipped']}")
    check("plan: skipped counts", plan["skipped"] == {"timeofday=night": 1, "no label record": 1}, str(plan["skipped"]))
    check("plan: seeded sample of max_videos=2", plan["members"] == seeded_sample(passing, 2), str(plan["members"]))
    rec_dir = td / "labels_100k" / "train"         # the server's bdd100k_labels.zip layout: one record per video
    rec_dir.mkdir(parents=True)
    for r in json.loads(labels.read_text()):
        stem = r["name"].rsplit(".", 1)[0]
        (rec_dir / f"{stem}.json").write_text(json.dumps({"name": stem, "attributes": r["attributes"], "frames": []}))
    r2b = subprocess.run([PY, "-u", str(SRC / "utils" / "driving_ref.py"), "plan-bdd100k", "--config", str(tcfg),
                          "--index", str(td / "index.json"), "--labels", str(rec_dir), "--out",
                          str(td / "plan_dir.json")], capture_output=True, text=True)
    plan_b = json.loads((td / "plan_dir.json").read_text()) if r2b.returncode == 0 else {}
    check("plan from a per-video record folder = plan from the list file", r2b.returncode == 0
          and plan_b["members"] == plan["members"] and plan_b["skipped"] == plan["skipped"], last_line(r2b))
    r3 = subprocess.run([PY, "-u", str(SRC / "utils" / "remote_zip.py"), "extract", "--config", str(tcfg), "--key",
                         key, "--members", str(td / "plan.json"), "--out-dir", str(td / "out_cli"),
                         "--summary-out", str(td / "summary.json")], capture_output=True, text=True)
    check("CLI extract exits 0", r3.returncode == 0, last_line(r3))
    ok = all(sha((td / "out_cli" / n).read_bytes()) == sha(arc["vids"][n]) for n in plan["members"])
    check("CLI extract: planned members on disk, byte-identical", ok)

    print("== fail loud")
    reset(no_range=True)
    expect_raise("server ignores Range", lambda: rz.list_members(settings(f"{base}/small.zip", 1)), RuntimeError,
                 "ignored Range")
    reset(no_accept=True)
    expect_raise("no Accept-Ranges", lambda: rz.list_members(s), RuntimeError, "Accept-Ranges")
    reset(etag_after=3)
    expect_raise("ETag changes mid-run", lambda: rz.extract_members(settings(s["url"], 1), names[:2], td / "o_et"),
                 RuntimeError, "object changed")
    info = {m["name"]: m for m in idx["members"]}["bdd100k/videos/train/aaaa-1111.mov"]
    with open(big, "rb") as fh:
        fh.seek(info["header_offset"] + 26)
        nlen, elen = struct.unpack("<HH", fh.read(4))
    reset(corrupt_at=info["header_offset"] + 30 + nlen + elen + info["file_size"] // 2)
    target = td / "o_crc"
    expect_raise("a corrupt byte fails the CRC",
                 lambda: rz.extract_members(settings(s["url"], 1), [info["name"]], target), zipfile.BadZipFile, "CRC")
    check("no final file after a CRC failure", not (target / info["name"]).exists())
    reset()
    expect_raise("HTTP 404", lambda: rz.list_members(settings(f"{base}/nope.zip", 1)), RuntimeError, "404")
    expect_raise("member not in the archive",
                 lambda: rz.extract_members(s, ["bdd100k/videos/train/zz.mov"], td / "o_m"), RuntimeError, "not in")
    expect_raise("member asked twice", lambda: rz.extract_members(s, names[:1] * 2, td / "o_d"), RuntimeError,
                 "listed twice")
    expect_raise("unsafe member path", lambda: rz.extract_members(s, ["../evil.txt"], td / "o_u"), RuntimeError,
                 "unsafe")
    bad = td / "bad.yaml"
    bad.write_text(yaml.safe_dump({"a": {"b": {"url": "x"}}}))
    expect_raise("settings block with keys missing", lambda: rz.load_settings(bad, "a.b"), RuntimeError, "missing")
    expect_raise("settings key not in the yaml", lambda: rz.load_settings(bad, "a.c"), RuntimeError, "no block")
    srv.shutdown()


def main() -> int:
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="remote_zip_test_") as td:
        try:
            run(Path(td))
        except Exception:
            traceback.print_exc()
            FAILS.append("test raised")
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'} ({time.time() - t0:.0f} s)")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
