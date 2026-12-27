"""Read members of a remote zip archive over HTTP Range requests, without downloading the archive. Standard library.

Built Sun Dec 27 2026 for plan row N35 (overleaf/v7_ICWM_2027/notes/n35_runbook.md): BDD100K's video-parts folder
answers 404 since Dec 2026, and the server ships only the whole 1.97 TB bdd100k_videos.zip (Accept-Ranges: bytes).
The N35 reference set needs about 2,000 of its 100,000 videos (configs/driving_ref.yaml datasets.bdd100k.max_videos).

How: HttpRangeFile is a seekable read-only file whose bytes come from ranged GETs (fixed-size blocks, a small LRU
cache per file). zipfile.ZipFile reads the end records and the central directory from it (zip64 end records, zip64
extra fields and offsets past 4 GiB are zipfile's own code), then each member's local header and data. Every member
is checked by zipfile's CRC-32 at its end, written to <out>.part and renamed only when complete, so a final file is
always whole. Worker threads (network waits only) each hold their own HttpRangeFile and ZipFile.

Fail loud: a server that ignores Range (200 instead of 206), a Content-Range that is not the asked span of the same
total size, an ETag or Last-Modified that changes during the run, a short body after every retry, a requested member
missing from the archive or listed twice, an unsafe member path, a CRC or size mismatch.

Settings (every count, size and the URL) come from one yaml block, named by a dotted key (--config + --key):
    url, block_mib, cache_blocks, timeout_sec, retries, backoff_sec, workers, progress_every

USAGE (repo root; paths are examples, every path is a CLI argument):
    python -u src/utils/remote_zip.py list --config configs/driving_ref.yaml --key datasets.bdd100k.videos_zip \\
        --out data/driving_ref/raw/bdd100k/videos_zip_index.json \\
        2>&1 | tee logs/n35_bdd100k_zip_index_$(date +%Y%m%d_%H%M%S).log
    python -u src/utils/remote_zip.py extract --config configs/driving_ref.yaml --key datasets.bdd100k.videos_zip \\
        --members data/driving_ref/raw/bdd100k/download_plan.json --out-dir data/driving_ref/raw/bdd100k \\
        --summary-out data/driving_ref/raw/bdd100k/download_summary.json \\
        2>&1 | tee logs/n35_bdd100k_zip_extract_$(date +%Y%m%d_%H%M%S).log
CPU test: tests/test_remote_zip.py (a local sparse zip64 archive served by a local Range server).
"""
import argparse
import http.client
import io
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import yaml

_MIB = 1024 * 1024
_RETRY_HTTP = {408, 425, 429, 500, 502, 503, 504}
_TRANSIENT = (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError)
SETTINGS_KEYS = ("url", "block_mib", "cache_blocks", "timeout_sec", "retries", "backoff_sec", "workers",
                 "progress_every")


def load_settings(config: Path, key: str) -> dict:
    """The yaml block at the dotted key; every SETTINGS_KEYS entry must be present."""
    node = yaml.safe_load(Path(config).read_text())
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise RuntimeError(f"{config}: no block {key!r} (missing {part!r})")
        node = node[part]
    missing = [k for k in SETTINGS_KEYS if k not in node]
    if missing:
        raise RuntimeError(f"{config} {key}: missing {missing}")
    return {k: node[k] for k in SETTINGS_KEYS}


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of one HTTP object; every read is served from ranged GETs of block_bytes blocks."""

    def __init__(self, url: str, block_bytes: int, cache_blocks: int, timeout_sec: float, retries: int,
                 backoff_sec: float):
        super().__init__()
        if block_bytes <= 0 or cache_blocks <= 0 or retries < 0:
            raise RuntimeError(f"bad settings block_bytes={block_bytes} cache_blocks={cache_blocks} retries={retries}")
        self.url, self.block, self.cache_n = url, int(block_bytes), int(cache_blocks)
        self.timeout, self.retries, self.backoff = float(timeout_sec), int(retries), float(backoff_sec)
        self.n_requests, self.n_bytes, self.n_retries = 0, 0, 0
        self._cache = OrderedDict()
        self._pos = 0
        h = self._call("HEAD", None)
        if h["status"] != 200:
            raise RuntimeError(f"HEAD {url}: status {h['status']}")
        if h["headers"].get("Accept-Ranges", "").lower() != "bytes":
            raise RuntimeError(f"{url}: server does not announce Accept-Ranges: bytes ({h['headers'].get('Accept-Ranges')})")
        if "Content-Length" not in h["headers"]:
            raise RuntimeError(f"HEAD {url}: no Content-Length")
        self.size = int(h["headers"]["Content-Length"])
        self.validator = {k: h["headers"][k] for k in ("ETag", "Last-Modified") if k in h["headers"]}

    # io.RawIOBase interface
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        new = base + offset
        if new < 0:
            raise OSError(f"seek to {new} before the start of {self.url}")
        self._pos = new
        return new

    def readinto(self, b):
        """Fills b completely unless the end of the object comes first (zipfile expects whole reads)."""
        mv = memoryview(b).cast("B")
        n = max(0, min(len(mv), self.size - self._pos))
        done = 0
        while done < n:
            i = self._pos // self.block
            data = self._block(i)
            off = self._pos - i * self.block
            take = min(n - done, len(data) - off)
            if take <= 0:
                raise RuntimeError(f"{self.url}: block {i} holds {len(data)} bytes, position {self._pos}")
            mv[done:done + take] = data[off:off + take]
            done += take
            self._pos += take
        return done

    # network
    def _block(self, i: int) -> bytes:
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        start = i * self.block
        end = min(start + self.block, self.size) - 1
        data = self._get_range(start, end)
        self._cache[i] = data
        if len(self._cache) > self.cache_n:
            self._cache.popitem(last=False)
        return data

    def _call(self, method: str, rng):
        req = urllib.request.Request(self.url, method=method, headers={"Accept-Encoding": "identity"})
        if rng is not None:
            req.add_header("Range", f"bytes={rng[0]}-{rng[1]}")
        last = None
        for attempt in range(self.retries + 1):
            if attempt:
                self.n_retries += 1
                time.sleep(self.backoff * 2 ** (attempt - 1))
            try:
                self.n_requests += 1
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = r.read() if method == "GET" else b""
                    out = {"status": r.status, "headers": r.headers, "body": body}   # case-insensitive lookups
                if rng is not None and out["status"] == 206 and len(body) != rng[1] - rng[0] + 1:
                    last = f"short body {len(body)} of {rng[1] - rng[0] + 1} bytes"
                    continue
                return out
            except urllib.error.HTTPError as e:
                if e.code not in _RETRY_HTTP:
                    raise RuntimeError(f"{method} {self.url} range {rng}: HTTP {e.code} {e.reason}") from e
                last = f"HTTP {e.code}"
            except _TRANSIENT as e:
                last = f"{type(e).__name__}: {e}"
        raise RuntimeError(f"{method} {self.url} range {rng}: failed after {self.retries + 1} attempts ({last})")

    def _get_range(self, start: int, end: int) -> bytes:
        r = self._call("GET", (start, end))
        if r["status"] != 206:
            raise RuntimeError(f"GET {self.url} bytes={start}-{end}: status {r['status']} (server ignored Range)")
        want = f"bytes {start}-{end}/{self.size}"
        got = r["headers"].get("Content-Range")
        if got != want:
            raise RuntimeError(f"GET {self.url}: Content-Range {got!r}, asked {want!r} (object changed size?)")
        for k, v in self.validator.items():
            if r["headers"].get(k) != v:
                raise RuntimeError(f"GET {self.url}: {k} {r['headers'].get(k)!r} != {v!r} at HEAD (object changed)")
        self.n_bytes += len(r["body"])
        return r["body"]


def open_remote_zip(s: dict) -> tuple:
    """(HttpRangeFile, ZipFile) for the settings block s."""
    f = HttpRangeFile(s["url"], int(s["block_mib"] * _MIB), s["cache_blocks"], s["timeout_sec"], s["retries"],
                      s["backoff_sec"])
    return f, zipfile.ZipFile(f)


def list_members(s: dict) -> dict:
    """Central directory of the remote archive: one record per member, plus the object's size and validator."""
    t0 = time.time()
    f, zf = open_remote_zip(s)
    infos = zf.infolist()
    names = [i.filename for i in infos]
    if len(set(names)) != len(names):
        raise RuntimeError(f"{s['url']}: {len(names) - len(set(names))} member names appear twice")
    out = {"url": s["url"], "size_bytes": f.size, "validator": f.validator, "n_members": len(infos),
           "zip64_end_record": bool(f.size > zipfile.ZIP64_LIMIT or len(infos) > zipfile.ZIP_FILECOUNT_LIMIT),
           "listed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_requests": f.n_requests,
           "bytes_read": f.n_bytes, "seconds": round(time.time() - t0, 2),
           "members": [{"name": i.filename, "file_size": i.file_size, "compress_size": i.compress_size,
                        "compress_type": i.compress_type, "crc": i.CRC, "header_offset": i.header_offset}
                       for i in infos]}
    zf.close()
    return out


def safe_target(out_dir: Path, name: str) -> Path:
    """out_dir/name for a relative member path without '..' (no path escapes the output folder)."""
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts or name.endswith("/"):
        raise RuntimeError(f"unsafe or directory member path {name!r}")
    return Path(out_dir).joinpath(*p.parts)


def extract_members(s: dict, names: list, out_dir: Path) -> dict:
    """Extract the named members to out_dir/<member path>; files already there with the member's size are kept.
    Returns a summary (counts, bytes, seconds, requests, one record per member)."""
    if len(set(names)) != len(names):
        raise RuntimeError(f"{len(names) - len(set(names))} requested members are listed twice")
    t0 = time.time()
    f0, zf0 = open_remote_zip(s)
    infos = {}
    for i in zf0.infolist():
        if i.filename in infos:
            raise RuntimeError(f"{s['url']}: member {i.filename} appears twice in the archive")
        infos[i.filename] = i
    missing = [n for n in names if n not in infos]
    if missing:
        raise RuntimeError(f"{len(missing)} requested members are not in {s['url']}, e.g. {missing[:3]}")
    targets = {n: safe_target(out_dir, n) for n in names}
    todo = [n for n in names if not (targets[n].exists() and targets[n].stat().st_size == infos[n].file_size)]
    print(f"{s['url']}: {len(infos)} members, {len(names)} requested, {len(names) - len(todo)} already on disk, "
          f"{len(todo)} to fetch ({sum(infos[n].file_size for n in todo) / 1e9:.2f} GB), {s['workers']} workers")
    local = threading.local()
    lock = threading.Lock()
    prog = {"done": 0, "bytes": 0, "win_t": time.time(), "win_b": 0}
    handles = []

    def one(name: str) -> dict:
        if not hasattr(local, "zf"):
            local.f, local.zf = open_remote_zip(s)
            with lock:
                handles.append(local.f)
        info, out = infos[name], targets[name]
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        t = time.time()
        with local.zf.open(info) as src, open(part, "wb") as dst:   # zipfile raises BadZipFile on a CRC mismatch
            shutil.copyfileobj(src, dst, _MIB)
        if part.stat().st_size != info.file_size:
            raise RuntimeError(f"{name}: wrote {part.stat().st_size} bytes, archive says {info.file_size}")
        os.replace(part, out)
        with lock:
            prog["done"] += 1
            prog["bytes"] += info.file_size
            prog["win_b"] += info.file_size
            if prog["done"] % s["progress_every"] == 0 or prog["done"] == len(todo):
                now = time.time()
                rate = prog["win_b"] / max(now - prog["win_t"], 1e-9)
                left = sum(infos[n].file_size for n in todo) - prog["bytes"]
                print(f"  {prog['done']}/{len(todo)} members, {prog['bytes'] / 1e9:.2f} GB, window "
                      f"{rate / 1e6:.1f} MB/s, ETA {left / max(rate, 1.0) / 60:.1f} min", flush=True)
                prog["win_t"], prog["win_b"] = now, 0
        return {"name": name, "bytes": info.file_size, "crc": info.CRC, "seconds": round(time.time() - t, 2)}

    with ThreadPoolExecutor(s["workers"]) as pool:          # threads only wait on the network
        recs = list(pool.map(one, todo))
    zf0.close()
    handles.append(f0)
    return {"url": s["url"], "validator": f0.validator, "size_bytes": f0.size, "n_requested": len(names),
            "n_already_on_disk": len(names) - len(todo), "n_fetched": len(recs),
            "bytes_fetched": sum(r["bytes"] for r in recs), "seconds": round(time.time() - t0, 1),
            "n_http_requests": sum(h.n_requests for h in handles), "n_http_retries": sum(h.n_retries for h in handles),
            "http_bytes": sum(h.n_bytes for h in handles), "settings": s,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "members": recs}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_ in (("list", "central directory of the remote zip -> index json"),
                        ("extract", "named members -> files under --out-dir")):
        c = sub.add_parser(name, help=help_)
        c.add_argument("--config", type=Path, required=True)
        c.add_argument("--key", required=True, help="dotted key of the settings block, e.g. datasets.bdd100k.videos_zip")
        if name == "list":
            c.add_argument("--out", type=Path, required=True)
        else:
            c.add_argument("--members", type=Path, required=True, help='json with a "members" list of member names')
            c.add_argument("--out-dir", type=Path, required=True)
            c.add_argument("--summary-out", type=Path, required=True)
    a = p.parse_args()
    s = load_settings(a.config, a.key)
    if a.cmd == "list":
        idx = list_members(s)
        write_json(a.out, idx)
        print(f"{idx['n_members']} members, archive {idx['size_bytes'] / 1e12:.3f} TB, central directory read with "
              f"{idx['n_requests']} requests ({idx['bytes_read'] / _MIB:.1f} MiB) in {idx['seconds']} s -> {a.out}")
    else:
        plan = json.loads(a.members.read_text())
        if "members" not in plan or not plan["members"]:
            raise RuntimeError(f"{a.members}: no 'members' list")
        summ = extract_members(s, plan["members"], a.out_dir)
        summ["members_json"] = str(a.members)
        write_json(a.summary_out, summ)
        print(f"fetched {summ['n_fetched']} members ({summ['bytes_fetched'] / 1e9:.2f} GB) in {summ['seconds']} s, "
              f"{summ['n_already_on_disk']} kept; {summ['n_http_requests']} requests, {summ['n_http_retries']} retries "
              f"-> {a.summary_out}")


if __name__ == "__main__":
    main()
