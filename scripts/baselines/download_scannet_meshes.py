#!/usr/bin/env python3
"""Download ScanNet v2 GT meshes (_vh_clean_2.ply) for all / selected scenes.

Full ScanNet release is ~1.2TB; this pulls only cleaned meshes (~tens of GB)
which is what contact_cert / E0 GT-mesh renders need.
"""
from __future__ import annotations

import argparse
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://kaldir.vc.in.tum.de/scannet"
SCANS_TXT = f"{BASE}/v2/scans.txt"
TEST_TXT = f"{BASE}/v2/scans_test.txt"


def opener() -> urllib.request.OpenerDirector:
    ctx = ssl.create_default_context()
    handlers: list = [urllib.request.HTTPSHandler(context=ctx)]
    proxies = {}
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        v = os.environ.get(k)
        if v:
            proxies["http"] = v
            proxies["https"] = v
            break
    if proxies:
        handlers.append(urllib.request.ProxyHandler(proxies))
    return urllib.request.build_opener(*handlers)


def fetch_text(op: urllib.request.OpenerDirector, url: str) -> str:
    with op.open(url, timeout=120) as r:
        return r.read().decode("utf-8", errors="replace")


def download_file(op: urllib.request.OpenerDirector, url: str, dst: Path, retries: int = 5) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1000:
        return True
    tmp = dst.with_suffix(dst.suffix + ".partial")
    for i in range(retries):
        try:
            urllib.request.install_opener(op)
            urllib.request.urlretrieve(url, str(tmp))
            if tmp.stat().st_size < 1000:
                raise RuntimeError(f"too small: {tmp.stat().st_size}")
            tmp.rename(dst)
            return True
        except Exception as e:
            print(f"  retry {i+1}/{retries} {dst.name}: {e}", flush=True)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(1.5 * (i + 1))
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "-o",
        "--out_dir",
        type=Path,
        default=Path("~/scratch/dataset_negroni/scannet").expanduser(),
    )
    ap.add_argument("--type", default="_vh_clean_2.ply", help="suffix after scene id")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--include_test", action="store_true")
    ap.add_argument("--ids", nargs="*", default=None, help="optional explicit scene ids")
    args = ap.parse_args()

    op = opener()
    if args.ids:
        scenes = list(args.ids)
    else:
        raw = fetch_text(op, SCANS_TXT)
        if "<html" in raw.lower():
            print("ERROR: got HTML instead of scans.txt (proxy/login?)", file=sys.stderr)
            print(raw[:200], file=sys.stderr)
            sys.exit(1)
        scenes = [ln.strip() for ln in raw.splitlines() if ln.strip().startswith("scene")]
        if args.include_test:
            try:
                raw_t = fetch_text(op, TEST_TXT)
                scenes += [ln.strip() for ln in raw_t.splitlines() if ln.strip().startswith("scene")]
            except Exception as e:
                print(f"[warn] test list: {e}", flush=True)

    if args.limit > 0:
        scenes = scenes[: args.limit]

    out_scans = args.out_dir / "scans"
    print(f"Downloading {len(scenes)} scenes type={args.type} -> {out_scans}", flush=True)
    ok = fail = skip = 0
    for i, sid in enumerate(scenes, 1):
        dst = out_scans / sid / f"{sid}{args.type}"
        if dst.is_file() and dst.stat().st_size > 1000:
            skip += 1
            if i % 50 == 0:
                print(f"[{i}/{len(scenes)}] skip existing ok={ok} skip={skip} fail={fail}", flush=True)
            continue
        url = f"{BASE}/v2/scans/{sid}/{sid}{args.type}"
        print(f"[{i}/{len(scenes)}] {sid}", flush=True)
        if download_file(op, url, dst):
            ok += 1
        else:
            fail += 1
            print(f"  FAIL {sid}", flush=True)
    print(f"DONE ok={ok} skip={skip} fail={fail} total={len(scenes)}", flush=True)


if __name__ == "__main__":
    main()
