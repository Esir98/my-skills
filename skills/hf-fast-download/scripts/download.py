#!/usr/bin/env python3
"""Download a pinned Hugging Face model with independent Hub and CDN routes."""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, getproxies

HUB = "https://huggingface.co"
MIB = 1024 * 1024


class Failure(Exception):
    """Safe to display. Never include request URLs, tokens or proxy credentials."""


class Redirects(HTTPRedirectHandler):
    def http_error_302(self, req, fp, code, msg, headers):
        return fp

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def host(url):
    parts = urlsplit(url)
    name = parts.hostname or ""
    if (parts.scheme != "https" or parts.username is not None or parts.port not in (None, 443)
            or not (name == "huggingface.co" or name.endswith((".hf.co", ".huggingface.co")))):
        raise Failure("untrusted redirect")
    return name


def request(url, proxy, timeout, byte_range=None):
    headers = {"Accept-Encoding": "identity", "User-Agent": "hf-fast-download/1"}
    if host(url) == "huggingface.co" and os.getenv("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"].strip()
    if byte_range:
        headers["Range"] = "bytes=" + byte_range
    opener = build_opener(ProxyHandler({"https": proxy} if proxy else {}), Redirects())
    return opener.open(Request(url, headers=headers), timeout=timeout)


def follow(url, hub, cdn, timeout, byte_range=None, resolve_only=False):
    for _ in range(8):
        on_hub = host(url) == "huggingface.co"
        if resolve_only and not on_hub:
            return url
        response = request(url, hub if on_hub else cdn, timeout, byte_range)
        if response.status not in (301, 302, 303, 307, 308):
            if not resolve_only:
                return response
            response.close()
            return None
        with response:
            url = urljoin(url, response.headers["Location"])
    raise Failure("redirect limit exceeded")


def reason(exc):
    if isinstance(exc, HTTPError):
        exc.close()
        return f"HTTP {exc.code}"
    return str(exc) if isinstance(exc, Failure) else type(exc).__name__


def choose(url, hub, mode, proxy):
    if mode == "proxy" and not proxy:
        raise Failure("no HTTPS proxy configured")
    candidates = [("direct", None)] if mode != "proxy" else []
    if proxy and mode != "direct":
        candidates.append(("proxy", proxy))
    signed = follow(url, hub, None, 20, resolve_only=True)
    if not signed:
        print("Sample served by the Hub. CDN speed unknown.", flush=True)
        return [route for _, route in candidates]
    rates = {}
    for label, route in candidates:
        try:
            start = time.monotonic()
            with follow(signed, hub, route, 8, f"0-{4*MIB-1}") as response:
                data = response.read(4 * MIB)
            if not data:
                raise Failure("empty sample")
            rates[route] = len(data) / (time.monotonic() - start) / 1e6
            print(f"CDN {label}: {rates[route]:.2f} MB/s ({len(data)} bytes)", flush=True)
        except (OSError, http.client.HTTPException, Failure) as exc:
            print(f"CDN {label}: {reason(exc)}", flush=True)
    if not rates:
        raise Failure("no working CDN route")
    first = max(rates, key=rates.get)
    return [first] + [route for _, route in candidates if route != first]


def verified(path, item, stream=None):
    size = item["size"]
    if path.stat().st_size != size:
        return False
    if item.get("lfs"):
        digest, expected = hashlib.sha256(), item["lfs"]["sha256"]
    else:
        digest, expected = hashlib.sha1(f"blob {size}\0".encode()), item["blobId"]

    def update(src):
        src.seek(0)
        for block in iter(lambda: src.read(4 * MIB), b""):
            digest.update(block)

    if stream is None:
        with path.open("rb") as src:
            update(src)
    else:
        update(stream)
    return digest.hexdigest() == expected


def safe_path(root, name):
    parts = name.split("/")
    if any(p in ("", ".", "..") or "\\" in p or ":" in p or p.rstrip(" .") != p
           or p.lower() == ".git" or p.startswith(".hf-fast-") for p in parts):
        raise Failure("unsafe repository path")
    path = root
    for part in parts:
        path = path / part
        reserved = False
        if os.name == "nt":
            reserved = os.path.isreserved(part) if hasattr(os.path, "isreserved") else path.is_reserved()
        if path.is_symlink() or reserved:
            raise Failure("unsafe local path")
    if root not in path.resolve().parents:
        raise Failure("path escapes output directory")
    return path


def partial(dest, commit):
    key = hashlib.sha256((commit + "/" + dest.name).encode()).hexdigest()
    return dest.with_name(f".hf-fast-{key}.part")


def lock(file):
    if os.name == "nt":
        import msvcrt
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)


def receive(response, file, start, size):
    if response.status == 206:
        value = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
        if not match or int(match[1]) != start or int(match[3]) != size or int(match[2]) >= size:
            raise Failure("invalid Content-Range")
        end = int(match[2]) + 1
    elif response.status == 200:
        end = size
        if start:
            file.seek(0)
            file.truncate()
            start = 0
    else:
        raise Failure("unexpected response status")
    if end <= start or response.headers.get("Content-Encoding", "identity") != "identity":
        raise Failure("invalid payload")
    while start < end:
        block = response.read(min(MIB, end - start))
        if not block:
            raise Failure("incomplete response")
        file.write(block)
        start += len(block)
    file.flush()


def download(job, hub, routes):
    url, dest, tmp, item = job
    dest.parent.mkdir(parents=True, exist_ok=True)
    if tmp.is_symlink() or (tmp.exists() and tmp.stat().st_nlink != 1):
        raise Failure("unsafe partial file")
    route = 0
    with tmp.open("a+b") as file:
        lock(file)
        for attempt in range(7):
            start = file.seek(0, os.SEEK_END)
            if start == item["size"]:
                if verified(tmp, item, file):
                    break
                file.truncate(0)
                start = 0
            if start > item["size"]:
                raise Failure("oversized partial file")
            try:
                # Re-resolve on each retry. Signed URLs can expire during a transfer.
                with follow(url, hub, routes[route], 45, f"{start}-" if start else None) as response:
                    receive(response, file, start, item["size"])
                if verified(tmp, item, file):
                    break
                raise Failure("checksum or size mismatch")
            except (OSError, Failure, http.client.HTTPException) as exc:
                message = reason(exc)
                if attempt == 6 or (isinstance(exc, OSError) and not isinstance(
                        exc, (URLError, TimeoutError, ConnectionError)) and exc.errno in (13, 28)):
                    raise Failure(message) from None
                route = (route + 1) % len(routes)
                print(f"Retry {attempt+1} {item['rfilename']!r}: {message}", flush=True)
                time.sleep(min(2**attempt, 20))
        os.fsync(file.fileno())
    # A hard link publishes a complete file without replacing an existing path.
    os.link(tmp, dest)
    tmp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="owner/model")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 33), metavar="1..32")
    parser.add_argument("--hub", choices=["auto", "direct", "proxy"], default="auto")
    parser.add_argument("--cdn", choices=["auto", "direct", "proxy"], default="auto")
    parser.add_argument("--probe-only", action="store_true", help="test routes without saving files")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", args.repo) or any(
            part in (".", "..") for part in args.repo.split("/")):
        parser.error("expected a model ID")
    proxy = os.getenv("HF_FAST_PROXY") or getproxies().get("https")
    if args.hub == "proxy" and not proxy:
        raise Failure("set HF_FAST_PROXY or HTTPS_PROXY")
    hub = None if args.hub == "direct" else proxy
    revision = quote(args.revision, safe="")
    api = f"{HUB}/api/models/{args.repo}/revision/{revision}?blobs=true"
    with follow(api, hub, hub, 30) as response:
        meta = json.load(response)
    commit = meta["sha"]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise Failure("unexpected revision")
    root = args.directory.resolve()
    jobs, seen = [], set()
    total = needed = 0
    for item in meta["siblings"]:
        name, size = item["rfilename"], item["size"]
        dest = safe_path(root, name)
        if dest in seen or size < 0:
            raise Failure("invalid manifest")
        seen.add(dest)
        total += size
        tmp = partial(dest, commit)
        if not args.probe_only and dest.exists():
            if not dest.is_file() or not verified(dest, item):
                raise Failure(f"existing file differs: {name!r}")
            continue
        if tmp.is_symlink():
            raise Failure("unsafe partial file")
        needed += max(0, size - (tmp.stat().st_size if tmp.is_file() else 0))
        url = f"{HUB}/{args.repo}/resolve/{commit}/{quote(name)}"
        jobs.append((url, dest, tmp, item))
    print(f"{commit} | {len(seen)} files | {total} bytes | {needed} bytes pending", flush=True)
    if not seen:
        raise Failure("empty manifest")
    if not jobs:
        print("All files verified")
        return
    if not args.probe_only:
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < needed:
            raise Failure("insufficient disk space")
    sample = max(jobs, key=lambda j: (bool(j[3].get("lfs")), j[3]["size"]))
    routes = choose(sample[0], hub, args.cdn, proxy)
    print("Hub:", "proxy" if hub else "direct", "| CDN:", "proxy" if routes[0] else "direct", flush=True)
    if args.probe_only:
        return
    completed = len(seen) - len(jobs)
    previous, previous_time = total - needed, time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(download, job, hub, routes): job for job in jobs}
        try:
            remaining = set(futures)
            while remaining:
                done, remaining = concurrent.futures.wait(
                    remaining, timeout=15, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    item = futures[future][3]
                    future.result()
                    completed += 1
                    print(f"Verified {completed}/{len(seen)} {item['rfilename']!r}", flush=True)
                now = time.monotonic()
                if remaining and now - previous_time >= 15:
                    written = total
                    for future in remaining:
                        _, dest, tmp, item = futures[future]
                        try:
                            written -= item["size"] - tmp.stat().st_size
                        except FileNotFoundError:
                            if not dest.exists():
                                written -= item["size"]
                    speed = (written - previous) / (now - previous_time) / 1e6
                    print(f"On disk {written}/{total} bytes | {speed:.2f} MB/s", flush=True)
                    previous, previous_time = written, now
        except BaseException:
            for pending in futures:
                pending.cancel()
            raise
    print(f"All {completed} files verified | {total} bytes")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit("Download failed: " + reason(error))
