"""Fetching files from the Argo GDAC into the local cache.

Every file lands at the same relative path it has on the GDAC (dac/<dac>/...)
under the data root, so a second request is a disk read.
"""

import enum
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from .config import GDAC

USER_AGENT = "argofloat-explorer/2.0"


class Fetch(str, enum.Enum):
    OK = "ok"                     # present locally or downloaded now
    MISSING = "missing"           # the server answered 4xx: no such file
    UNREACHABLE = "unreachable"   # network error, timeout or 5xx after retries


def local(root, rel):
    return os.path.join(root, rel)


def cached_size(root, rel):
    """Bytes on disk, or 0 when the file is not cached."""
    p = local(root, rel)
    return os.path.getsize(p) if os.path.exists(p) else 0


def fetch(root, rel, *, retries=3, timeout=180, progress=None):
    """Download `rel` from the GDAC unless cached. progress(done, total) is
    called while streaming; total is 0 when the server sends no length."""
    dest = local(root, rel)
    if cached_size(root, rel) > 0:
        return Fetch.OK
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # a private temp name per download: two sessions fetching the same file
    # must not interleave bytes; the atomic replace makes the last one win
    part = f"{dest}.{os.getpid()}.{threading.get_ident()}.part"
    for attempt in range(retries):
        try:
            with requests.get(f"{GDAC}/{rel}", stream=True, timeout=timeout,
                              headers={"User-Agent": USER_AGENT}) as r:
                if 400 <= r.status_code < 500:
                    return Fetch.MISSING       # don't retry a definite answer
                r.raise_for_status()
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                if progress:
                    progress(0, total)
                with open(part, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        f.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, total)
                os.replace(part, dest)
            return Fetch.OK
        except Exception:
            if os.path.exists(part):
                os.remove(part)
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    return Fetch.UNREACHABLE


def profile_rel(row, wmo):
    """The float's profile file: Sprof.nc for BGC floats, prof.nc for core."""
    for key in ("sprof_path", "expected_rel"):
        v = row.get(key) if row is not None else None
        if isinstance(v, str) and v:
            return v
    kind = str(row.get("data_kind")) if row is not None else ""
    dac = str(row.get("dac")) if row is not None else ""
    return f"dac/{dac}/{wmo}/{wmo}{'_Sprof.nc' if kind == 'bgc' else '_prof.nc'}"


def meta_rel(dac, wmo):
    return f"dac/{dac}/{wmo}/{wmo}_meta.nc"


def tech_rel(dac, wmo):
    return f"dac/{dac}/{wmo}/{wmo}_tech.nc"


def fetch_cycle(root, dac, wmo, cycle, bgc):
    """One cycle's single-profile file: the B-file for a BGC float, else the
    core file, delayed-mode first. Returns (rel or None, Fetch)."""
    status = Fetch.MISSING
    for prefix in (("BD", "BR") if bgc else ("D", "R")):
        rel = f"dac/{dac}/{wmo}/profiles/{prefix}{wmo}_{int(cycle):03d}.nc"
        got = fetch(root, rel)
        if got is Fetch.OK:
            return rel, Fetch.OK
        if got is Fetch.UNREACHABLE:
            status = Fetch.UNREACHABLE      # could not verify: a connection issue
    return None, status


def fetch_cycles(root, dac, wmo, cycles, bgc, progress=None, workers=8):
    """Several cycles in parallel (latency-bound; capped to stay polite).
    Returns {cycle: (rel or None, Fetch)}; progress(done, total, cycle)."""
    out, done = {}, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_cycle, root, dac, wmo, c, bgc): c for c in cycles}
        for fut in as_completed(futs):
            c = futs[fut]
            try:
                out[c] = fut.result()
            except Exception:
                out[c] = (None, Fetch.UNREACHABLE)
            done += 1
            if progress:
                progress(done, len(cycles), c)
    return out
