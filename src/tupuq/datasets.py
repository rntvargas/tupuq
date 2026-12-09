"""Download and cache public workload traces.

Traces come from the Parallel Workloads Archive (PWA, Feitelson, Tsafrir and
Krakov, 2014). The archive's own server is tried first; when it refuses
automated downloads, a GitHub mirror of the same files is used. Every file is
checked against the SHA-256 of the uncompressed SWF before it is accepted.

Please cite the archive and acknowledge the original log providers listed in
each file's header when you publish results obtained with these traces.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

from .trace import Trace, read_swf

__all__ = ["TRACES", "available", "data_dir", "fetch", "load"]

_PWA = "https://www.cs.huji.ac.il/labs/parallel/workload"
_MIRROR = "https://raw.githubusercontent.com/DIR-LAB/deep-batch-scheduler/master/data"

#: Registry of supported traces: PWA directory, file name and SHA-256 of the SWF text.
TRACES: dict[str, dict[str, str]] = {
    "SDSC-SP2": {
        "file": "SDSC-SP2-1998-4.2-cln.swf",
        "pwa": "l_sdsc_sp2",
        "sha256": "64bc6c621c97fe10e74cfc6a8c568ba544fddd99c4f810473027dca99efc2ed1",
    },
    "CTC-SP2": {
        "file": "CTC-SP2-1996-3.1-cln.swf",
        "pwa": "l_ctc_sp2",
        "sha256": "4a5b883596d3c109ffee2eec648abf204dd0f1596561182f44afc327ce073573",
    },
    "HPC2N": {
        "file": "HPC2N-2002-2.2-cln.swf",
        "pwa": "l_hpc2n",
        "sha256": "77b8993c73ae438385f6c0015708251f52dc316267b03ac19a406fbea2802afa",
    },
    "SDSC-BLUE": {
        "file": "SDSC-BLUE-2000-4.2-cln.swf",
        "pwa": "l_sdsc_blue",
        "sha256": "13892839f430583231a14bb811fd50a31b5b529eb37faacdbbefb71e73390e3e",
    },
    "ANL-Intrepid": {
        "file": "ANL-Intrepid-2009-1.swf",
        "pwa": "l_anl_int",
        "sha256": "14e9be4f9ce1913f3240e2494ca83f3224a082e7cd44a9eef3071f583ac4e5a6",
    },
    "RICC": {
        "file": "RICC-2010-2.swf",
        "pwa": "l_ricc",
        "sha256": "bdb8fd8e560e99599996f16b16580ea22645f7ca8a491df4f244d179baaea21e",
    },
}


def available() -> list[str]:
    """Names of the traces in the registry."""
    return sorted(TRACES)


def data_dir() -> Path:
    """Cache directory: ``$TUPUQ_DATA`` or ``~/.cache/tupuq``."""
    root = os.environ.get("TUPUQ_DATA")
    return Path(root) if root else Path.home() / ".cache" / "tupuq"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, timeout: float) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "tupuq-trace-fetcher"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)


def fetch(name: str, directory: str | Path | None = None, *, timeout: float = 120.0) -> Path:
    """Return the path of a verified local copy of trace ``name``, downloading it if needed."""
    if name not in TRACES:
        raise KeyError(f"unknown trace {name!r}; available: {', '.join(available())}")
    entry = TRACES[name]
    folder = Path(directory) if directory is not None else data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / entry["file"]
    if target.exists() and _sha256(target) == entry["sha256"]:
        return target

    sources = [
        (f"{_PWA}/{entry['pwa']}/{entry['file']}.gz", True),
        (f"{_MIRROR}/{entry['file']}", False),
    ]
    errors = []
    for url, compressed in sources:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            raw = Path(tmp) / "download"
            try:
                _download(url, raw, timeout)
                if compressed:
                    with gzip.open(raw, "rb") as src, open(Path(tmp) / "plain", "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    raw = Path(tmp) / "plain"
            except (OSError, EOFError) as exc:  # network errors, HTML error pages that are not gzip
                errors.append(f"{url}: {exc}")
                continue
            digest = _sha256(raw)
            if digest != entry["sha256"]:
                errors.append(f"{url}: checksum mismatch ({digest[:12]}...)")
                continue
            shutil.move(str(raw), target)
            return target
    raise RuntimeError(f"could not obtain {entry['file']}:\n  " + "\n  ".join(errors))


def load(name: str, directory: str | Path | None = None, **kwargs) -> Trace:
    """Fetch (if needed) and read a registered trace."""
    return read_swf(fetch(name, directory), name=name, **kwargs)
