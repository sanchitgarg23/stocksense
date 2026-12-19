"""Download the M5 archive from Zenodo, verify it, and extract the needed CSVs.

Rules:
- Retry a failed download `retries` more times, then stop with the exact error.
- If the archive's MD5 is wrong, delete it and stop. Never fall back to other data.
- Extract only the configured files, by file name, into raw_dir.
- Skip everything when the archive is present with the right MD5 and every
  extracted file matches its archive entry (size and CRC-32).
"""

from __future__ import annotations

import hashlib
import os
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path

from stocksense.config import Config

USER_AGENT = "stocksense-data-download/0.1"
_CHUNK = 1 << 20

Fetch = Callable[[str, Path, int], None]
Log = Callable[[str], None]


class DownloadError(RuntimeError):
    """Download, checksum or extraction failed. The message is the exact cause."""


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _crc32(path: Path) -> int:
    crc = 0
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            crc = zlib.crc32(block, crc)
    return crc & 0xFFFFFFFF


def fetch_url(url: str, dest: Path, timeout: int) -> None:
    """Stream `url` to `dest` via a .part file, renamed only when complete."""
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as out:
            for block in iter(lambda: response.read(_CHUNK), b""):
                out.write(block)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)


def download_with_retries(
    url: str,
    dest: Path,
    retries: int,
    wait_seconds: float,
    timeout: int,
    fetch: Fetch = fetch_url,
    sleep: Callable[[float], None] = time.sleep,
    log: Log = print,
) -> int:
    """Try 1 + `retries` times. Returns the number of attempts used."""
    attempts = retries + 1
    for attempt in range(1, attempts + 1):
        try:
            log(f"Downloading {url} (attempt {attempt}/{attempts})")
            fetch(url, dest, timeout)
            return attempt
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            dest.unlink(missing_ok=True)
            log(f"  attempt {attempt} failed: {exc!r}")
            if attempt == attempts:
                raise DownloadError(f"Download failed after {attempts} attempts: {exc!r}") from exc
            sleep(wait_seconds)
    raise AssertionError("unreachable")


def _entries(zf: zipfile.ZipFile, names: tuple[str, ...]) -> dict[str, zipfile.ZipInfo]:
    """Map each wanted file name to its archive entry, matching on base name."""
    found: dict[str, list[zipfile.ZipInfo]] = {n: [] for n in names}
    for info in zf.infolist():
        base = info.filename.rsplit("/", 1)[-1]
        if base in found and not info.is_dir():
            found[base].append(info)
    missing = [n for n, infos in found.items() if not infos]
    if missing:
        listing = ", ".join(i.filename for i in zf.infolist())
        raise DownloadError(f"Archive is missing {missing}. It contains: {listing}")
    duplicated = [n for n, infos in found.items() if len(infos) > 1]
    if duplicated:
        raise DownloadError(f"Archive has more than one entry for {duplicated}")
    return {n: infos[0] for n, infos in found.items()}


def extracted_files_match(archive: Path, raw_dir: Path, names: tuple[str, ...]) -> bool:
    """True if every file exists in raw_dir with the size and CRC-32 of its archive entry."""
    with zipfile.ZipFile(archive) as zf:
        entries = _entries(zf, names)
    for name, info in entries.items():
        path = raw_dir / name
        if not path.is_file() or path.stat().st_size != info.file_size or _crc32(path) != info.CRC:
            return False
    return True


def extract(archive: Path, raw_dir: Path, names: tuple[str, ...], log: Log = print) -> None:
    """Extract only `names` (by base name) into raw_dir. zipfile checks each CRC while reading."""
    with zipfile.ZipFile(archive) as zf:
        for name, info in _entries(zf, names).items():
            dest = raw_dir / name  # base name only: entries cannot write outside raw_dir
            part = dest.with_name(dest.name + ".part")
            try:
                with zf.open(info) as src, part.open("wb") as out:
                    for block in iter(lambda: src.read(_CHUNK), b""):
                        out.write(block)
                os.replace(part, dest)
            finally:
                part.unlink(missing_ok=True)
            log(f"  extracted {name} ({info.file_size:,} bytes)")


def _check_md5(archive: Path, expected: str, log: Log) -> None:
    actual = md5sum(archive)
    if actual != expected:
        size = archive.stat().st_size
        archive.unlink()
        raise DownloadError(
            f"MD5 mismatch for {archive.name}: expected {expected}, got {actual} ({size:,} bytes). File deleted."
        )
    log(f"MD5 OK: {actual}")


def ensure_raw_data(
    cfg: Config,
    fetch: Fetch = fetch_url,
    sleep: Callable[[float], None] = time.sleep,
    log: Log = print,
) -> str:
    """Make raw_dir hold verified copies of the configured files. Returns what was done."""
    d = cfg.data.m5.download
    raw_dir = cfg.paths.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / d.archive_file

    if archive.is_file():
        log(f"Found {archive.name}; verifying MD5")
        _check_md5(archive, d.md5, log)
        if extracted_files_match(archive, raw_dir, d.extract):
            log("Extracted files match the archive; nothing to do.")
            return "skipped"
        log("Extracting from the existing archive")
        extract(archive, raw_dir, d.extract, log)
        status = "extracted"
    else:
        download_with_retries(d.url, archive, d.retries, d.retry_wait_seconds, d.timeout_seconds, fetch, sleep, log)
        _check_md5(archive, d.md5, log)
        extract(archive, raw_dir, d.extract, log)
        status = "downloaded"

    if not extracted_files_match(archive, raw_dir, d.extract):
        raise DownloadError("Extracted files do not match the archive after extraction")
    return status


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _actuals_problem(path: Path, size_bytes: int, sha256: str) -> str | None:
    """None if the file has the pinned size and SHA-256, else what is wrong."""
    size = path.stat().st_size
    if size != size_bytes:
        return f"size {size:,} bytes, expected {size_bytes:,}"
    actual = sha256sum(path)
    if actual != sha256:
        return f"SHA-256 {actual}, expected {sha256}"
    return None


def ensure_actuals(
    cfg: Config,
    fetch: Fetch = fetch_url,
    sleep: Callable[[float], None] = time.sleep,
    log: Log = print,
) -> str:
    """Make raw_dir hold the pinned evaluation-period actuals file. Returns what was done.

    A present file that fails the size or SHA-256 check is deleted and fetched again.
    A fetched file that fails it is deleted and the run stops: no other file is accepted.
    """
    a = cfg.data.m5.actuals
    d = cfg.data.m5.download
    raw_dir = cfg.paths.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / a.file
    if path.is_file():
        problem = _actuals_problem(path, a.size_bytes, a.sha256)
        if problem is None:
            log(f"Found {a.file}; size and SHA-256 match. Nothing to do.")
            return "skipped"
        log(f"Found {a.file} but {problem}; deleting it and downloading again")
        path.unlink()
    download_with_retries(a.url, path, d.retries, d.retry_wait_seconds, d.timeout_seconds, fetch, sleep, log)
    problem = _actuals_problem(path, a.size_bytes, a.sha256)
    if problem is not None:
        path.unlink()
        raise DownloadError(f"{a.file} from {a.url} has {problem}. File deleted.")
    log(f"SHA-256 OK: {a.sha256} ({a.size_bytes:,} bytes)")
    return "downloaded"
