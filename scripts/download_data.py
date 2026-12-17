"""Download and extract the M5 data (or make download).

Usage: python scripts/download_data.py [config.yaml]

Exits 1 with the exact error if Zenodo is unreachable, the checksum is wrong,
or a file is missing from the archive. It never substitutes other data.
"""

from __future__ import annotations

import sys
import zipfile

from stocksense.config import ConfigError, load_config
from stocksense.data.download import DownloadError, ensure_raw_data


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        cfg = load_config(args[0] if args else "config.yaml")
        status = ensure_raw_data(cfg)
    except (ConfigError, DownloadError, zipfile.BadZipFile, OSError) as exc:
        print(f"Download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    d = cfg.data.m5.download
    print(f"Raw data ready ({status}): {', '.join(d.extract)} in {cfg.paths.raw_dir}")
    print(f"Source: {d.record_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
