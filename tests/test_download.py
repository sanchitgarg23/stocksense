"""Download, checksum, retry and extraction behaviour, using local file:// archives."""

from __future__ import annotations

import copy
import hashlib
import urllib.error
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from conftest import synthetic_config
from stocksense.config import Config, ConfigError, parse_config
from stocksense.data.download import DownloadError, download_with_retries, ensure_actuals, ensure_raw_data, fetch_url

WANTED = ("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv")
REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _make_archive(path: Path, include: tuple[str, ...] = WANTED) -> str:
    """Zip with the wanted files in a subfolder plus files that must not be extracted."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in include:
            zf.writestr(f"m5/{name}", f"content of {name}\n" * 50)
        zf.writestr("m5/sample_submission.csv", "id,F1\n")
        zf.writestr("m5/sales_train_validation.csv", "not wanted\n")
    return hashlib.md5(path.read_bytes()).hexdigest()


def _config(tmp_path: Path, source: Path, md5: str, **extra: Any) -> Config:
    return synthetic_config(
        tmp_path / "project",
        **{
            "data.m5.download.url": "https://example.invalid/m5.zip",
            "data.m5.download.md5": md5,
            "data.m5.download.retry_wait_seconds": 0,
            **extra,
        },
    )


def _local_fetch(source: Path, calls: list[str] | None = None):
    def fetch(url: str, dest: Path, timeout: int) -> None:
        if calls is not None:
            calls.append(url)
        fetch_url(source.as_uri(), dest, timeout)

    return fetch


def test_download_verifies_and_extracts_only_wanted_files(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    cfg = _config(tmp_path, source, _make_archive(source))
    calls: list[str] = []
    assert ensure_raw_data(cfg, fetch=_local_fetch(source, calls), log=lambda _: None) == "downloaded"
    assert len(calls) == 1
    files = sorted(p.name for p in cfg.paths.raw_dir.iterdir())
    assert files == sorted([*WANTED, "m5-forecasting-accuracy.zip"])
    assert (cfg.paths.raw_dir / "calendar.csv").read_text().startswith("content of calendar.csv")


def test_second_run_skips_when_files_are_valid(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    cfg = _config(tmp_path, source, _make_archive(source))
    ensure_raw_data(cfg, fetch=_local_fetch(source), log=lambda _: None)
    calls: list[str] = []
    assert ensure_raw_data(cfg, fetch=_local_fetch(source, calls), log=lambda _: None) == "skipped"
    assert calls == []


def test_modified_csv_is_re_extracted_without_download(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    cfg = _config(tmp_path, source, _make_archive(source))
    ensure_raw_data(cfg, fetch=_local_fetch(source), log=lambda _: None)
    (cfg.paths.raw_dir / "sell_prices.csv").write_text("tampered\n")
    calls: list[str] = []
    assert ensure_raw_data(cfg, fetch=_local_fetch(source, calls), log=lambda _: None) == "extracted"
    assert calls == []
    assert (cfg.paths.raw_dir / "sell_prices.csv").read_text().startswith("content of sell_prices.csv")


def test_wrong_checksum_deletes_file_and_stops(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    _make_archive(source)
    cfg = _config(tmp_path, source, "0" * 32)
    with pytest.raises(DownloadError, match="MD5 mismatch.*File deleted"):
        ensure_raw_data(cfg, fetch=_local_fetch(source), log=lambda _: None)
    assert list(cfg.paths.raw_dir.iterdir()) == []  # archive deleted, nothing extracted


def test_existing_archive_with_wrong_checksum_is_deleted(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    _make_archive(source)
    cfg = _config(tmp_path, source, "0" * 32)
    cfg.paths.raw_dir.mkdir(parents=True)
    (cfg.paths.raw_dir / "m5-forecasting-accuracy.zip").write_bytes(source.read_bytes())
    with pytest.raises(DownloadError, match="MD5 mismatch"):
        ensure_raw_data(cfg, fetch=_local_fetch(source), log=lambda _: None)
    assert not (cfg.paths.raw_dir / "m5-forecasting-accuracy.zip").exists()


def test_missing_file_in_archive_stops_with_listing(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    cfg = _config(tmp_path, source, _make_archive(source, include=("calendar.csv", "sell_prices.csv")))
    with pytest.raises(DownloadError, match=r"missing \['sales_train_evaluation.csv'\]"):
        ensure_raw_data(cfg, fetch=_local_fetch(source), log=lambda _: None)
    assert not (cfg.paths.raw_dir / "calendar.csv").exists()  # nothing extracted from an incomplete archive


def test_retries_then_succeeds(tmp_path: Path) -> None:
    source = tmp_path / "source.zip"
    _make_archive(source)
    attempts: list[int] = []
    sleeps: list[float] = []

    def flaky(url: str, dest: Path, timeout: int) -> None:
        attempts.append(1)
        if len(attempts) < 3:
            raise urllib.error.URLError("temporary failure")
        fetch_url(source.as_uri(), dest, timeout)

    used = download_with_retries("https://x.invalid", tmp_path / "a.zip", 3, 2, 5, flaky, sleeps.append, lambda _: None)
    assert used == 3 and sleeps == [2, 2]
    assert (tmp_path / "a.zip").read_bytes() == source.read_bytes()


def test_gives_up_after_retries_with_exact_error(tmp_path: Path) -> None:
    calls: list[int] = []

    def down(url: str, dest: Path, timeout: int) -> None:
        calls.append(1)
        raise urllib.error.URLError("[Errno 8] nodename nor servname provided")

    with pytest.raises(DownloadError, match="after 4 attempts.*nodename nor servname"):
        download_with_retries("https://x.invalid", tmp_path / "a.zip", 3, 0, 5, down, lambda _: None, lambda _: None)
    assert len(calls) == 4
    assert not (tmp_path / "a.zip").exists()


def test_real_fetch_reports_unreachable_host(tmp_path: Path) -> None:
    with pytest.raises(urllib.error.URLError):
        fetch_url("file:///definitely/not/here.zip", tmp_path / "a.zip", 5)
    assert not (tmp_path / "a.zip").exists() and not (tmp_path / "a.zip.part").exists()


@pytest.fixture()
def raw_cfg() -> dict[str, Any]:
    return yaml.safe_load(REPO_CONFIG.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("md5", "86F57416A314197F40A17CC6FC60CBB4", "md5"),
        ("md5", "abc", "md5"),
        ("url", "http://zenodo.org/x.zip", "https://"),
        ("extract", ["sales_train_evaluation.csv", "sell_prices.csv"], "calendar"),
        ("extract", ["calendar.csv", "sell_prices.csv"], "sales_files"),
        ("extract", ["../calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv"], "plain file names"),
        ("retries", -1, "retries"),
    ],
)
def test_invalid_download_config_rejected(raw_cfg: dict[str, Any], key: str, value: Any, match: str) -> None:
    bad = copy.deepcopy(raw_cfg)
    bad["data"]["m5"]["download"][key] = value
    with pytest.raises(ConfigError, match=match):
        parse_config(bad)


def test_repo_download_config_matches_spec(raw_cfg: dict[str, Any]) -> None:
    d = parse_config(raw_cfg).data.m5.download
    assert d.record_url == "https://zenodo.org/records/12636070"
    assert d.md5 == "86f57416a314197f40a17cc6fc60cbb4"
    assert d.retries == 3
    assert d.extract == WANTED


# --- Evaluation-period actuals: pinned size and SHA-256 -------------------------------------

def _actuals_source(tmp_path: Path, body: bytes = b"item_id,dept_id\nA,B\n") -> tuple[Path, str, int]:
    src = tmp_path / "actuals_source.csv"
    src.write_bytes(body)
    return src, hashlib.sha256(body).hexdigest(), len(body)


def _actuals_config(tmp_path: Path, sha: str, size: int) -> Config:
    return synthetic_config(
        tmp_path / "project",
        **{
            "data.m5.actuals.url": "https://example.invalid/actuals.csv",
            "data.m5.actuals.sha256": sha,
            "data.m5.actuals.size_bytes": size,
            "data.m5.download.retry_wait_seconds": 0,
        },
    )


def test_actuals_downloaded_and_verified(tmp_path: Path) -> None:
    src, sha, size = _actuals_source(tmp_path)
    cfg = _actuals_config(tmp_path, sha, size)
    assert ensure_actuals(cfg, fetch=_local_fetch(src), log=lambda _: None) == "downloaded"
    assert (cfg.paths.raw_dir / cfg.data.m5.actuals.file).read_bytes() == src.read_bytes()
    calls: list[str] = []
    assert ensure_actuals(cfg, fetch=_local_fetch(src, calls), log=lambda _: None) == "skipped"
    assert calls == []


def test_actuals_with_wrong_sha256_deleted_and_refused(tmp_path: Path) -> None:
    src, _, size = _actuals_source(tmp_path)
    cfg = _actuals_config(tmp_path, "0" * 64, size)
    with pytest.raises(DownloadError, match="SHA-256"):
        ensure_actuals(cfg, fetch=_local_fetch(src), log=lambda _: None)
    assert not (cfg.paths.raw_dir / cfg.data.m5.actuals.file).exists()


def test_actuals_with_wrong_size_deleted_and_refused(tmp_path: Path) -> None:
    src, sha, size = _actuals_source(tmp_path)
    cfg = _actuals_config(tmp_path, sha, size + 1)
    with pytest.raises(DownloadError, match="size"):
        ensure_actuals(cfg, fetch=_local_fetch(src), log=lambda _: None)
    assert not (cfg.paths.raw_dir / cfg.data.m5.actuals.file).exists()


def test_tampered_local_actuals_replaced_by_pinned_file(tmp_path: Path) -> None:
    src, sha, size = _actuals_source(tmp_path)
    cfg = _actuals_config(tmp_path, sha, size)
    path = cfg.paths.raw_dir / cfg.data.m5.actuals.file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"item_id,dept_id\nA,X\n")  # same size, different content
    assert ensure_actuals(cfg, fetch=_local_fetch(src), log=lambda _: None) == "downloaded"
    assert path.read_bytes() == src.read_bytes()


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("sha256", "ABC", "sha256"),
        ("sha256", "g" * 64, "sha256"),
        ("url", "http://drive.google.com/x", "https://"),
        ("file", "../sales_test_evaluation.csv", "plain file name"),
        ("days", 27, "horizon_days"),
        ("extra_key", 1, "extra_key"),
    ],
)
def test_invalid_actuals_config_rejected(raw_cfg: dict[str, Any], key: str, value: Any, match: str) -> None:
    bad = copy.deepcopy(raw_cfg)
    bad["data"]["m5"]["actuals"][key] = value
    with pytest.raises(ConfigError, match=match):
        parse_config(bad)


def test_repo_actuals_config_is_pinned(raw_cfg: dict[str, Any]) -> None:
    a = parse_config(raw_cfg).data.m5.actuals
    assert a.file == "sales_test_evaluation.csv"
    assert a.sha256 == "73773250dd7f7464f7a1bf3a54874dc7fc8cbb49885cd0bf1efe09bf48fd930d"
    assert a.size_bytes == 3_260_569
    assert (a.first_day, a.days, a.expected_series) == (1942, 28, 30490)
    assert a.source_url == "https://github.com/Mcompetitions/M5-methods"
