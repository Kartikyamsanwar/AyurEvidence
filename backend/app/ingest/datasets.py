"""Shared helpers for the bulk importers: cached downloads into data/raw/<dataset>/ and provenance rows.

Every bulk import writes one `dataset_imports` row (name, version, URL, licence, citation, counts), which the Data page
lists, so each number shown in the UI can be traced back to a public, citeable source.
"""

import csv
import gzip
import io
from pathlib import Path

import httpx
from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert

from app.config import DATA_DIR
from app.db.models import DatasetImport
from app.db.postgres import session_scope

RAW_DIR = DATA_DIR / "raw"
UA = {"User-Agent": "AyurEvidence/0.1 (academic seminar prototype; bulk dataset import)"}

csv.field_size_limit(2**31 - 1)


def raw_dir(dataset: str) -> Path:
    d = RAW_DIR / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(url: str, dest: Path, log=print, *, force: bool = False) -> Path:
    """Download `url` to `dest` once (skipped when the file already exists); streams to disk."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"  downloading {url}")
    with httpx.stream("GET", url, headers=UA, timeout=300, follow_redirects=True) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    log(f"    -> {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def read_tsv(path: Path, *, header: bool = True, fieldnames: list[str] | None = None):
    """Rows of a (optionally gzipped) TSV as dicts; quotes are literal characters in these files."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from read_tsv_text(f, header=header, fieldnames=fieldnames)


def read_tsv_text(f: io.TextIOBase, *, header: bool = True, fieldnames: list[str] | None = None):
    reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE,
                            fieldnames=None if header else fieldnames)
    for row in reader:
        yield {k: (v or "").strip() for k, v in row.items() if k is not None}


def record_import(key: str, *, name: str, version: str | None, url: str, licence: str, citation: str,
                  counts: dict, notes: str | None = None) -> None:
    values = dict(key=key, name=name, version=version, url=url, licence=licence, citation=citation,
                  counts=counts, notes=notes)
    with session_scope() as s:
        stmt = insert(DatasetImport).values(**values)
        s.execute(stmt.on_conflict_do_update(index_elements=["key"], set_={**{k: v for k, v in values.items() if k != "key"},
                                                                                "updated_at": func.now()}))
