"""Download the Stanford thermoacoustic dataset (206 recordings, 12.3 GB).

Akoush, Vignat, Finley, Chung, Ihme, "Thermoacoustic Instability Experimental
Dataset for Fuel-Flexible Combustion Systems", doi.org/10.25740/fs912pm2448,
licensed CC BY-NC-SA 4.0: cite it, no commercial use, share alike.

Files are verified against the repository's MD5 sums; finished files are
skipped, so an interrupted download can simply be started again.

Run:  python -m tcn.download_data
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tcn.real_data_catalog import DATA_DIR

RECORD = "https://purl.stanford.edu/fs912pm2448.json"
FILES = "https://stacks.stanford.edu/file/fs912pm2448/"


def _open(url: str):
    # The server drops Python's default client name, so give the script's own.
    request = urllib.request.Request(url, headers={"User-Agent": "helios-dataset-downloader/1.0"})
    return urllib.request.urlopen(request, timeout=60)


def list_files() -> list[dict]:
    with _open(RECORD) as response:
        record = json.load(response)
    files = [f for group in record["structural"]["contains"] for f in group["structural"]["contains"]]
    return [
        {
            "name": f["filename"],
            "size": f["size"],
            "md5": next(d["digest"] for d in f["hasMessageDigests"] if d["type"] == "md5"),
        }
        for f in files
    ]


def fetch(item: dict, attempts: int = 4) -> str:
    name = item["name"]
    if Path(name).name != name:
        raise ValueError(f"unexpected path in record: {name}")
    target = DATA_DIR / name
    if target.exists() and target.stat().st_size == item["size"]:
        return "present"
    part = target.with_name(name + ".part")
    for attempt in range(attempts):
        try:
            md5 = hashlib.md5()
            with _open(FILES + urllib.parse.quote(name)) as r, part.open("wb") as out:
                while block := r.read(1 << 20):
                    md5.update(block)
                    out.write(block)
            if md5.hexdigest() != item["md5"]:
                raise OSError(f"{name}: checksum mismatch")
            part.replace(target)
            return "downloaded"
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)


def main(workers: int = 3) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(list_files(), key=lambda f: f["size"])
    with ThreadPoolExecutor(workers) as pool:
        for i, (item, state) in enumerate(zip(files, pool.map(fetch, files)), 1):
            print(f"[{i}/{len(files)}] {item['name']} {state}", flush=True)


if __name__ == "__main__":
    main()
