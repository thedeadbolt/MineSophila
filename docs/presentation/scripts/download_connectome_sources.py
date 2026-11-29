#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = ["pyarrow==26.0.1"]
# ///
"""Cache the official MaleCNS sources needed by render_connectome_pathways.py.

Requires pyarrow. Uses HTTP ranges to read the Arrow file's descending-weight
prefix through the first batch below five synapses. Raw data is kept in --cache,
never in the presentation asset directory. Existing complete batches are reused.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import pyarrow.ipc as ipc

BASE = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
WEIGHTS = "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
ANNOTATIONS = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
ANNOTATION_SHA = "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2"


def read_url(url, first=None, last=None):
    headers = {} if first is None else {"Range": f"bytes={first}-{last}"}
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                if first is not None:
                    expected = f"bytes {first}-{last}/"
                    if response.status != 206 or not response.headers.get(
                        "Content-Range", ""
                    ).startswith(expected):
                        raise ValueError("Server did not return the requested byte range")
                data = response.read()
                if first is not None and len(data) != last - first + 1:
                    raise ValueError("Incomplete source byte range")
                return data
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Download failed")


def footer_blocks(footer):
    """Decode Arrow Footer.recordBatches, a vector of 24-byte Block structs."""
    root = struct.unpack_from("<I", footer, 0)[0]
    vtable = root - struct.unpack_from("<i", footer, root)[0]
    field = root + struct.unpack_from("<H", footer, vtable + 4 + 2 * 3)[0]
    vector = field + struct.unpack_from("<I", footer, field)[0]
    count = struct.unpack_from("<I", footer, vector)[0]
    return [struct.unpack_from("<qi4xq", footer, vector + 4 + 24 * i) for i in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    args = parser.parse_args()
    root = args.cache
    root.mkdir(parents=True, exist_ok=True)
    annotations = root / ANNOTATIONS
    if (
        not annotations.exists()
        or hashlib.sha256(annotations.read_bytes()).hexdigest() != ANNOTATION_SHA
    ):
        annotations.write_bytes(read_url(BASE + ANNOTATIONS))
    if hashlib.sha256(annotations.read_bytes()).hexdigest() != ANNOTATION_SHA:
        raise ValueError("Annotations do not match the pinned release")
    url = BASE + WEIGHTS
    with urlopen(Request(url, method="HEAD"), timeout=30) as response:
        size = int(response.headers["Content-Length"])
    tail = read_url(url, size - 10, size - 1)
    if tail[-6:] != b"ARROW1":
        raise ValueError("Expected an Arrow IPC file")
    length = struct.unpack("<I", tail[:4])[0]
    footer = read_url(url, size - length - 10, size - 1)
    blocks = footer_blocks(footer[:-10])
    schema_path = root / "schema.arrow"
    # A sparse local file holds only the schema/footer. Batches are separate files.
    with schema_path.open("wb") as out:
        out.truncate(size)
        out.write(read_url(url, 0, blocks[0][0] - 1))
        out.seek(size - length - 10)
        out.write(footer)
    schema = ipc.open_file(schema_path).schema
    batches = root / "batches"
    batches.mkdir(exist_ok=True)

    def get(index):
        offset, metadata, body = blocks[index]
        path = batches / f"{index:04d}.arrow"
        expected = metadata + body
        if not path.exists() or path.stat().st_size != expected:
            data = read_url(url, offset, offset + expected - 1)
            ipc.read_record_batch(ipc.read_message(io.BytesIO(data)), schema)
            path.write_bytes(data)
        batch = ipc.read_record_batch(ipc.read_message(path.read_bytes()), schema)
        return int(batch["weight"][-1].as_py())

    with ThreadPoolExecutor(max_workers=6) as pool:
        for first in range(0, len(blocks), 6):
            results = list(pool.map(get, range(first, min(first + 6, len(blocks)))))
            print(
                f"Connection batches through {first + len(results) - 1}: minimum {min(results)}",
                flush=True,
            )
            if min(results) < 5:
                break
        else:
            raise ValueError("No below-cutoff batch found")
    print(f"Sources ready in {root}")


if __name__ == "__main__":
    main()
