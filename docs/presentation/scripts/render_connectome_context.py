#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy==2.5.5", "pillow==13.0.0", "matplotlib==3.11.2", "pyarrow==26.0.1"]
# ///
"""Project the official MaleCNS neuropil surfaces into a faint anatomical backdrop.

All real surface triangles are rasterized in frontal EM x-z coordinates. Native
mesh coordinates are nanometres; divide by 8 to align with the release's SWCs.
The surface silhouettes have uniform opacity so overlapping neuropils stay faint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import struct
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "docs/presentation/deck/public/assets"
PREFIX = "rois/fullbrain-roi-v4/mesh/"
BUCKET = "https://storage.googleapis.com/flyem-male-cns"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--skeletons", type=Path, help="Also redraw existing pathway cells")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    listing = args.cache / "listing.xml"
    if not listing.exists():
        with urlopen(f"{BUCKET}?prefix={PREFIX}&max-keys=1000", timeout=30) as response:
            listing.write_bytes(response.read())
    root = ET.fromstring(listing.read_bytes())
    ns = {"g": "http://doc.s3.amazonaws.com/2006-03-01"}
    if root.find("g:IsTruncated", ns).text != "false":
        raise ValueError("Incomplete mesh listing")
    files = []
    for node in root.findall("g:Contents", ns):
        key = node.find("g:Key", ns).text
        if key.endswith(".ngmesh"):
            files.append((key, int(node.find("g:Size", ns).text)))

    def fetch(item):
        key, size = item
        path = args.cache / key.split("/")[-1]
        if not path.exists() or path.stat().st_size != size:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "180",
                    "-o",
                    str(path),
                    BUCKET + "/" + quote(key, safe="/"),
                ],
                check=True,
            )
        if path.stat().st_size != size:
            raise ValueError(f"Incomplete mesh: {path}")
        return path

    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(fetch, files))
    meshes = []
    for path in paths:
        data = path.read_bytes()
        count = struct.unpack_from("<I", data)[0]
        vertices = np.frombuffer(data, dtype="<f4", count=count * 3, offset=4).reshape(-1, 3)
        faces = np.frombuffer(data, dtype="<u4", offset=4 + count * 12).reshape(-1, 3)
        if faces.max() >= count:
            raise ValueError(f"Mesh face index out of bounds: {path}")
        meshes.append((path, vertices[:, [0, 2]] / 8.0, faces))
    low = np.min([v.min(axis=0) for _, v, _ in meshes], axis=0)
    high = np.max([v.max(axis=0) for _, v, _ in meshes], axis=0)
    padding = (high - low) * 0.025
    low, high = low - padding, high + padding
    width = 1800
    height = round(width * (high[1] - low[1]) / (high[0] - low[0]))
    whole = Image.new("L", (width, height), 0)
    boundaries = Image.new("L", (width, height), 0)
    record = []
    for i, (path, vertices, faces) in enumerate(meshes, 1):
        pixels = (vertices - low) / (high - low) * np.array([width - 1, height - 1])
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for face in faces:
            draw.polygon([tuple(point) for point in pixels[face]], fill=255)
        whole = ImageChops.lighter(whole, mask)
        edge = mask.filter(ImageFilter.FIND_EDGES)
        boundaries = ImageChops.lighter(boundaries, edge)
        record.append(
            {
                "region": path.stem,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "vertices": len(vertices),
                "triangles": len(faces),
            }
        )
        if i % 10 == 0:
            print(f"Projected {i}/{len(meshes)} real neuropil surfaces", flush=True)
    # Single opacity per pixel: no artificial darkening where surfaces overlap.
    alpha = np.maximum(np.asarray(whole) * 0.12, np.asarray(boundaries) * 0.20).astype(np.uint8)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = [159, 171, 179]
    rgba[:, :, 3] = alpha
    Image.fromarray(rgba).save(ASSETS / "connectome-brain-context.png")
    metadata = {
        "source": BUCKET + "/" + PREFIX,
        "license": "CC BY 4.0",
        "projection": "Frontal EM x-z; actual neuropil triangle silhouettes and boundaries",
        "mesh_native_units": "nm",
        "swc_units": "8 nm; mesh vertices divided by 8",
        "orientation": "Frontal EM x-z: anatomical R appears at image left, L at image right",
        "extent": [float(low[0]), float(high[0]), float(high[1]), float(low[1])],
        "fill_opacity": 0.12,
        "boundary_opacity": 0.20,
        "regions": record,
    }
    (ASSETS / "connectome-brain-context.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Rendered {len(meshes)} neuropil surfaces into registered brain context", flush=True)
    if args.skeletons:
        renderer = runpy.run_path(str(Path(__file__).with_name("render_connectome_pathways.py")))
        evidence_path = ASSETS / "connectome-pathways-provenance.json"
        evidence = json.loads(evidence_path.read_text())
        for pathway in evidence["paths"]:
            pairs = pathway.get("paired_paths")
            nodes = (
                [n["body_id"] for pair in pairs for n in pair["neurons"]]
                if pairs
                else [n["body_id"] for n in pathway["neurons"]]
            )
            colours = [c for pair in pairs for c in pair["neuron_colours"]] if pairs else None
            renderer["morphology"](
                nodes,
                args.skeletons,
                ASSETS / f"connectome-{pathway['key']}-cells.png",
                colours,
            )
        evidence["anatomical_context"] = {
            "source": metadata["source"],
            "metadata": "connectome-brain-context.json",
            "metadata_sha256": hashlib.sha256(
                (ASSETS / "connectome-brain-context.json").read_bytes()
            ).hexdigest(),
            "registration": "Neuropil vertices in nm / 8 match SWC coordinates; shared x-z bounds",
        }
        evidence["morphology"] = (
            "Frontal EM x-z projection, shared camera bounds from the official neuropil surfaces. "
            "Descending axons below the brain surface extent are cropped in the figure."
        )
        evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
        print("Updated all pathway cell figures and their context provenance", flush=True)


if __name__ == "__main__":
    main()
