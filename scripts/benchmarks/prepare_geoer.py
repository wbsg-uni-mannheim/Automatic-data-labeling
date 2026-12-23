"""Prepare GeoER-SG (OpenStreetMap vs Foursquare, Singapore) from the pinned upstream release."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path

from _common import clusters_from_pairs, write_pairs_jsonl, write_table, write_valid_ids

GEO_FIELDS = ["name", "latitude", "longitude", "address", "postalCode"]
GEO_BLOBS = {
    "train": "4a0ecb5a0b0ea1f8df2ee2e9e1762f5b44a7eaf6",
    "valid": "6cf98d24a8a4c77bbe204697ffb25faf03d0d4c5",
    "test": "8bfc774d622114f120c68d934a0b8fefcff3affb",
}


def profile(text):
    fields = re.split(r"(?:^| )COL (\w+) VAL ", text)
    if fields[0] or fields[1::2] != GEO_FIELDS:
        raise ValueError("Unexpected GeoER schema")
    return dict(zip(GEO_FIELDS, (value.strip() for value in fields[2::2])))


def read_geo(src):
    splits = {}
    for split, expected in GEO_BLOBS.items():
        data = (src / f"{split}.txt").read_bytes()
        blob = b"blob " + str(len(data)).encode() + b"\0" + data
        if hashlib.sha1(blob).hexdigest() != expected:
            raise ValueError(f"GeoER {split} differs from upstream")
        rows = [line.split("\t") for line in data.decode().splitlines()]
        splits[split] = [(profile(a), profile(b), int(label)) for a, b, label in rows]
    return splits


def record_id(record, side):
    content = json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
    return side + "_" + hashlib.sha256(content).hexdigest()[:24]


def prepare(name, src, out):
    left, right, splits, seen = {}, {}, {}, set()
    for split, rows in read_geo(src).items():
        pairs = []
        for a, b, label in rows:
            lid, rid = record_id(a, "l"), record_id(b, "r")
            if label not in (0, 1) or (lid, rid) in seen:
                raise ValueError(f"Invalid or repeated pair in {split}")
            seen.add((lid, rid))
            left[lid], right[rid] = {"id": lid, **a}, {"id": rid, **b}
            pairs.append({"id_left": lid, "id_right": rid, "label": label})
        splits[split] = pairs
    train = splits["train"]
    clusters = clusters_from_pairs(train)
    for split, pairs in splits.items():
        write_pairs_jsonl(out / f"{name}-{'gs' if split == 'test' else split}.json.gz", pairs, left, right, GEO_FIELDS, clusters)
    write_valid_ids(out / f"{name}-valid.csv", splits["valid"])
    for side, source, key in [("left", left, "id_left"), ("right", right, "id_right")]:
        write_table(out / f"{name}-train-{side}.csv", [source[i] for i in sorted({p[key] for p in train})], GEO_FIELDS, clusters)
    with (out / "heldout_pairs.csv").open("w", newline="") as stream:  # validation and test pairs, not to be labeled
        writer = csv.writer(stream)
        writer.writerow(["id_left", "id_right"])
        writer.writerows((p["id_left"], p["id_right"]) for p in splits["valid"] + splits["test"])
    manifest = {
        "source": "https://github.com/PasqualeTurin/Geo-ER/tree/83063f7095539acca6317c04251307461c93752a",
        "splits": {s: {"pairs": len(p), "positives": sum(x["label"] for x in p)} for s, p in splits.items()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="folder osm_fsq/sin of the Geo-ER repository (train.txt, valid.txt, test.txt)")
    parser.add_argument("--output-root", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    dest = args.output_root / "geoer-sg"
    if dest.exists():
        parser.error(f"Output already exists: {dest}")
    with tempfile.TemporaryDirectory(dir=args.output_root) as tmp:
        stage = Path(tmp) / "geoer-sg"
        prepare("geoer-sg", args.src, stage)
        stage.rename(dest)
