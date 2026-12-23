#!/usr/bin/env python3
"""Write one benchmark in the input layout of `third_party/sudowoodo_modern`.

Validation and test pairs are loaded and serialized exactly as for the Ditto
student (`scripts/training/train_ditto.py`, `COL <attr> VAL <value>`), so both
students see the same text. The pairs to pseudo-label come from one of:

* `--pool benchmark`: the benchmark training pairs (the setting of the
  Sudowoodo paper; their gold labels are kept only with `--gold-prefix`).
* `--pool candidates --candidates-csv faiss_candidates.csv`: the embedding
  retrieval pool of our workflows (columns `id1`, `id2` with source record IDs).

`--labeled-json-gz` puts a labeled set (e.g. 500 teacher labels) in front of
train.txt for the semi-supervised setting. Output files:
train.txt, valid.txt, test.txt, test_ids.csv, train_no_label.txt,
tableA.txt, tableB.txt, manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from third_party.ditto_modern.data import load_wdc_json_gz, serialize_entity  # noqa: E402


def _load_train_ditto():
    spec = importlib.util.spec_from_file_location("train_ditto", ROOT / "scripts/training/train_ditto.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_splits(config_path: Path, benchmark: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], int]:
    """Same loading steps as train_ditto.main(), without writing or training."""
    td = _load_train_ditto()
    payload = yaml.safe_load(config_path.read_text()) or {}
    defaults = td._coerce_mapping(payload.get("defaults"), "defaults")
    bcfg = td._coerce_mapping(payload["benchmarks"][benchmark], f"benchmarks.{benchmark}")
    fields = td._coerce_str_list(bcfg.get("fields"), "fields")
    aliases_raw = td._coerce_mapping(bcfg.get("field_aliases"), "field_aliases")
    aliases: Dict[str, List[str]] = {}
    for f in fields:
        raw = aliases_raw.get(f, [])
        aliases[f] = [x.strip() for x in raw.split(",")] if isinstance(raw, str) else [str(x) for x in raw]

    def norm(path: str, split: str) -> pd.DataFrame:
        return td._normalize_split_df(td._read_table(ROOT / path), fields=fields, field_aliases=aliases,
                                      split_name=split, benchmark=benchmark)

    train_df = norm(bcfg["train"], "train")
    if bool(bcfg.get("valid_pair_id_only", False)):
        lookup = td._resolve_valid_lookup_df(benchmark=benchmark, bcfg=bcfg, fields=fields,
                                             field_aliases=aliases, train_df=train_df)
        valid_df = td._build_valid_from_pair_ids(td._read_table(ROOT / bcfg["valid"]), train_df=lookup,
                                                 benchmark=benchmark)
    else:
        valid_df = norm(bcfg["valid"], "valid")
    test_df = norm(bcfg["test"], "test")
    if bool(bcfg.get("exclude_valid_from_train", defaults.get("exclude_valid_from_train", True))):
        valid_ids = set(valid_df["pair_id"].astype(str))
        train_df = train_df[~train_df["pair_id"].astype(str).isin(valid_ids)].reset_index(drop=True)
    max_field_len = int(bcfg.get("max_field_len", defaults.get("max_field_len", 350)))
    return train_df, valid_df, test_df, fields, max_field_len


def record_id(row: Dict[str, object], side: str) -> str:
    """Record ID of one side. train_ditto keeps only pair_id = '<left>#<right>'."""
    rid = str(row.get(f"id_{side}", "") or "")
    if rid:
        return rid
    parts = str(row.get("pair_id", "")).split("#", 1)
    if len(parts) != 2:
        return ""
    return parts[0] if side == "left" else parts[1]


def side_records(df: pd.DataFrame, side: str, fields: Sequence[str], max_field_len: int) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for row in df.to_dict(orient="records"):
        rid = record_id(row, side)
        if rid and rid not in out:
            out[rid] = serialize_entity(row, side, fields, max_field_len)
    return out


def pair_lines(df: pd.DataFrame, fields: Sequence[str], max_field_len: int, keep_labels: bool) -> List[str]:
    lines = []
    for row in df.to_dict(orient="records"):
        left = clean(serialize_entity(row, "left", fields, max_field_len))
        right = clean(serialize_entity(row, "right", fields, max_field_len))
        label = int(row["label"]) if keep_labels else 0
        lines.append(f"{left}\t{right}\t{label}")
    return lines


def pair_key(pair_id: str) -> str:
    pid = str(pair_id)
    parts = pid.split("#") if "#" in pid else pid.split("__")[:2]
    return "#".join(p.strip() for p in parts[:2])


def source_records(path: str, fields: Sequence[str], max_field_len: int) -> Dict[str, str]:
    """Serialize one source table the way the Ditto student serializes a pair side."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    out: Dict[str, str] = {}
    for row in table.to_dict(orient="records"):
        rid = str(row["id"]).strip()
        if rid and rid not in out:
            out[rid] = clean(serialize_entity({f"{f}_left": row.get(f, "") for f in fields}, "left", fields, max_field_len))
    return out


def clean(text: str) -> str:
    return text.replace("\t", " ").replace("\n", " ")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--config", default="configs/ditto/benchmarks_training.yaml")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pool", choices=["benchmark", "candidates"], required=True)
    ap.add_argument("--candidates-csv", default=None)
    ap.add_argument("--gold-prefix", type=int, default=0,
                    help="pool=benchmark only: keep gold labels on N shuffled benchmark pairs placed first "
                         "(semi-supervised setting of the Sudowoodo paper)")
    ap.add_argument("--labeled-json-gz", default=None,
                    help="labeled pairs (WDC pair format) placed first in train.txt")
    ap.add_argument("--paper-setup", action="store_true",
                    help="pool=benchmark only: data layout of the Sudowoodo paper. Pairs and the gold prefix "
                         "come from train+valid, record tables hold all train/valid/test records "
                         "(the full DeepMatcher tables A/B). valid.txt keeps the benchmark validation split.")
    ap.add_argument("--seed", type=int, default=0)
    # Pool setting of the paper runs (pool=candidates):
    ap.add_argument("--fields", default=None, help="comma-separated Ditto fields (default: from --config)")
    ap.add_argument("--left-csv", default=None, help="source table A; candidate IDs refer to its id column")
    ap.add_argument("--right-csv", default=None, help="source table B")
    ap.add_argument("--valid-json-gz", default=None, help="validation split of the Ditto student runs")
    ap.add_argument("--test-json-gz", default=None, help="test split of the Ditto student runs")
    ap.add_argument("--labeled-n", type=int, default=0,
                    help="with --labeled-json-gz: draw this many labeled pairs uniformly (seeded by --seed)")
    args = ap.parse_args()
    if args.paper_setup and args.pool != "benchmark":
        ap.error("--paper-setup needs --pool benchmark")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.valid_json_gz and args.test_json_gz:
        if not args.fields:
            ap.error("--valid-json-gz/--test-json-gz need --fields")
        fields, max_len = [f.strip() for f in args.fields.split(",")], 350
        valid_df, test_df = load_wdc_json_gz(args.valid_json_gz), load_wdc_json_gz(args.test_json_gz)
        train_df = valid_df.iloc[0:0]
    else:
        train_df, valid_df, test_df, fields, max_len = load_splits(ROOT / args.config, args.benchmark)

    if args.left_csv and args.right_csv:
        left, right = source_records(args.left_csv, fields, max_len), source_records(args.right_csv, fields, max_len)
        record_df = None
    else:
        record_df = pd.concat([train_df, valid_df, test_df], ignore_index=True) if args.paper_setup else train_df
    if record_df is not None:
        left = side_records(record_df, "left", fields, max_len)
        right = side_records(record_df, "right", fields, max_len)
    pair_df = pd.concat([train_df, valid_df], ignore_index=True) if args.paper_setup else train_df

    prefix: List[str] = []
    prefix_source = None
    if args.labeled_json_gz:
        labeled = load_wdc_json_gz(args.labeled_json_gz)
        if args.labeled_n:
            labeled = labeled.sample(n=args.labeled_n, random_state=args.seed).reset_index(drop=True)
        labeled_keys = {pair_key(pid) for pid in labeled["pair_id"]}
        prefix = pair_lines(labeled, fields, max_len, keep_labels=True)
        prefix_source = args.labeled_json_gz

    rng = random.Random(args.seed)
    gold_after_prefix = False
    if args.pool == "benchmark":
        order = list(range(len(pair_df)))
        rng.shuffle(order)
        shuffled = pair_df.iloc[order].reset_index(drop=True)
        if args.gold_prefix:
            if prefix:
                ap.error("--gold-prefix and --labeled-json-gz are exclusive")
            prefix = pair_lines(shuffled.iloc[: args.gold_prefix], fields, max_len, keep_labels=True)
            prefix_source = f"benchmark_gold_first_{args.gold_prefix}"
            # The upstream setting keeps the gold labels of all train pairs
            # for its pseudo-label diagnostics.
            body = pair_lines(shuffled.iloc[args.gold_prefix:], fields, max_len, keep_labels=True)
            gold_after_prefix = True
        else:
            body = pair_lines(shuffled, fields, max_len, keep_labels=False)
    else:
        if not args.candidates_csv:
            ap.error("--pool candidates needs --candidates-csv")
        cand = pd.read_csv(args.candidates_csv, dtype=str)
        missing = 0
        body = []
        skipped_labeled = 0
        for id1, id2 in zip(cand["id1"], cand["id2"]):
            if prefix and f"{id1}#{id2}" in labeled_keys:
                skipped_labeled += 1  # already in the labeled prefix
                continue
            if id1 in left and id2 in right:
                body.append(f"{clean(left[id1])}\t{clean(right[id2])}\t0")
            else:
                missing += 1
        if missing:
            print(f"warning: {missing} candidate pairs reference records outside the training split", file=sys.stderr)
        rng.shuffle(body)
        print(f"pool: {len(cand)} candidates, {skipped_labeled} overlap the labeled prefix, {missing} unresolved")

    train_lines = prefix + body
    (out / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (out / "valid.txt").write_text("\n".join(pair_lines(valid_df, fields, max_len, True)) + "\n", encoding="utf-8")
    (out / "test.txt").write_text("\n".join(pair_lines(test_df, fields, max_len, True)) + "\n", encoding="utf-8")
    with (out / "test_ids.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "pair_id", "id_left", "id_right", "label"])
        for i, row in enumerate(test_df.to_dict(orient="records")):
            writer.writerow([i, row["pair_id"], record_id(row, "left"), record_id(row, "right"), int(row["label"])])
    (out / "tableA.txt").write_text("\n".join(clean(v) for v in left.values()) + "\n", encoding="utf-8")
    (out / "tableB.txt").write_text("\n".join(clean(v) for v in right.values()) + "\n", encoding="utf-8")
    unlabeled = list(dict.fromkeys(clean(v) for v in list(left.values()) + list(right.values())))
    (out / "train_no_label.txt").write_text("\n".join(unlabeled) + "\n", encoding="utf-8")

    manifest = {
        "benchmark": args.benchmark,
        "config": args.config,
        "fields": fields,
        "max_field_len": max_len,
        "pool": args.pool,
        "candidates_csv": args.candidates_csv,
        "labeled_prefix": len(prefix),
        "labeled_prefix_source": prefix_source,
        "train_labels_are_gold": gold_after_prefix,
        "train_pairs": len(train_lines),
        "valid_pairs": int(len(valid_df)),
        "valid_pos": int(valid_df["label"].sum()),
        "test_pairs": int(len(test_df)),
        "test_pos": int(test_df["label"].sum()),
        "left_records": len(left),
        "right_records": len(right),
        "unlabeled_records": len(unlabeled),
        "paper_setup": bool(args.paper_setup),
        "seed": args.seed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
