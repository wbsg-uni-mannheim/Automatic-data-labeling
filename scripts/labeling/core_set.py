#!/usr/bin/env python3
"""Core-set selection (greedy k-center) over the candidate pool.

Starts from the initial labeled set and the candidate pool of an active-learning run and repeatedly adds
the pool pair whose Euclidean distance to its nearest selected pair is largest. A pair is represented by
the similarity features of AL-ML: one similarity per attribute plus the cosine similarity of the record
embeddings. The teacher labels the added pairs at the end.

--run-dir is the run folder of active_learning_ml.py, which holds faiss_candidates.csv and seed_labels.csv.
Writes selected_pairs.csv (without labels) and, unless --dry-run is set, labels_final.csv to --output-dir.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import active_learning_ml as ml  # noqa: E402
from embeddings_io import load_embeddings  # noqa: E402


def k_center(features, start, total, rng):
    """Row numbers of the selected pairs, the start rows first. Ties are broken by a random order."""
    shuffled = rng.permutation(len(features))
    points, position = features[shuffled], np.empty(len(features), int)
    position[shuffled] = np.arange(len(features))
    distance = np.full(len(features), np.inf)
    taken = np.zeros(len(features), bool)
    for row in start:
        distance = np.minimum(distance, ((points - points[position[row]]) ** 2).sum(1))
        taken[position[row]] = True
    order = list(start)
    while len(order) < min(total, len(features)):
        farthest = int(np.argmax(np.where(taken, -1.0, distance)))
        taken[farthest] = True
        order.append(int(shuffled[farthest]))
        distance = np.minimum(distance, ((points - points[farthest]) ** 2).sum(1))
    return order


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="run folder with faiss_candidates.csv and seed_labels.csv")
    parser.add_argument("--left-csv", type=Path, required=True)
    parser.add_argument("--right-csv", type=Path, required=True)
    parser.add_argument("--left-emb", type=Path, required=True)
    parser.add_argument("--right-emb", type=Path, required=True)
    parser.add_argument("--fields", required=True, help="comma-separated attributes used as features")
    parser.add_argument("--target-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42, help="seed of the random tie order")
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--api-base-url", default="")
    parser.add_argument("--api-key-env-var", default="")
    parser.add_argument("--llm-concurrency", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="select the pairs without calling the teacher")
    args = parser.parse_args()

    records, rows, emb = {}, {}, {}
    for side, path, emb_path in (("left", args.left_csv, args.left_emb), ("right", args.right_csv, args.right_emb)):
        frame = ml._load_df(path, side, {})
        keys = [f"{side[0].upper()}:{i}" for i in range(len(frame))]  # row ids, because source ids can repeat
        records[side] = dict(zip(keys, frame.to_dict("records")))
        rows[side] = {key: i for i, key in enumerate(keys)}
        emb[side] = load_embeddings(emb_path)

    text = {"id1": str, "id2": str, "rid1": str, "rid2": str}
    pool = pd.read_csv(args.run_dir / "faiss_candidates.csv", dtype=text)
    pool = pool.drop_duplicates(["id1", "id2"]).reset_index(drop=True)
    initial = pd.read_csv(args.run_dir / "seed_labels.csv", dtype=text)
    where = {pair: i for i, pair in enumerate(zip(pool["id1"], pool["id2"]))}
    start = [where[pair] for pair in zip(initial["id1"], initial["id2"])]
    pairs = pd.DataFrame({"id1": pool["rid1"], "id2": pool["rid2"]})

    features = ml._build_feature_matrix(
        pairs, records["left"], records["right"], rows["left"], rows["right"], emb["left"], emb["right"],
        [f.strip() for f in args.fields.split(",")], progress_desc="features").astype(np.float64)
    order = k_center(features, start, args.target_size, np.random.default_rng(args.seed))
    selected = pool.iloc[order].reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output_dir / "selected_pairs.csv", index=False)
    print(f"selected {len(selected)} of {len(pool)} pool pairs, {len(start)} from the initial set")
    if args.dry_run:
        return

    load_dotenv()
    client = ml._make_openai_client(args.api_base_url or None, args.api_key_env_var or None)

    def label(pair):
        return ml._label_pair(client, args.model, records["left"][pair[0]], records["right"][pair[1]])[0]

    added = selected.iloc[len(start):]
    with ThreadPoolExecutor(args.llm_concurrency) as threads:
        labels = list(threads.map(label, zip(added["rid1"], added["rid2"])))
    selected["label"] = initial["label"].astype(str).str.upper().tolist() + labels
    selected.to_csv(args.output_dir / "labels_final.csv", index=False)
    print(f"labeled {len(labels)} pairs, wrote {args.output_dir / 'labels_final.csv'}")


if __name__ == "__main__":
    main()
