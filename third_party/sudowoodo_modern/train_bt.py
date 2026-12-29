"""Sudowoodo entity matching: contrastive pre-training, pseudo-labeling, fine-tuning.

Port of megagonlabs/sudowoodo `train_bt.py` (see ORIGIN.md). Differences that
matter for the comparison in our paper:

* `--data_dir` replaces the fixed `data/<task_type>/<task>` layout.
* Model selection uses the full `valid.txt` (the same validation pairs as our
  Ditto student). Upstream replaced the validation set with the first `--size`
  rows of train.txt whenever `--size` was set. `--upstream_valid` restores that.
* In `--zero` mode, the number of pseudo-labeled positives and negatives is an
  explicit input. Upstream derived it from the gold labels of the first
  `--size` rows of train.txt.
* Writes `result.json` and the test predictions of the best validation epoch.
"""

import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from selfsl._compat import mlflow  # noqa: E402
from selfsl.dataset import DMDataset  # noqa: E402


def _read_labels(path):
    labels = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            line = line.rstrip('\n')
            if line:
                labels.append(int(line.split('\t')[-1]))
    return labels


def _resolve_pseudo_counts(hp, valid_path):
    """Number of pseudo-labeled positives and negatives in --zero mode."""
    total = int(hp.size) * (int(hp.multiplier) - 1)
    if hp.pseudo_pos_count is not None and hp.pseudo_neg_count is not None:
        return int(hp.pseudo_pos_count), int(hp.pseudo_neg_count), 'explicit'
    if hp.pseudo_pos_rate is not None:
        rate, source = float(hp.pseudo_pos_rate), 'explicit_rate'
    else:
        labels = _read_labels(valid_path)
        rate, source = sum(labels) / max(1, len(labels)), 'validation_rate'
    pos = int(round(total * rate))
    return pos, total - pos, source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                        help="folder with train.txt, valid.txt, test.txt, train_no_label.txt")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--task", type=str, default="task")
    parser.add_argument("--task_type", type=str, default="em")
    parser.add_argument("--logdir", type=str, default=None)
    parser.add_argument("--run_id", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--n_epochs", type=int, default=20)
    parser.add_argument("--lm", type=str, default='roberta')
    parser.add_argument("--fp16", dest="fp16", action="store_true")

    # ssl related
    parser.add_argument("--ssl_method", type=str, default="simclr")
    parser.add_argument("--n_ssl_epochs", type=int, default=0)
    parser.add_argument("--n_unlabeled", type=int, default=10000,
                        help="records sampled for pre-training (upstream: fixed 10000)")

    # data augmentation
    parser.add_argument("--da", type=str, default=None)
    parser.add_argument("--cutoff_ratio", type=float, default=0.05)

    # negative sampling
    parser.add_argument("--clustering", dest="clustering", action="store_true")
    parser.add_argument("--num_clusters", type=int, default=90)

    # bootstrapping related
    parser.add_argument("--zero", dest="zero", action="store_true")
    parser.add_argument("--bootstrap", dest="bootstrap", action="store_true")
    parser.add_argument("--multiplier", type=int, default=8)
    parser.add_argument("--pseudo_pos_count", type=int, default=None)
    parser.add_argument("--pseudo_neg_count", type=int, default=None)
    parser.add_argument("--pseudo_pos_rate", type=float, default=None,
                        help="positive share of the pseudo labels in --zero mode; "
                             "default: positive rate of valid.txt")
    parser.add_argument("--train_labels_are_gold", action="store_true",
                        help="train.txt holds real labels beyond --size (diagnostics only)")
    parser.add_argument("--upstream_valid", action="store_true",
                        help="upstream behavior: select on the first --size rows of train.txt")

    # barlow twins
    parser.add_argument('--projector', default='768', type=str)
    parser.add_argument('--scale-loss', default=1.0 / 256, type=float)
    parser.add_argument('--lambd', default=3.9e-3, type=float)
    parser.add_argument('--alpha_bt', default=0.001, type=float)

    # re-use checkpoints
    parser.add_argument("--save_ckpt", dest="save_ckpt", action="store_true")
    parser.add_argument("--use_saved_ckpt", dest="use_saved_ckpt", action="store_true")

    # blocking (kept for completeness, not used in our runs)
    parser.add_argument("--blocking", dest="blocking", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--lm_only", dest="lm_only", action="store_true")

    hp = parser.parse_args()
    if hp.zero and hp.size is None:
        parser.error("--zero needs --size (it sets the pseudo-label budget, as upstream)")
    os.makedirs(hp.out_dir, exist_ok=True)
    if hp.logdir is None:
        hp.logdir = os.path.join(hp.out_dir, 'tb')

    seed = hp.run_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    path = hp.data_dir
    train_path_nolabel = os.path.join(path, 'train_no_label.txt')
    train_path = os.path.join(path, 'train.txt')
    test_path = os.path.join(path, 'test.txt')
    if hp.upstream_valid and hp.size is not None:
        valid_path, valid_size = train_path, hp.size
    else:
        valid_path, valid_size = os.path.join(path, 'valid.txt'), None

    hp.pseudo_source = None
    if hp.zero:
        hp.pseudo_pos_count, hp.pseudo_neg_count, hp.pseudo_source = \
            _resolve_pseudo_counts(hp, valid_path)
        print('pseudo labels:', hp.pseudo_pos_count, 'pos /',
              hp.pseudo_neg_count, 'neg, source =', hp.pseudo_source)

    trainset = DMDataset(train_path, lm=hp.lm, size=hp.size, max_len=hp.max_len, da=None)
    validset = DMDataset(valid_path, lm=hp.lm, size=valid_size, max_len=hp.max_len)
    testset = DMDataset(test_path, lm=hp.lm, size=None, max_len=hp.max_len)

    if hp.ssl_method not in ['barlow_twins', 'simclr', 'combined'] or hp.n_ssl_epochs <= 0:
        parser.error("this port only covers the Sudowoodo path (--ssl_method and --n_ssl_epochs > 0)")

    method = hp.ssl_method
    if hp.zero:
        method += '_zero'
    if hp.bootstrap:
        method += '_bootstrap'
    if hp.clustering:
        method += '_clustering'
    method += '_' + str(hp.da)
    run_tag = '%s_%s_da=%s_id=%d_size=%s' % (hp.task_type, hp.task, method, hp.run_id, str(hp.size))

    from selfsl.barlow_twins_simclr import train
    from selfsl.bt_dataset import BTDataset

    trainset_nolabel = BTDataset(train_path_nolabel, lm=hp.lm, size=hp.n_unlabeled,
                                 max_len=hp.max_len, da=hp.da)
    # Port change: upstream attached gold matches from train/valid/test here,
    # only to log a clustering diagnostic. We leave ground_truth unset.

    started = time.time()
    train(trainset_nolabel, trainset, validset, testset, run_tag, hp)
    elapsed = time.time() - started

    best = hp.best or {}
    probs = best.pop('test_probs', [])
    threshold = best.get('threshold', 0.5)
    ids_path = os.path.join(path, 'test_ids.csv')
    ids = []
    if os.path.exists(ids_path):
        with open(ids_path, encoding='utf-8') as handle:
            ids = list(csv.DictReader(handle))
    test_labels = _read_labels(test_path)
    with open(os.path.join(hp.out_dir, 'test_predictions.csv'), 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['row', 'pair_id', 'label', 'prob', 'pred'])
        for row, prob in enumerate(probs):
            pair_id = ids[row]['pair_id'] if row < len(ids) else ''
            writer.writerow([row, pair_id, test_labels[row], f'{prob:.6f}', int(prob > threshold)])

    config = {k: v for k, v in vars(hp).items()
              if k not in ('scaler', 'history', 'best', 'pseudo_label_stats')}
    result = {
        'run_tag': run_tag,
        'config': config,
        'best': best,
        'history': hp.history,
        'pseudo_label_stats': getattr(hp, 'pseudo_label_stats', None),
        'wall_seconds': elapsed,
        'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
    }
    with open(os.path.join(hp.out_dir, 'result.json'), 'w', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, default=str)
    mlflow.log_metric('best_test_f1', best.get('test_f1', 0.0))
    print(json.dumps({'best': best, 'wall_seconds': elapsed}, indent=2))


if __name__ == '__main__':
    main()
