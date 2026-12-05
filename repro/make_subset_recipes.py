"""Write trajectory-subset recipes by calling subset_loader unchanged.

The loader is the same module launch.py uses to patch d4rl.qlearning_dataset.
This script only supplies the raw hopper-medium-v2 arrays and a length-matched
stand-in for the original qlearning_dataset, then calls
patched_qlearning_dataset. It does not reimplement sampling.

The canonical file is the one named by d4rl @ 4aff6f8:

    http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/hopper_medium-v2.hdf5

Example:

    python make_subset_recipes.py --h5 /path/to/hopper_medium-v2.hdf5 \\
        --out subsets \\
        --check-dir /path/to/published/subsets
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subset_loader

NEW_FRACTIONS = (1.0, 0.5, 0.05, 0.01)
CHECK_FRACTIONS = (0.25, 0.1)
SEEDS = (0, 1, 2, 3, 4)


class _Spec:
    id = 'hopper-medium-v2'


class _Env:
    def __init__(self, data):
        self.spec = _Spec()
        self._data = data

    def get_dataset(self):
        return self._data


def _orig(env, dataset=None, **kwargs):
    """Length-matched stand-in for d4rl.qlearning_dataset.

    subset_loader checks that its timeout mask has the same length as the
    original qlearning rewards. The recipe itself is built from the raw
    terminals/timeouts arrays, not from these values.
    """
    d = dataset if dataset is not None else env.get_dataset()
    n = len(d['rewards'])
    kept = ~np.asarray(d['timeouts'][: n - 1], dtype=bool)
    return {'rewards': np.asarray(d['rewards'][: n - 1])[kept]}


def _load(h5_path):
    with h5py.File(h5_path, 'r') as f:
        data = {
            'rewards': f['rewards'][:],
            'terminals': f['terminals'][:],
            'timeouts': f['timeouts'][:],
        }
    return data


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _write(env, fraction, seed, out_dir):
    subset_loader._CACHE.clear()
    subset_loader.configure(fraction=fraction, seed=seed, out_dir=out_dir)
    subset_loader.patched_qlearning_dataset(env)
    path = os.path.join(out_dir, f'subset_f{fraction}_seed{seed}.json')
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def _generate(env, fractions, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fraction in fractions:
        for seed in SEEDS:
            paths.append(_write(env, fraction, seed, out_dir))
    return paths


def _tail_report(data, recipe_path):
    rewards = data['rewards']
    done = np.logical_or(data['terminals'], data['timeouts'])
    ends = np.flatnonzero(done)
    n_raw = int(len(rewards))
    last = int(ends[-1])
    recipe = json.loads(open(recipe_path).read())
    print(
        f"[tail] n_raw={n_raw} n_done={int(done.sum())} last_done_index={last} "
        f"raw_rows_after_last_done={n_raw - 1 - last} "
        f"loader_1.0_transitions={recipe['n_transitions_subset']} "
        f"qlearning_full={recipe['n_transitions_qlearning_full']} "
        f"gap={recipe['n_transitions_qlearning_full'] - recipe['n_transitions_subset']}"
    )


def _check(env, check_dir):
    tmp = tempfile.mkdtemp(prefix='subset-bytecheck-')
    _generate(env, CHECK_FRACTIONS, tmp)
    n_ok = n_bad = 0
    for fraction in CHECK_FRACTIONS:
        for seed in SEEDS:
            name = f'subset_f{fraction}_seed{seed}.json'
            gen = open(os.path.join(tmp, name), 'rb').read()
            ref_path = os.path.join(check_dir, name)
            ref = open(ref_path, 'rb').read()
            match = gen == ref
            n_ok += int(match)
            n_bad += int(not match)
            print(
                f"[{'MATCH' if match else 'DIFFER'}] {name} "
                f"bytes={len(gen)} sha256={hashlib.sha256(gen).hexdigest()}"
            )
            if not match:
                print(f"  ref_bytes={len(ref)} ref_sha256={hashlib.sha256(ref).hexdigest()}")
    print(f"[bytecheck] match={n_ok} differ={n_bad} dir={tmp}")
    return n_bad == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--h5', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--check-dir', default=None,
                   help='published subsets/ to compare regenerated 0.25 and 0.1 against')
    a = p.parse_args()
    print(f"[h5] sha256={_sha256(a.h5)} path={a.h5} bytes={os.path.getsize(a.h5)}")
    data = _load(a.h5)
    env = _Env(data)
    subset_loader.set_original(_orig)
    paths = _generate(env, NEW_FRACTIONS, a.out)
    for path in paths:
        recipe = json.loads(open(path).read())
        print(
            f"[wrote] {os.path.basename(path)} "
            f"trajs={recipe['n_trajs_selected']}/{recipe['n_trajs_total']} "
            f"transitions={recipe['n_transitions_subset']}"
        )
    _tail_report(data, os.path.join(a.out, 'subset_f1.0_seed0.json'))
    if a.check_dir:
        ok = _check(env, a.check_dir)
        if not ok:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
