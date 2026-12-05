#!/usr/bin/env python3
"""Independent parser/aggregator for the StBR vs SPOT Table 5 reproduction logs.

Standard library only. Usage:

    python analyze.py --logs raw_logs_clean.tar.gz   # or an extracted directory
                      --out .                         # where runs.csv / summary.csv go
                      [--subsets ../repro/subsets]    # recipes for the n_transitions check

Scores are taken from the train.log lines 'Evaluation over N episodes: X' (the
primary source); results.json eval_history is only used as a cross-check.
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import math
import os
import re
import statistics
import sys
import tarfile

FRACTIONS = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]
METHODS = ["stbr", "spot"]
SEEDS = range(5)
EXPECTED_EVALS = {"stbr": 100, "spot": 200}
EVAL_INTERVAL = {"stbr": 10_000, "spot": 5_000}
# D4RL infos.py reference returns for hopper (normalized = (R - min) / (max - min)).
HOPPER_REF_MIN, HOPPER_REF_MAX = -20.272305, 3234.3
DROP_THRESHOLD = 30.0  # points, best minus final
LAST_K = 5

PAPER = {
    "stbr": {1.0: (100.9, 1.0), 0.5: (100.4, 1.2), 0.25: (99.5, 1.5),
             0.1: (97.2, 4.1), 0.05: (78.2, 2.7), 0.01: (65.6, 14.5)},
    "spot": {1.0: (86.0, 8.7), 0.5: (83.2, 14.0), 0.25: (83.6, 6.2),
             0.1: (72.9, 4.5), 0.05: (44.1, 15.0), 0.01: (38.8, 19.0)},
}

RUN_RE = re.compile(r"^(stbr|spot)_f([0-9.]+)_s(\d)_t4(_officialvae)?$")
EVAL_RE = re.compile(r"Evaluation over (\d+) episodes: ([0-9.eE+-]+)")
RET_RE = re.compile(r"^\s*episode returns:\s*(.*)$")
LEN_RE = re.compile(r"^\s*episode lengths\s*\[(.*)\]\s*$")


def load_files(src):
    """Return {basename: text} for every *.train.log / *.results.json."""
    files = {}
    if os.path.isdir(src):
        for p in glob.glob(os.path.join(src, "**", "*"), recursive=True):
            if p.endswith((".train.log", ".results.json")):
                files[os.path.basename(p)] = open(p, errors="replace").read()
    else:
        with tarfile.open(src) as tf:
            for m in tf.getmembers():
                name = os.path.basename(m.name)
                if m.isfile() and name.endswith((".train.log", ".results.json")):
                    files[name] = tf.extractfile(m).read().decode(errors="replace")
    return files


def parse_log(text):
    lines = text.splitlines()
    evals = []  # dicts: score, n_episodes, returns, lengths
    for i, ln in enumerate(lines):
        m = EVAL_RE.search(ln)
        if not m:
            continue
        rec = {"n": int(m.group(1)), "score": float(m.group(2)), "returns": None, "lengths": None}
        for nxt in lines[i + 1:i + 4]:
            r = RET_RE.match(nxt)
            if r:
                rec["returns"] = [float(x) for x in r.group(1).split()]
            le = LEN_RE.match(nxt)
            if le:
                rec["lengths"] = [int(x) for x in le.group(1).split(",") if x.strip()]
        evals.append(rec)
    launch = re.findall(r"^\[launch\] .* finished: (.*) in ([0-9.]+) min\s*$", text, re.M)
    return {
        "evals": evals,
        "dataset_sizes": [int(x) for x in re.findall(r"Dataset size: (\d+)", text)],
        "n_policy_headers": len(re.findall(r"^Policy: ", text, re.M)),
        "launch": launch,
        "n_launch_lines": len(re.findall(r"^\[launch\]", text, re.M)),
        "n_lines": len(lines),
    }


def mean_std(xs):
    if not xs:
        return (float("nan"), float("nan"))
    if len(xs) == 1:
        return (xs[0], float("nan"))
    return (statistics.mean(xs), statistics.stdev(xs))  # ddof=1


def fmt(m, s, nd=1):
    if math.isnan(m):
        return "n/a"
    return f"{m:.{nd}f}" + ("" if math.isnan(s) else f" ± {s:.{nd}f}")


def analyze_run(run_id, log_text, res):
    m = RUN_RE.match(run_id)
    method, frac, seed, ovae = m.group(1), float(m.group(2)), int(m.group(3)), bool(m.group(4))
    pl = parse_log(log_text) if log_text is not None else None
    evals = pl["evals"] if pl else []
    scores = [100.0 * e["score"] for e in evals]
    n_exp = EXPECTED_EVALS[method]
    n = len(scores)
    flags = []

    # integrity: printed score vs mean of printed episode returns
    max_score_err = 0.0
    for e in evals:
        if e["returns"]:
            if len(e["returns"]) != e["n"]:
                flags.append("episode_count_mismatch")
            norm = (statistics.mean(e["returns"]) - HOPPER_REF_MIN) / (HOPPER_REF_MAX - HOPPER_REF_MIN)
            max_score_err = max(max_score_err, abs(norm - e["score"]))
        else:
            flags.append("missing_episode_returns")
    if max_score_err > 0.0015:  # scores are printed with 3 decimals
        flags.append(f"score_vs_returns_err={max_score_err:.4f}")

    # cross-check with results.json
    if res is not None:
        rh = [float(b) for _, b in res.get("eval_history", [])]
        if [round(x, 6) for x in rh] != [round(e["score"], 6) for e in evals]:
            flags.append("log_vs_results_history_mismatch")
        if res.get("final_score") is not None and evals and abs(res["final_score"] - evals[-1]["score"]) > 1e-9:
            flags.append("results_final_mismatch")
        if res.get("best_score") is not None and evals and abs(res["best_score"] - max(e["score"] for e in evals)) > 1e-9:
            flags.append("results_best_mismatch")
        for k, want in (("method", method), ("seed", seed)):
            if res.get(k) != want:
                flags.append(f"results_{k}_mismatch")
        if abs(float(res.get("fraction", -1)) - frac) > 1e-9:
            flags.append("results_fraction_mismatch")
        if res.get("vae_source") != ("official" if ovae else "subset"):
            flags.append("results_vae_source_mismatch")
        if res.get("max_timesteps") != 1_000_000:
            flags.append("max_timesteps!=1e6")
    if pl:
        if len(pl["dataset_sizes"]) != 1:
            flags.append(f"dataset_size_lines={len(pl['dataset_sizes'])}")
        if pl["n_policy_headers"] != 1:
            flags.append(f"policy_headers={pl['n_policy_headers']}")
        if pl["n_launch_lines"] != 1:
            flags.append(f"launch_lines={pl['n_launch_lines']}")
        if res is not None and pl["dataset_sizes"] and res.get("n_transitions") != pl["dataset_sizes"][-1]:
            flags.append("n_transitions_log_vs_results_mismatch")

    killed = n < n_exp
    if n > n_exp:
        flags.append(f"too_many_evals={n}")
    final = scores[-1] if scores else float("nan")
    best = max(scores) if scores else float("nan")
    best_idx = scores.index(best) if scores else -1
    last5 = statistics.mean(scores[-LAST_K:]) if scores else float("nan")
    launch_status = pl["launch"][-1][0] if pl and pl["launch"] else ""
    launch_min = float(pl["launch"][-1][1]) if pl and pl["launch"] else float("nan")
    return {
        "run_id": run_id, "method": method, "fraction": frac, "seed": seed,
        "variant": "officialvae" if ovae else "main",
        "n_transitions": res.get("n_transitions") if res else None,
        "log_dataset_size": pl["dataset_sizes"][-1] if pl and pl["dataset_sizes"] else None,
        "stbr_beta": res.get("stbr_beta") if res else None,
        "n_evals": n, "expected_evals": n_exp, "killed": killed,
        "last_eval_step": n * EVAL_INTERVAL[method],
        "final": final, "best": best, "best_step": (best_idx + 1) * EVAL_INTERVAL[method],
        "last5": last5, "best_minus_final": best - final,
        "drop_gt30": (best - final) > DROP_THRESHOLD,
        "first_eval": scores[0] if scores else float("nan"),
        "status_json": res.get("status") if res else None,
        "launch_status": launch_status, "launch_minutes": launch_min,
        "wall_sec": res.get("wall_sec") if res else None,
        "log_sha1": hashlib.sha1(log_text.encode()).hexdigest()[:12] if log_text is not None else "",
        "first_eval_mean_len": (statistics.mean(evals[0]["lengths"]) if evals and evals[0]["lengths"]
                                else float("nan")),
        "flags": ";".join(sorted(set(flags))),
        "_scores": scores,
        "_returns": [tuple(e["returns"] or ()) for e in evals],
        "_max_score_err": max_score_err,
    }


def welch_p(m1, s1, n1, m2, s2, n2):
    """Two-sided Welch t-test p-value via the Student-t CDF (regularized incomplete beta)."""
    if n1 < 2 or n2 < 2 or (s1 == 0 and s2 == 0):
        return float("nan")
    v1, v2 = s1 * s1 / n1, s2 * s2 / n2
    t = (m1 - m2) / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 * v1 / (n1 - 1) + v2 * v2 / (n2 - 1))
    x = df / (df + t * t)
    return _betainc(df / 2.0, 0.5, x)


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b + lbeta)
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def _betacf(a, b, x, it=300, eps=1e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="raw_logs_clean.tar.gz or extracted dir")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--subsets", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       "..", "repro", "subsets"))
    ap.add_argument("--paper_n", type=int, default=5, help="assumed seeds behind each paper cell")
    a = ap.parse_args()

    files = load_files(a.logs)
    run_ids = sorted({re.sub(r"\.(train\.log|results\.json)$", "", f) for f in files})
    expected = [f"{m}_f{f}_s{s}_t4" for m in METHODS for f in FRACTIONS for s in SEEDS]
    expected += [f"spot_f{f}_s{s}_t4_officialvae" for f in (0.05, 0.01) for s in SEEDS]
    out = sys.stdout
    print("# File inventory", file=out)
    print(f"files={len(files)} run_ids={len(run_ids)} expected={len(expected)}", file=out)
    missing = [r for r in expected if r not in run_ids]
    extra = [r for r in run_ids if r not in expected]
    lonely = [r for r in run_ids if f"{r}.train.log" not in files or f"{r}.results.json" not in files]
    print(f"missing={missing} unexpected={extra} incomplete_pairs={lonely}", file=out)

    runs = []
    for rid in run_ids:
        if not RUN_RE.match(rid):
            continue
        log = files.get(f"{rid}.train.log")
        res = json.loads(files[f"{rid}.results.json"]) if f"{rid}.results.json" in files else None
        runs.append(analyze_run(rid, log, res))

    # Duplicate detection. Scores alone collide (every 7-step fall prints 0.008), so
    # compare the per-episode returns, which carry 10 x 2 decimals per eval.
    by_hash, by_returns = {}, {}
    for r in runs:
        by_hash.setdefault(r["log_sha1"], []).append(r["run_id"])
        by_returns.setdefault(tuple(r["_returns"]), []).append(r["run_id"])
    dup_logs = [v for v in by_hash.values() if len(v) > 1]
    dup_returns = [v for v in by_returns.values() if len(v) > 1]
    shared_evals = []
    for i, r1 in enumerate(runs):
        s1 = set(r1["_returns"])
        for r2 in runs[i + 1:]:
            common = s1 & set(r2["_returns"])
            if common:
                shared_evals.append((r1["run_id"], r2["run_id"], len(common)))
    by_scores = {}
    for r in runs:
        by_scores.setdefault(tuple(r["_scores"]), []).append(r["run_id"])
    n_score_dups = sum(len(v) > 1 for v in by_scores.values())
    print(f"duplicate_logs={dup_logs} duplicate_return_sequences={dup_returns} "
          f"runs_sharing_any_identical_eval(returns)={shared_evals} "
          f"(score-only duplicate sequences: {n_score_dups}, all 7-step falls at 0.008)", file=out)
    print(f"max |printed score - normalized mean(returns)| = "
          f"{max(r['_max_score_err'] for r in runs):.5f}", file=out)
    mism = [r["run_id"] for r in runs
            if r["killed"] != r["launch_status"].startswith("exited code=0")]
    print(f"killed <-> launcher 'exited code=0' mismatches: {mism or 'none'}; "
          f"results.json status values: {sorted({r['status_json'] for r in runs})}", file=out)

    # n_transitions vs published recipes
    print("\n# Data sanity", file=out)
    recipes, traj_sets = {}, {}
    for p in glob.glob(os.path.join(a.subsets, "subset_f*_seed*.json")):
        d = json.load(open(p))
        recipes[(round(d["fraction"], 4), d["subset_seed"])] = d["n_transitions_subset"]
        traj_sets[(round(d["fraction"], 4), d["subset_seed"])] = set(d["selected_trajectory_indices"])
    nested = []
    for s in SEEDS:
        chain = [traj_sets.get((f, s)) for f in (0.01, 0.05, 0.5)]
        if all(c is not None for c in chain):
            nested.append(chain[0] <= chain[1] <= chain[2])
    print(f"same-seed subsets nested (1% in 5% in 50%) for seeds 0..4: {nested}", file=out)
    print("fraction | method | n_transitions per seed 0..4 | recipe | beta values | expected beta", file=out)
    for f in FRACTIONS:
        for meth, var in (("stbr", "main"), ("spot", "main"), ("spot", "officialvae")):
            rs = sorted([r for r in runs if r["method"] == meth and r["fraction"] == f and r["variant"] == var],
                        key=lambda r: r["seed"])
            if not rs:
                continue
            ns = [r["n_transitions"] for r in rs]
            rec = [recipes.get((round(f, 4), r["seed"])) for r in rs]
            betas = sorted({r["stbr_beta"] for r in rs}, key=str)
            exp_beta = (0.003 if f < 0.1 else 0.001) if meth == "stbr" else None
            print(f"{f} | {meth}{'/' + var if var != 'main' else ''} | {ns} | {rec} | {betas} | {exp_beta}", file=out)
    for r in runs:
        rec = recipes.get((round(r["fraction"], 4), r["seed"]))
        if rec is not None and r["fraction"] < 1.0 and rec != r["n_transitions"]:
            r["flags"] = ";".join(filter(None, [r["flags"], "n_transitions_vs_recipe_mismatch"]))

    flagged = [(r["run_id"], r["flags"]) for r in runs if r["flags"]]
    print(f"runs_with_flags={flagged}", file=out)

    # per-run CSV
    cols = [k for k in runs[0] if not k.startswith("_")]
    with open(os.path.join(a.out, "runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in sorted(runs, key=lambda r: (r["variant"], r["method"], -r["fraction"], r["seed"])):
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in cols})

    # aggregate
    rules = ["final", "best", "last5"]
    summary = []
    groups = [(m, f, "main") for m in METHODS for f in FRACTIONS] + \
             [("spot", f, "officialvae") for f in (0.05, 0.01)]
    for meth, f, var in groups:
        rs = sorted([r for r in runs if r["method"] == meth and r["fraction"] == f and r["variant"] == var],
                    key=lambda r: r["seed"])
        alive = [r for r in rs if not r["killed"]]
        row = {"method": meth, "fraction": f, "variant": var, "n_runs": len(rs),
               "n_killed": len(rs) - len(alive),
               "killed_seeds": " ".join(str(r["seed"]) for r in rs if r["killed"]),
               "killed_at_evals": " ".join(str(r["n_evals"]) for r in rs if r["killed"]),
               "n_drop_gt30": sum(r["drop_gt30"] for r in alive)}
        pm, ps = PAPER[meth][f]
        row["paper_mean"], row["paper_std"] = pm, ps
        for rule in rules:
            xs = [r[rule] for r in alive]
            m_, s_ = mean_std(xs)
            row[f"{rule}_mean"], row[f"{rule}_std"] = m_, s_
            row[f"{rule}_min"] = min(xs) if xs else float("nan")
            row[f"{rule}_max"] = max(xs) if xs else float("nan")
            row[f"{rule}_paper_in_2sd"] = (not math.isnan(s_)) and abs(pm - m_) <= 2 * s_
            row[f"{rule}_paper_in_range"] = bool(xs) and min(xs) <= pm <= max(xs)
            row[f"{rule}_z"] = (pm - m_) / s_ if xs and not math.isnan(s_) and s_ > 0 else float("nan")
            row[f"{rule}_welch_p"] = welch_p(m_, s_, len(xs), pm, ps, a.paper_n) if len(xs) >= 2 else float("nan")
        # sensitivity: killed seeds kept, scored at their last eval / at their best eval
        for rule in ("final", "best"):
            m_, s_ = mean_std([r[rule] for r in rs])
            row[f"all_seeds_{rule}_mean"], row[f"all_seeds_{rule}_std"] = m_, s_
        summary.append(row)

    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        for row in summary:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})

    def pct(f):
        return f"{f * 100:g}%"

    for rule, title in (("final", "final (last eval)"), ("best", "best (max over evals)"),
                        ("last5", "last-5 (mean of last 5 evals)")):
        print(f"\n# Rule: {title} -- surviving seeds, mean ± std (ddof=1); paper in brackets", file=out)
        print("| fraction | StBR ours | StBR paper | in ±2sd / range / p | SPOT ours (n) | SPOT paper | in ±2sd / range / p |", file=out)
        print("|---|---|---|---|---|---|---|", file=out)
        for f in FRACTIONS:
            cells = []
            for meth in METHODS:
                row = next(r for r in summary if r["method"] == meth and r["fraction"] == f and r["variant"] == "main")
                n_alive = row["n_runs"] - row["n_killed"]
                ours = fmt(row[f"{rule}_mean"], row[f"{rule}_std"])
                if meth == "spot":
                    ours += f" (n={n_alive})"
                ok = (f"{'Y' if row[f'{rule}_paper_in_2sd'] else 'N'} / "
                      f"{'Y' if row[f'{rule}_paper_in_range'] else 'N'} / "
                      + ("n/a" if math.isnan(row[f"{rule}_welch_p"]) else f"{row[f'{rule}_welch_p']:.3f}"))
                cells += [ours, fmt(row["paper_mean"], row["paper_std"]), ok]
            print(f"| {pct(f)} | " + " | ".join(cells) + " |", file=out)

    print("\n# Rule consistency scorecard (cells with >= 2 surviving seeds)", file=out)
    print("| method | rule | cells | paper in ±2sd | paper in [min,max] | mean |ours - paper| | mean our std / paper std |", file=out)
    print("|---|---|---|---|---|---|---|", file=out)
    for meth in METHODS:
        for rule in rules:
            rows = [r for r in summary if r["method"] == meth and r["variant"] == "main"
                    and r["n_runs"] - r["n_killed"] >= 2]
            if not rows:
                continue
            in2 = sum(r[f"{rule}_paper_in_2sd"] for r in rows)
            inr = sum(r[f"{rule}_paper_in_range"] for r in rows)
            mad = statistics.mean(abs(r[f"{rule}_mean"] - r["paper_mean"]) for r in rows)
            ratio = statistics.mean(r[f"{rule}_std"] / r["paper_std"] for r in rows)
            print(f"| {meth} | {rule} | {len(rows)} ({', '.join(pct(r['fraction']) for r in rows)}) | "
                  f"{in2}/{len(rows)} | {inr}/{len(rows)} | {mad:.1f} | {ratio:.1f} |", file=out)

    print("\n# Killed seeds (fewer than the full number of evals) and best-final drops > 30", file=out)
    print("| method | fraction | variant | killed / 5 | killed seeds | evals before kill | surviving drops>30 |", file=out)
    print("|---|---|---|---|---|---|---|", file=out)
    for row in summary:
        print(f"| {row['method']} | {pct(row['fraction'])} | {row['variant']} | {row['n_killed']} | "
              f"{row['killed_seeds'] or '-'} | {row['killed_at_evals'] or '-'} | {row['n_drop_gt30']} |", file=out)

    print("\n# Runs with best - final > 30 points (all runs, killed included)", file=out)
    for r in sorted(runs, key=lambda r: (r["variant"], r["method"], -r["fraction"], r["seed"])):
        if r["drop_gt30"]:
            print(f"{r['run_id']}: best {r['best']:.1f} @ step {r['best_step']}, final {r['final']:.1f}, "
                  f"drop {r['best_minus_final']:.1f}, evals {r['n_evals']}/{r['expected_evals']}"
                  f"{' KILLED' if r['killed'] else ''}", file=out)

    print("\n# Ablation: SPOT with the authors' full-data VAE (surviving seeds)", file=out)
    for row in summary:
        if row["variant"] != "officialvae":
            continue
        print(f"spot {pct(row['fraction'])} officialvae: killed {row['n_killed']}/5; "
              + "; ".join(f"{rule} {fmt(row[f'{rule}_mean'], row[f'{rule}_std'])}" for rule in rules), file=out)

    print("\n# Sensitivity: SPOT with killed seeds kept (scored at last / best eval before the kill)", file=out)
    for row in summary:
        if row["method"] == "spot":
            print(f"spot {pct(row['fraction'])} {row['variant']}: final {fmt(row['all_seeds_final_mean'], row['all_seeds_final_std'])}; "
                  f"best {fmt(row['all_seeds_best_mean'], row['all_seeds_best_std'])}", file=out)

    print("\n# SPOT outcome by seed x fraction. 'ok' = full 200 evals, 'K<n>' = killed after n evals;"
          " '*' = first eval is a <10-step fall (degenerate early policy)", file=out)
    for var in ("main", "officialvae"):
        fr = FRACTIONS if var == "main" else [0.05, 0.01]
        print(f"[{var}] seed | " + " | ".join(pct(f) for f in fr), file=out)
        for s in SEEDS:
            cells = []
            for f in fr:
                r = next(x for x in runs if x["method"] == "spot" and x["variant"] == var
                         and x["fraction"] == f and x["seed"] == s)
                c = "ok" if not r["killed"] else f"K{r['n_evals']}"
                cells.append(c + ("*" if r["first_eval_mean_len"] < 10 else ""))
            print(f"[{var}] s{s} | " + " | ".join(cells), file=out)

    print("\n# SPOT killed runs: trajectory of scores before the kill", file=out)
    for r in sorted(runs, key=lambda r: (r["variant"], -r["fraction"], r["seed"])):
        if r["method"] == "spot" and r["killed"]:
            sc = " ".join(f"{x:.0f}" for x in r["_scores"][:12]) + (" ..." if len(r["_scores"]) > 12 else "")
            print(f"{r['run_id']}: {r['n_evals']} evals (killed in steps "
                  f"{r['last_eval_step']}-{r['last_eval_step'] + EVAL_INTERVAL['spot']}): {sc}", file=out)


if __name__ == "__main__":
    main()
