#!/usr/bin/env python
"""
Run the Protein Hunter Figure 2A / 2C / 2F benchmark across generators.

Jobs are enumerated up front, then pulled off a shared queue by one worker per
GPU. A job whose output directory already holds a final-cycle structure is
skipped, so the whole thing is resumable: re-running after a crash or a kill
picks up where it stopped.

  python benchmark/paper_fig2/run_fig2.py --panels 2F --generators boltz --gpus 1,2,4
  python benchmark/paper_fig2/run_fig2.py --dry-run            # print the job table
  python benchmark/paper_fig2/run_fig2.py --status             # progress only

CUDA_DEVICE_ORDER=PCI_BUS_ID is forced for every child: without it torch's
device numbering diverges from nvidia-smi's and GPU 3 (a T1000 8GB on this box)
gets picked up as an A100 and OOMs.
"""

import argparse
import glob
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from benchmark.paper_fig2.spec import (  # noqa: E402
    GENERATORS, REPO, FIG2A_LENGTHS, FIG2A_PROTOCOL, FIG2C_PROTOCOL,
    FIG2F_LIGANDS, FIG2F_PROTOCOL, MSA_2C, NO_MSA_2C, RECYCLES, supports,
    final_structure_globs,
)

OUT_ROOT = os.environ.get("FIG2_OUT", "/ssd/yehlin/fig2_benchmark")

# BindCraft's SpCas9 (REC1) and CbAgo targets are discontinuous segment sets.
# targets_2c.py concatenates the segments, so folding `seq` as one chain would
# build a chimera rather than the real target. Excluded unless FIG2_ALLOW_FUSED.
MULTISEGMENT_2C = {"spcas9", "cbago"}
LOG_ROOT = os.path.join(OUT_ROOT, "_logs")

_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ── Job construction ──────────────────────────────────────────────────────────

def _flag(gen, concept, value, argv):
    """Append --flag value if this backend has such a flag; otherwise drop it."""
    name = GENERATORS[gen]["flags"].get(concept)
    if name:
        argv += [name, str(value)]


def _supported_extra(g, extra):
    """Keep only the extra flags the generator's CLI actually declares.

    Each flag carries its following value tokens, so dropping a flag drops its
    value too. Backends that lack a flag simply run without it -- for esmfold2
    that means MPNN samples at the configured temperature instead of taking the
    argmax, which is recorded as a protocol deviation rather than silently
    crashing the job.
    """
    with open(os.path.join(REPO, g["script"])) as fh:
        src = fh.read()
    out, keep = [], False
    for tok in extra:
        if tok.startswith("--"):
            keep = tok in src
        if keep:
            out.append(tok)
    return out


def build_job(gen, panel, key, px, n_designs=None):
    """Return a job dict for one (generator, panel, target, percent_X) cell."""
    ok, why = supports(gen, panel)
    arm = f"px{px}"
    if not ok:
        return {"gen": gen, "panel": panel, "key": key, "arm": arm, "unsupported": why}

    g = GENERATORS[gen]
    out = os.path.join(OUT_ROOT, panel, gen, arm, key)
    name = f"fig{panel.lower()}_{gen}_{arm}_{key}"
    argv = [g["python"], os.path.join(REPO, g["script"])]

    if panel == "2A":
        p = dict(FIG2A_PROTOCOL)
        length = int(key.replace("len", ""))
        argv += g["uncond"]
        _flag(gen, "minlen", length, argv)
        _flag(gen, "maxlen", length, argv)

    elif panel == "2C":
        from benchmark.paper_fig2.targets_2c import FIG2C_TARGETS
        p = dict(FIG2C_PROTOCOL)
        _flag(gen, "target", FIG2C_TARGETS[key]["seq"], argv)
        _flag(gen, "minlen", p["min_len"], argv)
        _flag(gen, "maxlen", p["max_len"], argv)
        msa_flag, msa_val = MSA_2C.get(gen, (None, None))
        if msa_flag:
            argv += [msa_flag, msa_val]

    elif panel == "2F":
        p = dict(FIG2F_PROTOCOL)
        argv += [g["ligand"], key]
        _flag(gen, "minlen", p["min_len"], argv)
        _flag(gen, "maxlen", p["max_len"], argv)
        _flag(gen, "msa", p["msa"], argv)
        _flag(gen, "temperature", p["temperature"], argv)
        # The extra flags exist on some CLIs and not others, and they must be
        # checked one at a time: esmfold2_ph/designer.py takes --omit_AA but has
        # no --use_argmax_mpnn, so gating both on one probe makes argparse reject
        # the whole command. Keep each supported flag with its value tokens.
        argv += _supported_extra(g, p["extra"])
    else:
        raise ValueError(panel)

    # per-generator argv that corrects a backend-specific default (see spec.py)
    argv += _supported_extra(g, g.get("gen_extra", []))

    _flag(gen, "designs", n_designs or p["num_designs"], argv)
    _flag(gen, "cycles", p["num_cycles"], argv)
    _flag(gen, "recycles", RECYCLES, argv)
    _flag(gen, "mpnn", p.get("num_mpnn", 1), argv)
    _flag(gen, "percent_x", px, argv)
    _flag(gen, "name", name, argv)
    if not g.get("cwd_is_out"):
        _flag(gen, "out", out, argv)

    return {
        "gen": gen, "panel": panel, "key": key, "arm": arm, "name": name,
        "out": out, "argv": argv,
        "expect": n_designs or p["num_designs"],
        "cycles": p["num_cycles"],
    }


def enumerate_jobs(panels, generators, px_arms, n_designs):
    """n_designs: None, an int applied to every panel, or a {panel: int} map."""
    jobs = []
    for panel in panels:
        n = n_designs.get(panel) if isinstance(n_designs, dict) else n_designs
        if panel == "2A":
            keys = [f"len{L}" for L in FIG2A_LENGTHS]
        elif panel == "2C":
            try:
                from benchmark.paper_fig2.targets_2c import FIG2C_TARGETS
            except ImportError:
                print("  2C skipped: benchmark/paper_fig2/targets_2c.py not written yet")
                continue
            keys = [k for k in FIG2C_TARGETS
                    if k not in MULTISEGMENT_2C or os.environ.get("FIG2_ALLOW_FUSED")]
        else:
            keys = list(FIG2F_LIGANDS)
        for gen in generators:
            for px in px_arms:
                for key in keys:
                    jobs.append(build_job(gen, panel, key, px, n))
    return jobs


# ── Completion check ──────────────────────────────────────────────────────────

def produced(job):
    """Count final-cycle structures already on disk for this job."""
    if job.get("unsupported"):
        return 0
    pats = [os.path.join(job["out"], "**", g)
            for g in final_structure_globs(job["cycles"])]
    seen = set()
    for p in pats:
        seen.update(glob.glob(p, recursive=True))
    return len(seen)


def marker_path(job):
    return os.path.join(job["out"], ".complete")


def read_marker(job):
    """Designs asked for by a finished run, or 0 if it never finished."""
    try:
        with open(marker_path(job)) as fh:
            return int(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return 0


def is_done(job):
    expect = job.get("expect", 1)
    if produced(job) >= expect:
        return True
    # A run can legitimately yield fewer structures than requested: the pipeline
    # drops designs that fail its composition filter ("no eligible best design
    # with <= 20% alanine"). Without this marker such a cell never reaches
    # `expect`, so every supervisor pass would re-run it from scratch and the
    # queue would spin on the same few cells all night. The marker records the
    # count that run asked for, so raising --num-designs still re-runs it.
    return read_marker(job) >= expect


# ── Execution ─────────────────────────────────────────────────────────────────

def run_job(job, gpu):
    g = GENERATORS[job["gen"]]
    os.makedirs(job["out"], exist_ok=True)
    os.makedirs(LOG_ROOT, exist_ok=True)

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if g.get("needs_path_override"):
        env["PATH"] = os.path.dirname(g["python"]) + os.pathsep + env.get("PATH", "")
    if g.get("ld_library_path"):
        lib = os.path.join(os.path.dirname(os.path.dirname(g["python"])), "lib")
        env["LD_LIBRARY_PATH"] = lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")

    # CUDA_VISIBLE_DEVICES already isolates one device, so the child always
    # addresses it as 0. Passing the physical id here would index out of range.
    argv = list(job["argv"])
    gpu_flag = g["flags"].get("gpu")
    if gpu_flag:
        argv += [gpu_flag, "0"]

    logp = os.path.join(LOG_ROOT, f"{job['name']}.log")
    t0 = time.time()
    with open(logp, "w") as fh:
        fh.write(" ".join(argv) + "\n\n")
        fh.flush()
        rc = subprocess.call(
            argv, stdout=fh, stderr=subprocess.STDOUT, env=env,
            cwd=job["out"] if g.get("cwd_is_out") else REPO,
        )
    # Only a run that yielded something counts as complete. A clean exit with
    # zero structures is a failure, not a finished cell: of3 did exactly that on
    # all 8 of its 2F cells (every design rejected by the 20% alanine cap) and a
    # marker there would have permanently hidden the problem behind "complete".
    n = produced(job)
    if rc == 0 and n > 0:
        with open(marker_path(job), "w") as fh:
            fh.write(f"{job['expect']} {n}\n")
    return rc, time.time() - t0, logp


# A backend that exits cleanly but yields nothing will do so for every cell, so
# running the rest of its queue just burns GPU time: of3 cost ~16 GPU-h this way
# before anyone looked. After this many consecutive empty cells, skip the rest of
# that generator's jobs for the pass and say so loudly.
EMPTY_STRIKES = 2
_empty_streak = {}
_breaker_lock = threading.Lock()


def worker(gpu, q, results):
    while True:
        try:
            job = q.get_nowait()
        except queue.Empty:
            return
        with _breaker_lock:
            benched = _empty_streak.get(job["gen"], 0) >= EMPTY_STRIKES
        if benched:
            log(f"gpu{gpu}  {job['panel']} {job['gen']:9s} {job['arm']:5s} "
                f"{job['key']:10s} SKIP   generator benched after "
                f"{EMPTY_STRIKES} empty cells")
            q.task_done()
            continue
        try:
            rc, secs, logp = run_job(job, gpu)
            n = produced(job)
            status = "ok" if rc == 0 and n else ("empty" if rc == 0 else f"rc{rc}")
            with _breaker_lock:
                if status == "empty":
                    _empty_streak[job["gen"]] = _empty_streak.get(job["gen"], 0) + 1
                    if _empty_streak[job["gen"]] == EMPTY_STRIKES:
                        log(f"  !! {job['gen']} produced nothing in "
                            f"{EMPTY_STRIKES} cells -- benching it for this pass")
                else:
                    _empty_streak[job["gen"]] = 0
            log(f"gpu{gpu}  {job['panel']} {job['gen']:9s} {job['arm']:5s} "
                f"{job['key']:10s} {status:6s} {n}/{job['expect']} structures  "
                f"{secs/60:.1f} min")
            results.append({**{k: job[k] for k in ("panel", "gen", "key", "arm", "expect")},
                            "gpu": gpu, "rc": rc, "produced": n,
                            "minutes": round(secs / 60, 2), "log": logp})
        except Exception as exc:                                  # noqa: BLE001
            log(f"gpu{gpu}  {job['panel']} {job['gen']} {job['arm']} {job['key']} "
                f"CRASHED {exc}")
            results.append({**{k: job[k] for k in ("panel", "gen", "key", "arm")},
                            "gpu": gpu, "rc": -1, "error": str(exc)})
        finally:
            q.task_done()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="2A,2C,2F")
    ap.add_argument("--generators", default="boltz,af3,of3,protenix,chai,esmfold2")
    ap.add_argument("--gpus", default="1,2,4")
    ap.add_argument("--percent-x", default="100,70",
                    help="percent_X arms to run; 100 is the paper setting, 70 the new default")
    ap.add_argument("--num-designs", default=None,
                    help="override the design count: one number for every panel, "
                         "or per-panel as 2F=10,2C=4,2A=3")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run jobs already complete")
    a = ap.parse_args()

    panels = [p.strip() for p in a.panels.split(",") if p.strip()]
    gens = [g.strip() for g in a.generators.split(",") if g.strip()]
    gpus = [int(x) for x in a.gpus.split(",") if x.strip()]
    px_arms = [int(x) for x in a.percent_x.split(",") if x.strip()]

    # --num-designs is either one number or a per-panel map
    nd = a.num_designs
    if nd and "=" in nd:
        nd = {k.strip(): int(v) for k, v in
              (kv.split("=") for kv in nd.split(",") if kv.strip())}
    elif nd:
        nd = int(nd)

    jobs = enumerate_jobs(panels, gens, px_arms, nd)
    unsupported = [j for j in jobs if j.get("unsupported")]
    runnable = [j for j in jobs if not j.get("unsupported")]
    done = [j for j in runnable if is_done(j)]
    todo = runnable if a.force else [j for j in runnable if not is_done(j)]

    print(f"\nFigure 2 benchmark   panels={','.join(panels)}  "
          f"percent_X={px_arms}  gpus={gpus}")
    print(f"  {len(runnable)} runnable jobs   {len(done)} already complete   "
          f"{len(todo)} to run   {len(unsupported)} unsupported")
    for j in unsupported:
        print(f"    skip  {j['panel']} {j['gen']:9s} {j['arm']:5s} {j['key']:10s}  "
              f"{j['unsupported']}")

    if a.status:
        for j in runnable:
            print(f"  {j['panel']} {j['gen']:9s} {j['arm']:5s} {j['key']:10s} "
                  f"{produced(j)}/{j['expect']}")
        return
    if a.dry_run:
        for j in todo[:12]:
            print(f"\n  {j['panel']} {j['gen']} {j['arm']} {j['key']}:"
                  f"\n    {' '.join(j['argv'])}")
        if len(todo) > 12:
            print(f"\n  ... and {len(todo) - 12} more")
        return
    if not todo:
        print("\nNothing to do.")
        return

    q = queue.Queue()
    for j in todo:
        q.put(j)
    results = []
    threads = [threading.Thread(target=worker, args=(g, q, results), daemon=True)
               for g in gpus]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    os.makedirs(OUT_ROOT, exist_ok=True)
    resp = os.path.join(OUT_ROOT, f"run_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(resp, "w") as fh:
        json.dump(results, fh, indent=2)

    ok = sum(1 for r in results if r.get("rc") == 0 and r.get("produced"))
    print(f"\n{ok}/{len(results)} jobs produced structures in "
          f"{(time.time() - t0) / 3600:.1f} h\n  {resp}")


if __name__ == "__main__":
    main()
