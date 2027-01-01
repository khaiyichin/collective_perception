"""Run cells of Figs. 2-4 (static) with the authors' MultiAgentSim, or with own_model (--own), and save compact results.

usage: run_static.py OUT_DIR [--own] [--budget MIN] [--trials N] [--jobs N] topology:fill:period:accuracy ...
"""
import argparse
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np

import own_model as own

DELTAS = (0.01, 0.005)


def summarise(x, x_hat, fill, period):
    """x: trials x robots x (steps + 1)."""
    out = {}
    for name, arr in (("inf", x), ("loc", x_hat)):
        for d in DELTAS:
            k = own.convergence(arr, d)
            err = np.abs(np.take_along_axis(arr, k[..., None], -1)[..., 0] - fill)
            out[f"{name}_k_{d}"], out[f"{name}_err_{d}"] = k.astype(np.int32), err.astype(np.float32)
    marks = np.linspace(0, x.shape[-1] - 1, 6).astype(int)[1:]
    out["marks"], out["x_marks"], out["period"] = marks, x[..., marks], period
    return out


def cell(job):
    spec, folder, use_own, trials = job
    kind, fill, period, acc = spec.split(":")
    fill, period, rounds, n = float(fill), int(period), 1000, 100
    start, steps = time.time(), rounds * period
    if use_own:
        rng = np.random.default_rng(zlib.crc32(spec.encode()))
        runs = [own.trial(kind, n, steps, period, fill, None if acc == "U" else float(acc), rng) for _ in range(trials)]
        res = summarise(np.array([r[1] for r in runs]), np.array([r[0] for r in runs]), fill, period)
    else:
        from collective_perception_py.sim_modules import MultiAgentSim, SimParam
        np.random.seed(int.from_bytes(os.urandom(4), "little"))
        prob = {"min": 0.525, "max": 0.975, "incSteps": -2} if acc == "U" else {"min": acc, "max": acc, "incSteps": 1}
        param = SimParam({"numAgents": n, "commsGraph": {"type": kind, "commsPeriod": period, "commsProb": 1.0},
                          "sensorProb": prob, "targFillRatios": {"min": fill, "max": fill, "incSteps": 1},
                          "numTrials": trials, "numSteps": steps, "legacy": False})
        sim = MultiAgentSim(param, fill, param.sp_range[0])
        sim.run()
        res = summarise(sim.stats.x, sim.x_hat, fill, period)
        res["b"] = np.asarray(sim.sim_data.b_prob)
        res["edges"] = sim.sim_data.comms_network.graph.get_edges() if kind == "scale-free" else np.zeros(0)
    res["seconds"] = time.time() - start
    name = os.path.join(folder, spec.replace(":", "_"))
    np.savez_compressed(name + ".tmp.npz", **res)
    os.replace(name + ".tmp.npz", name + ".npz")
    return f"{spec} {res['seconds']:.0f} s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--own", action="store_true")
    ap.add_argument("--budget", type=float, default=1e9, help="start no new cell after this many minutes")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=2, help="cells run in parallel")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    todo = [s for s in args.specs if not os.path.exists(os.path.join(args.out, s.replace(":", "_") + ".npz"))]
    start, running = time.time(), []
    with Pool(args.jobs, maxtasksperchild=1) as pool:
        while todo or running:
            while todo and len(running) < args.jobs and time.time() - start < args.budget * 60:
                running.append(pool.apply_async(cell, ((todo.pop(0), args.out, args.own, args.trials),)))
            if not running:
                break
            for job in [r for r in running if r.ready()]:
                print(job.get())
                running.remove(job)
            time.sleep(0.2)
    print("cells left:", len(todo))


if __name__ == "__main__":
    main()
