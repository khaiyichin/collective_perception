"""Headless demo (< 5 min): equations on identical observations, a small static study, two short ARGoS cells."""
import os
import subprocess
import sys
import tempfile

import graph_tool.generation as gt_gen
import numpy as np

import check_identical

HERE = os.path.dirname(os.path.abspath(__file__))


def run(script, out, trials, *specs):
    subprocess.run([sys.executable, os.path.join(HERE, script), out, "--trials", str(trials), *specs], check=True)


def load(folder, spec):
    with np.load(os.path.join(folder, spec.replace(":", "_") + ".npz")) as data:
        return {k: data[k] for k in data.files}


def main():
    checks = {}
    print("[demo] 1. library and independent code on identical observations")
    checks["identical estimates (difference < 1e-9)"] = check_identical.main(steps=1000, trials=1)
    hubs = [np.bincount(gt_gen.price_network(100, directed=False).get_edges()[:, :2].astype(int).ravel()).max()
            for _ in range(200)]
    print(f"[demo]   scale-free graphs of 100 robots: largest hub {np.mean(hubs):.1f} links on average (Barabasi-Albert: 19)")
    checks["scale-free graphs: mean largest hub between 15 and 24 links"] = 15 < np.mean(hubs) < 24
    with tempfile.TemporaryDirectory() as tmp:
        print("[demo] 2. static simulator, 100 robots, R = 1, C = 1000, f = 0.55, b = w = 0.825, 2 trials (paper: 30)")
        kinds = ("full", "ring", "scale-free")
        run("run_static.py", tmp, 2, *[f"{k}:0.55:1:0.825" for k in kinds])
        med = {}
        for kind in kinds:
            res = load(tmp, f"{kind}:0.55:1:0.825")
            med[kind] = np.median(res["inf_k_0.01"])
            print(f"[demo]   {kind:10s} median convergence {med[kind]:.0f} (local {np.median(res['loc_k_0.01']):.0f}) rounds, "
                  f"median error {np.median(res['inf_err_0.01']):.4f} (local {np.median(res['loc_err_0.01']):.4f})")
            checks[kind + " informed faster than local"] = med[kind] < np.median(res["loc_k_0.01"])
            checks[kind + " error < 0.05"] = np.median(res["inf_err_0.01"]) < 0.05
        checks["full topology fastest"] = med["full"] < min(med["ring"], med["scale-free"])
        print("[demo] 3. ARGoS, 25 Khepera IV, D = 1, 10000 steps, 1 trial (paper: 30)")
        specs = ("1:0.55:0.825", "1:0.95:0.825")
        run("run_dynamic.py", tmp, 1, *specs)
        for spec in specs:
            res = load(tmp, spec)
            fill = float(spec.split(":")[1])
            right = np.mean((res["x_marks"][..., -1] >= fill - 0.05) & (res["x_marks"][..., -1] < fill + 0.05))
            print(f"[demo]   f = {fill}: median convergence {np.median(res['inf_k_0.01']):.0f} steps, "
                  f"median error {np.median(res['inf_err_0.01']):.4f}, correct bin of 10: {100 * right:.0f} % of the robots")
            checks[f"ARGoS f = {fill} consensus: all robots in the correct bin, median error < 0.05"] = right == 1 and np.median(res["inf_err_0.01"]) < 0.05
    for name, good in checks.items():
        print(f"[demo] {'ok  ' if good else 'FAIL'} {name}")
    good = all(checks.values())
    print("[demo] RESULT:", "PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
