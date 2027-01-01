"""Run cells of Figs. 4-5 (dynamic, ARGoS) with the authors' run_dynamic_simulations and save compact results.

usage: run_dynamic.py OUT_DIR [--budget MIN] [--trials N] [--jobs N] density:fill:accuracy[:part] ...
(a cell of 30 trials takes 40-60 min of CPU: it can be split in parts, e.g. --trials 15 with :a and :b)
"""
import argparse
import glob
import math
import os
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import own_model as own
from pb2 import simulation_set_pb2

ROOT = "/collective_perception"
EXAMPLE = ROOT + "/scripts/examples/param/param_multi_agent_sim_dynamic.argos"
BINARY = ROOT + "/collective_perception_dynamic/build/src/run_dynamic_simulations"
JEMALLOC = "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"  # the Buzz VM spends much of its time in malloc: 20 % faster
ROBOTS, RANGE, SPEED, STEPS = 25, 0.7, 14.0, 10000


def write_config(path, folder, density, fill, acc, trials, steps=STEPS):
    """The shipped example with the paper's parameters; the tile stays 1 cm (10 m arena, 1000 tiles)."""
    tree = ET.parse(EXAMPLE)
    root = tree.getroot()
    root.find("framework/experiment").set("length", str(steps // 10))
    cp = root.find("loop_functions/collective_perception")
    cp.find("fill_ratio_range").attrib.update(min=str(fill), max=str(fill), steps="1")
    prob = dict(min="0.525", max="0.975", steps="-2") if acc == "U" else dict(min=acc, max=acc, steps="1")
    cp.find("sensor_probability_range").attrib.update(prob)
    cp.find("speed").set("value", str(SPEED))
    cp.find("num_trials").set("value", str(trials))
    cp.find("robot_disabling").set("amount", "0")
    for kind in ("motion_disable", "comms_disable", "sense_disable"):
        cp.find("robot_disabling/" + kind).set("bool", "false")
    cp.find("path").attrib.update(folder=folder, stats="stats.pbs", agent_data="agent.pbad", include_datetime="false")
    # required by the loop functions but missing in the shipped example
    ET.SubElement(cp, "assumed_sensor_probability", bool="false", value="-1")
    side = math.sqrt(ROBOTS * math.pi * RANGE**2 / density)
    wall = (side + 0.1) / 2                              # as compute_wall_positions.cpp
    for box in root.findall("arena/box"):
        sign = -1 if box.get("id") in ("wall_south", "wall_west") else 1
        pos = (0, sign * wall) if box.get("id") in ("wall_north", "wall_south") else (sign * wall, 0)
        box.find("body").set("position", f"{pos[0]},{pos[1]},0")
    dist = root.find("arena/distribute")
    dist.find("position").attrib.update(min=f"{-wall},{-wall},0", max=f"{wall},{wall},0")
    dist.find("entity").set("quantity", str(ROBOTS))
    dist.find("entity/kheperaiv").set("rab_range", str(RANGE))
    tree.write(path)


def cell(job):
    spec, out, trials = job
    density, fill, acc = spec.split(":")[:3]
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        config = os.path.join(tmp, "run.argos")
        write_config(config, tmp, float(density), float(fill), acc, trials)
        env = dict(os.environ, LD_PRELOAD=JEMALLOC if os.path.exists(JEMALLOC) else "")
        log = subprocess.run([BINARY, "-c", config, "-n"], cwd=tmp, check=False, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, universal_newlines=True)
        found = glob.glob(os.path.join(tmp, "*", "stats.pbs"))
        if log.returncode or not found:
            return f"{spec} FAILED ({log.returncode}): {log.stdout[-1500:]}"
        msg = simulation_set_pb2.SimulationStatsSet()
        with open(found[0], "rb") as handle:
            msg.ParseFromString(handle.read())
    rts = msg.stats_packets[0].rts
    x = np.array([[np.array(a.x, np.float32) for a in s.agent_informed_vals] for s in rts.swarm_informed_vals], float)
    conf = np.array([[a.conf[-1] for a in s.agent_informed_vals] for s in rts.swarm_informed_vals])
    res = {}
    for d in (0.01, 0.005):
        k = own.convergence(x, d)
        res[f"inf_k_{d}"] = k
        res[f"inf_err_{d}"] = np.abs(np.take_along_axis(x, k[..., None], -1)[..., 0] - float(fill))
    marks = np.arange(1, 6) * (x.shape[-1] - 1) // 5
    res.update(marks=marks, x_marks=x[..., marks], period=1, shape=x.shape, density=msg.sim_set.density, conf_end=conf,
               local_conf_end=[s.conf_mean[-1] for s in rts.local_vals], local_x_mean=np.array([s.x_mean[-1] for s in rts.local_vals]),
               seconds=time.time() - start)
    np.savez_compressed(os.path.join(out, spec.replace(":", "_") + ".npz"), **res)
    return f"{spec} {res['seconds']:.0f} s, x {x.shape}, density {msg.sim_set.density:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--budget", type=float, default=1e9, help="start no new cell after this many minutes")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=2, help="cells run in parallel")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    todo = [s for s in args.specs if not os.path.exists(os.path.join(args.out, s.replace(":", "_") + ".npz"))]
    start, running = time.time(), []
    with ThreadPoolExecutor(args.jobs) as pool:
        while todo or running:
            while todo and len(running) < args.jobs and time.time() - start < args.budget * 60:
                running.append(pool.submit(cell, (todo.pop(0), args.out, args.trials)))
                time.sleep(1.1)                          # clock-based seeds
            if not running:
                break
            for job in [r for r in running if r.done()]:
                print(job.result())
                running.remove(job)
            time.sleep(0.2)
    print("cells left:", len(todo))


if __name__ == "__main__":
    main()
