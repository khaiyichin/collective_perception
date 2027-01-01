---
venue: IROS
year: 2023
repo: khaiyichin__collective_perception
url: https://github.com/khaiyichin/collective_perception
commit: 04111dc
paper: Minimalistic Collective Perception with Imperfect Sensors
languages: Python, C++, Buzz (MATLAB scripts not used)
ros: none
upstream_docker: none (Apptainer recipes, translated)
replication_files: docker/ (Dockerfile, demo.py, run_static.py, run_dynamic.py, own_model.py, check_identical.py, run_tests.sh)
base_image: ubuntu:20.04
gpu_required: "no"
data: none (simulation)
demo: "library against independent code on identical observations, a small static study (100 robots, 3 topologies), two ARGoS trials"
run_command: docker build -t osrr/khaiyichin__collective_perception:demo . && docker run --rm --init osrr/khaiyichin__collective_perception:demo
result: partial
result_detail: "Figs. 3b, 4a and 4c run in full (30 trials) with the authors' simulators and hold (3b: 11/11 medians); 2a-d and 3a hold with an independent numpy code identical to the library to 1e-15; Figs. 4b, 4d, 5b-d not run with the authors' code in the first study (4b later, see Test of this branch), 5a and 2d only 6 of 11 accuracies"
fixes: "graph-tool pinned to 2.45 from conda-forge (2.55 to 2.80 give wrong scale-free graphs, apt key revoked); missing assumed_sensor_probability node added to the ARGoS file; setuptools 65.5.1; Catch2 fetched in the image; no -march=native"
image_size: 1.83 GB
build_minutes: 9
work_minutes: 465
date: "2026-12-31"
---

## Summary
Robots with faulty ground sensors estimate the fraction f of black tiles by fusing their own estimate with their neighbours'. Both simulators
(static graphs in Python, moving robots in ARGoS) run. The criterion was written before the first build, with 89 medians digitised from the figure
bitmaps. Every figure that was run completely with the authors' code holds. The result is `partial` because the full set costs about 50 more CPU-hours.

## Repository
`collective_perception_static` (graph-tool, pure Python loops), `collective_perception_dynamic` (ARGoS 3, Buzz, Khepera IV, protobuf), Apptainer
recipes, plotting scripts. No parameter files for the paper's experiments; they were written from Sec. IV.

## Steps
1. Dockerfile translated from `apptainer/def/argos_buzz_base.def` (its pinned ARGoS, Buzz and Khepera IV commits) and `multi_agent_sim_full_no_qt.def`.
2. The graph-tool apt repository of the recipe is refused (`EXPKEYSIG`; the owner revoked that subkey as compromised/lost): conda-forge used instead.
3. `canonicalize_version() got an unexpected keyword argument`: setuptools too new for the pinned packaging 21.3; pinned to 65.5.1.
4. The shipped `param_multi_agent_sim_dynamic.argos` ends with exit code 1: the node `assumed_sensor_probability`, required in
   `collective_perception_loop_functions.cpp:407`, is missing (it is in the docs). ARGoS names the node on stderr. Added; robot disabling set off; paper values for N, r, V, D.
5. Authors' tests: pytest 23 passed, Catch2 44 assertions passed, beta CDF check passed.
6. First study with the unpinned graph-tool 2.57: the K of all 11 markers of Fig. 3b was above or equal to the paper's (up to 51 rounds). Cause: its
   `price_network(100, directed=False)` (used in `sim_modules.py:297`) gives a hub of ~65 links and 94 leaves; 2.45 and 4.8 give 19 and 66, as
   Barabasi-Albert graphs do; 2.59 and 2.80 are wrong too (exact range and cause in "Test of this branch"). Pinned to 2.45 (the README's minimum) and all scale-free cells run again. The old cells had
   also met the tolerances (3b 10/11); they are kept apart and not used. The change was recorded when it was made; no threshold was changed.
7. One batch was lost twice to the 6 GB limit because of a memory leak in our own driver (fixed).

## Result
Medians over 30 trials x N robots, convergence K / error, ours (paper). Tolerance: 5 % of the axis for K, max(0.005, 25 %) for the error.

| Panel | b=w 0.525 | 0.675 | 0.825 | 0.975 | U | agree |
|---|---|---|---|---|---|---|
| 3b scale-free, R=1, authors' code | 996/.117 (994/.121) | 854/.018 (848/.019) | 623/.010 (609/.011) | 438/.008 (435/.008) | 717/.013 (713/.014) | 11/11, holds |
| 2d scale-free, R=10, authors' code | 965/.041 (966/.040) | 360/.007 (369/.007) | 144/.005 (hidden) | 72/.005 (74/.005) | 209/.006 (hidden) | 4/4, 6 of 11 cells |
| 5a ARGoS, D=1, authors' code | 9917/.047 (9928/.045) | 9042/.006 (9170/.007) | 5408/.003 (6036/.003) | 2552/.003 (2992/.003) | 8187/.005 (7805/.004) | 5/6, 6 of 11 cells |

| Fig. 4, fraction of correct decisions at 0.525 | ours | paper | others |
|---|---|---|---|
| 4a scale-free, f=0.55 (200...1000 rounds) | .278 .394 .469 .528 .589 | .295 .405 .475 .548 .598 | 0.675: .983 .999 1 1 1; 0.825, 0.975: 1; U: .982 ... .999 |
| 4c ARGoS D=1, f=0.55 (2000...10000 steps) | .235 .339 .371 .508 .528 | .240 .350 .433 .502 .560 | 0.675: .972 .999 1 1 1; 0.825, 0.975: 1; U: .979 ... .997 |

Independent numpy code (`docker/own_model.py`): on identical observations (4 topologies, f 0.55 and 0.95, b 0.525/0.675/0.975/U) the difference is below 1e-15,
saturated estimates (0 and 1) included. Its own 30-trial runs hold for 2a 10/10, 2b 3/3, 2c 9/9, 2d 7/7, 3a 9/9, 3b 11/11, and 4b at 5/5 times. These are our
runs, not the authors' simulator.

Claims (A = authors' code, O = own code):
- C1 full topology fastest: holds (O; A only in the 2-trial demo). C2 median error < 0.05 in sparse networks: holds (O, max 0.041; A for the 6 cells of 2d, max 0.041).
- C3 informed faster and better than local: holds for every accuracy (O); the error gain is 40 % at 0.525 and 4-8 % at 0.975.
- C4 f = 0.95 easier than 0.55: 11/11 static (O); dynamic not run. C5 R = 1 slower than R = 10: holds (O all; A for the 6 accuracies run).
- C6 heterogeneous between 0.675 and 0.825: holds (A: 3b, 2d and 5a; O: all).
- C7 consensus at the end for the accuracies run (0.675, 0.825, 0.975), f = 0.55: 100 % of the robots, scale-free and D = 1 (A); f = 0.95 static 100 % (O), dynamic not run.
  Not all heterogeneous robots agree at the end: 99.9 % (4a) and 99.7 % (4c).
- C8 density: not run. In the paper's own Fig. 5 at f = 0.95, D = 10 is not faster than D = 1 for 0.675-0.825 (e.g. 7896 against 7744 steps at 0.725).
- C9 ring and line similar: holds (O, within 10 rounds).

Differences and defects:
- 5a: K at 0.825 and 0.975 is 10-15 % lower than in the paper (bootstrap standard errors of our medians 248 and 105 steps). Cause not found.
- `viz_modules.py:591`: with `np.digitize` an estimate of exactly 1.0 falls in an 11th bin and counts as wrong. It lowers the curve of 0.525 at f = 0.95 (O: .339
  instead of .480 at 200 rounds, .681 instead of .760 at 1000). The paper's Fig. 4b (.332, .710) has this effect.
- `viz_modules.py:19`: the default convergence threshold is 0.005, the paper says 0.01. The figures match 0.01 (with 0.005 only 2/11 of 3b agreed, first graphs).
- `sim_modules.py:168`: for perfect sensors (b = w = 1) the Fisher information is computed but not assigned: `UnboundLocalError` (checked). Not used in the paper.
- `_create_scale_free_graph` is called once per cell: the 30 trials of a cell share one random graph, so graph-to-graph variation (standard deviation 5-11 rounds at R = 1) is not averaged.
- A trial that never settles gets its last step as K, as the paper states. Robots without neighbours keep their last social estimate (`brain.cpp`), as in Algorithm 1.

Demo (3 min): `largest hub 18.4 links`, `full 134, ring 581, scale-free 650 rounds (local ~800)`, ARGoS 100 % correct at f = 0.55 and 0.95, `[demo] RESULT: PASS`.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/khaiyichin__collective_perception.git
cd khaiyichin__collective_perception
docker build -t osrr/khaiyichin__collective_perception:demo .
docker run --rm --init osrr/khaiyichin__collective_perception:demo
docker run --rm --init -v <out>:/out osrr/khaiyichin__collective_perception:demo python3 docker/run_static.py /out scale-free:0.55:10:0.675
docker run --rm --init -v <out>:/out osrr/khaiyichin__collective_perception:demo python3 docker/run_dynamic.py /out 1:0.55:0.675
```
`<out>` must be writable by uid 1001. Cells: topology:f:R:accuracy and density:f:accuracy; `U` = heterogeneous.

## Limitations / notes
- Not run with the authors' code, with the cost in CPU-hours (2 cells in parallel, estimated from the cells run): 2a+2c 5, 2b 8, 3a+4b 5, rest of 2d 2, line 5, rest of 5a 4,
  5c+4d 8, 5b 8, 5d 8 (D = 10 taken as D = 1). N = 10 robots and other f were not run.
- The study used about 6.5 h of wall time instead of the planned 4, because of the graph-tool error and the lost batches.
- ARGoS cells were run as 2 x 15 trials; the trials of one process are expected to share the initial robot positions (not checked). jemalloc is preloaded for speed only.
- Several medians of the figures are hidden under other markers and could not be scored (2b: 3 readable of 11).
- Raw results, criterion and digitised targets of this first study are kept on the computer where it ran, not in this repository.

## Reviewer note (2026-12-31)
The medians and Fig. 4 fractions of the authors' code (five accuracies per panel) recomputed from the raw files, same values. A second simulation written from the
paper's equations gives for Fig. 3b (0.525, 0.675, 0.825, 0.975, U) K = 996, 851, 620, 432, 710 rounds; authors' code 996, 854, 623, 438, 717. The defects
at `sim_modules.py:168`, `viz_modules.py:591` and `collective_perception_loop_functions.cpp:407` were confirmed in the source.

## Test of this branch
2027-01-01, on a second computer (CPU only, 3 cores, 12 GB), at 04111dc (the current `main`).
- The files are now all in `docker/`: build with `docker build -f docker/Dockerfile -t collective-perception .` (4.5 min). `run_static.py` and `run_dynamic.py` have a new option
  `--jobs N`, and the demo prints the limit of each criterion; the criteria are the same.
- Demo: all 11 criteria ok, `RESULT: PASS` (2 min 16 s). Authors' tests: pytest 23 passed, Catch2 44 assertions passed, beta CDF check passed.
- Fig. 3b again with the authors' simulator, all 11 accuracies, 30 trials (12 min with 3 cells in parallel). The paper's markers were read again from the figure. Same tolerance: 11/11.

  | b=w | K / error, here | paper |
  |---|---|---|
  | 0.525 | 996 / 0.120 | 994 / 0.121 |
  | 0.575 | 966 / 0.045 | 967 / 0.042 |
  | 0.625 | 918 / 0.027 | 916 / 0.026 |
  | 0.675 | 848 / 0.020 | 848 / 0.019 |
  | 0.725 | 775 / 0.016 | 780 / 0.015 |
  | 0.775 | 706 / 0.013 | 694 / 0.013 |
  | 0.825 | 625 / 0.011 | 609 / 0.011 |
  | 0.875 | 546 / 0.010 | 541 / 0.010 |
  | 0.925 | 492 / 0.009 | 493 / 0.009 |
  | 0.975 | 442 / 0.008 | 435 / 0.008 |
  | U | 708 / 0.013 | 713 / 0.014 |
- Fig. 5a (D = 1, f = 0.55), 3 x 10 trials: 0.825 gives 5476 / .0032 (paper 6036 / .003, first computer 5408), outside the tolerance of 500 steps; 0.975 gives 2944 / .0027
  (paper 2992 / .003, first computer 2552), inside. Resampling whole trials gives a standard error of 216 and 145 steps, so part of the differences can be chance. The
  10-15 % of the first study is therefore 9-10 % at 0.825 on both computers, but 15 and 2 % at 0.975.
- Fig. 4b (f = 0.95, R = 10, 30 trials, 200...1000 rounds), not run with the authors' simulator in the first study, now complete. Fraction of correct decisions with the
  authors' rule: 0.525: .378 .506 .598 .671 .729 (paper, read from the figure: .33 .51 .60 .67 .71); 0.675: .992 1 1 1 1; U: .990 .995 .999 .999 .999; 0.825 and 0.975: 1 at all five times.
  Without the last edge in `bin_arr` the same runs give for 0.525: .523 .617 .685 .756 .803; 14.5 to 7.4 % of the estimates are exactly 1.0.
- graph-tool, `price_network(100, directed=False)`, 300 graphs per version from conda-forge (largest hub, robots with one link): 2.45, 2.46, 2.51, 2.52, 2.54: 19, 66;
  2.55: 62, 93; 2.56: segmentation fault; 2.57: 62, 94; 2.59: 58, 90; 2.80: 56, 88; 2.83, 2.84, 2.85, 2.86, 2.88, 2.90, 2.98, 4.8: 19, 66. Own Barabasi-Albert graphs: 19, 66.
  In the wrong versions the hub is vertex 0 or 1 in 98 to 100 % of the graphs (right versions: 56 to 71 %). Cause, from the headers in the packages: 2.55 to 2.80 declare
  `idx_set<..., false, false> visited(num_vertices(g))` in `graph_price.hh`, a table with the size of the seed graph (2) and no size check; 2.83 has the size check again.
  No issue or release note of graph-tool about it was found.
- The signing subkey of the graph-tool apt repository (focal) was revoked on 2025-07-20 with the reason "Secret key has been lost."; `apt` reports `EXPKEYSIG`.
- The shipped ARGoS example prints `[FATAL] Node 'assumed_sensor_probability' not found` on stderr (the first version of this log said that the message was empty). With the node it runs.
- `get_decision_fractions` called with the estimates 0.91, 0.95, 0.99, 0.999999 and 1.0, f = 0.95 and 10 bins gives 0.8 instead of 1. b = w = 1 gives the `UnboundLocalError`.
