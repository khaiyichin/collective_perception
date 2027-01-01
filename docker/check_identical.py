"""Library against own_model on identical observations: returns the largest differences."""
import numpy as np

import own_model as own
from collective_perception_py.sim_modules import MultiAgentSim, SimParam


def compare(kind, fill, acc, robots=20, steps=2000, period=10, trials=2):
    prob = {"min": 0.525, "max": 0.975, "incSteps": -2} if acc == "U" else {"min": acc, "max": acc, "incSteps": 1}
    param = SimParam({"numAgents": robots, "commsGraph": {"type": kind, "commsPeriod": period, "commsProb": 1.0},
                      "sensorProb": prob, "targFillRatios": {"min": fill, "max": fill, "incSteps": 1},
                      "numTrials": trials, "numSteps": steps, "legacy": False})
    sim = MultiAgentSim(param, fill, param.sp_range[0])
    sim.run()
    adj = np.zeros((robots, robots))
    for i, j in sim.sim_data.comms_network.graph.get_edges()[:, :2]:
        adj[int(i), int(j)] = adj[int(j), int(i)] = 1
    worst = np.zeros(4)
    saturated = 0
    for k in range(trials):
        b = np.array(sim.sim_data.b_prob)[:, k:k + 1] if acc == "U" else np.full((robots, 1), acc)
        x_hat, alpha = own.local_estimate(np.cumsum(sim.sim_data.agent_obs[k], 1), np.arange(1, steps + 1), b)
        x, gamma = own.informed(x_hat, alpha, adj, period)
        saturated += int(np.sum((x_hat == 0) | (x_hat == 1)))
        pairs = ((x_hat, sim.x_hat[k]), (x, sim.stats.x[k]), (alpha, sim.alpha[k]), (gamma, sim.stats.gamma[k]))
        for q, (mine, lib) in enumerate(pairs):
            diff = np.abs(mine - lib[:, 1:])
            worst[q] = max(worst[q], np.max(diff if q < 2 else diff / mine))
    return worst, saturated, adj.sum() / 2


def main(steps=2000, trials=2):
    total = np.zeros(4)
    for kind in ("full", "ring", "line", "scale-free"):
        for fill in (0.55, 0.95):
            for acc in (0.525, 0.675, 0.975, "U"):
                worst, saturated, edges = compare(kind, fill, acc, steps=steps, trials=trials)
                total = np.maximum(total, worst)
                print(f"{kind:10s} f={fill} b={acc}: max diff x_hat {worst[0]:.1e} x {worst[1]:.1e}, "
                      f"rel. alpha {worst[2]:.1e} gamma {worst[3]:.1e}; saturated {saturated}, edges {edges:.0f}")
    print("worst:", total, "IDENTICAL" if np.all(total < 1e-9) else "DIFFERENT")
    return bool(np.all(total < 1e-9))


if __name__ == "__main__":
    main()
