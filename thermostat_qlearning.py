"""
Tabular Q-learning on a toy thermostat.

A teaching example of the one-step Q-learning update
(Watkins, 1989; Sutton & Barto, 2018, Section 6.5).

The "room" is a deliberately simple made-up model: each step the
temperature drifts toward a fixed outdoor temperature, and the agent
can turn heating off, low, or high. It is NOT a model of any real
building and is not meant to say anything about real energy savings.
"""

import numpy as np

# ---- Toy environment ----------------------------------------------------
T_MIN, T_MAX = 10, 30          # temperature range (deg C), integer bins
SETPOINT = 21                  # desired temperature
OUTDOOR = 5.0                  # fixed outdoor temperature
LEAK = 0.1                     # fraction of indoor/outdoor gap lost per step
HEAT = [0.0, 1.5, 3.0]         # deg C added per step for off / low / high
ENERGY_COST = [0.0, 0.5, 1.0]  # made-up cost per step for each action
COMFORT_WEIGHT = 1.0
N_STATES = T_MAX - T_MIN + 1
N_ACTIONS = len(HEAT)


def step(temp, action, rng):
    """Advance the toy room by one step. Returns (next_temp, reward)."""
    next_temp = temp - LEAK * (temp - OUTDOOR) + HEAT[action]
    next_temp += rng.normal(0, 0.3)                     # small disturbance
    next_temp = int(np.clip(round(next_temp), T_MIN, T_MAX))
    reward = -COMFORT_WEIGHT * abs(next_temp - SETPOINT) - ENERGY_COST[action]
    return next_temp, reward


def idx(temp):
    return temp - T_MIN


# ---- Q-learning ---------------------------------------------------------
def train(episodes=2000, steps=48, alpha=0.1, gamma=0.95,
          eps_start=1.0, eps_end=0.05, seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    returns = []
    for ep in range(episodes):
        eps = eps_end + (eps_start - eps_end) * np.exp(-ep / (episodes / 5))
        temp = int(rng.integers(T_MIN, T_MAX + 1))
        total = 0.0
        for _ in range(steps):
            s = idx(temp)
            # epsilon-greedy action selection
            if rng.random() < eps:
                a = int(rng.integers(N_ACTIONS))
            else:
                a = int(np.argmax(Q[s]))
            temp, r = step(temp, a, rng)
            s2 = idx(temp)
            # Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
            td_target = r + gamma * np.max(Q[s2])
            Q[s, a] += alpha * (td_target - Q[s, a])
            total += r
        returns.append(total)
    return Q, returns


def main():
    Q, returns = train()
    names = ["off", "low", "high"]
    print("Learned greedy policy (temperature -> heating):")
    for t in range(T_MIN, T_MAX + 1):
        print(f"  {t:2d} C -> {names[int(np.argmax(Q[idx(t)]))]}")
    k = 100
    print(f"\nAverage return, first {k} episodes: {np.mean(returns[:k]):.1f}")
    print(f"Average return, last  {k} episodes: {np.mean(returns[-k:]):.1f}")

    try:
        import matplotlib.pyplot as plt
        smooth = np.convolve(returns, np.ones(k) / k, mode="valid")
        plt.plot(smooth)
        plt.xlabel("Episode")
        plt.ylabel(f"Return ({k}-episode moving average)")
        plt.title("Tabular Q-learning on a toy thermostat")
        plt.tight_layout()
        plt.savefig("learning_curve.png", dpi=120)
        print("\nSaved learning_curve.png")
    except ImportError:
        print("\n(Install matplotlib to save a learning curve plot.)")


if __name__ == "__main__":
    main()
