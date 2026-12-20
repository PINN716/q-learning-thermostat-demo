# Q-learning thermostat demo

A small, self-contained teaching example of **tabular Q-learning** controlling a toy thermostat.

It follows the standard one-step Q-learning update from Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018), Section 6.5:

```
Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

## The toy problem
- **State:** room temperature, rounded to whole degrees (10–30 °C)
- **Actions:** heating off, low, or high
- **Dynamics:** the room loses a fixed fraction of its gap to a constant outdoor temperature each step, plus heat from the chosen action and a little random noise
- **Reward:** a penalty for distance from a 21 °C setpoint, plus a made-up cost for running the heater

The agent learns, by trial and error with ε-greedy exploration, which heating level to choose at each temperature.

> **Note:** The room model is invented for teaching. It does not represent any real building or HVAC system, and nothing here should be read as a claim about real-world energy savings.

## Run it
```bash
pip install -r requirements.txt
python thermostat_qlearning.py
```
It prints the learned policy (which heating level for each temperature) and, if matplotlib is installed, saves `learning_curve.png`.

## Things to try
- Change `ENERGY_COST` or `COMFORT_WEIGHT` and watch the policy trade comfort against energy
- Change `alpha`, `gamma`, or the exploration schedule
- Make `OUTDOOR` vary over the day and see why a temperature-only state stops being enough

## Reference
Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.

## License
MIT
