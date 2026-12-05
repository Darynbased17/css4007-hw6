# HW6 Submission — Grid World: calculate, simulate, solve

Student: Darynbased17

## Setup and run

```
python -m venv .venv
.venv\Scripts\activate
pip install gymnasium numpy
mkdir outputs
python part_b.py > outputs/part_b_results.txt
python solver.py > outputs/part_c_results.txt
```

Versions used: Python 3.14, gymnasium 1.4.0, numpy 2.5.3 (checked with `pip show gymnasium numpy`).

Files:

| File | Content |
|---|---|
| `part_a.jpg` | Part A paper calculations |
| `part_b.py` | FrozenLake runner, random vs fixed policy |
| `floors.py` | Floor rules (reward, terminal, slippery), separate from the solver |
| `solver.py` | Value iteration, policy extraction, checks, simulation |
| `outputs/part_b_results.txt` | Part B summary table and traces |
| `outputs/part_b_episodes.csv` | Part B, one row per episode (600 rows) |
| `outputs/part_b_summary.csv` | Part B, one row per batch |
| `outputs/part_b_render.txt` | One episode with text rendering |
| `outputs/part_c_results.txt` | Part C value maps, policies, checks, simulation summary |
| `outputs/part_c_episodes.csv` | Part C, one row per episode (300 rows) |

---

## Part A — Paper calculations

Full calculations are in `part_a1.jpg`.
Policy in`part_a2.jpg`

### A1. MDP components

- **States:** the 9 nonterminal tiles (1,1), (1,2), (1,3), (2,1), (2,3), (3,1), (3,2), (3,3), (3,4). G and H are terminal with value 0. The wall is not a state.
- **Actions:** up, right, down, left.
- **Transitions:** on S, `.` and M the chosen direction happens with probability 1. When a move starts on ice, the chosen direction happens with probability 0.8 and each perpendicular direction with 0.1. Moving into a wall or outside the map leaves the agent in place.
- **Rewards:** the reward of the tile where the move ends: S and `.` -1, M -3, I -1, G +10, H -10.
- **Objective:** maximize the expected discounted return `r0 + 0.9*r1 + 0.9^2*r2 + ...`.

### A2. V1

With V0 = 0, V1 is the best expected one-step reward.

```
       1     2     3     4
1 |  -1  |  -1  |  10  |  G   |
2 |  -1  |  #   |  -1  |  H   |
3 |  -1  |  -1  |  -1  |  -1  |
```

Ice (2,3): up = 0.8(-1) + 0.1(-1) + 0.1(-10) = -1.9; right = 0.8(-10) + 0.1(-1) + 0.1(-1) = -8.2; down = -1.9; left = 0.8(-1) + 0.1(-1) + 0.1(-1) = -1. So V1(2,3) = -1.

### A3. V2

Action value = reward + 0.9 * V1(next).

**(1,2) M:** up (stay on M) -3 + 0.9(-1) = -3.9; right -1 + 0.9(10) = 8; down (wall, stay on M) -3.9; left -1 + 0.9(-1) = -1.9. **V2 = 8.**

**(1,3):** up (stay) -1 + 0.9(10) = 8; right (G) 10 + 0.9(0) = 10; down (ice) -1 + 0.9(-1) = -1.9; left (M) -3 + 0.9(-1) = -3.9. **V2 = 10.**

**(2,3) ice.** Outcome values: up to (1,3) = 8; right to H = -10; down to (3,3) = -1.9; left into wall, stay on ice = -1.9.

- up: 0.8(8) + 0.1(-1.9) + 0.1(-10) = 5.21
- right: 0.8(-10) + 0.1(8) + 0.1(-1.9) = -7.39
- down: 0.8(-1.9) + 0.1(-1.9) + 0.1(-10) = -2.71
- left: 0.8(-1.9) + 0.1(8) + 0.1(-1.9) = -0.91

**V2 = 5.21.**

### A4. Best actions after two rounds

(1,2) right, (1,3) right, (2,3) up. No ties.

Two rounds only look two steps ahead. Tiles further from G (for example S) have not yet felt the goal reward, so their values and possibly the best actions will still change. The ice tile already changed its best action between V1 (left) and V2 (up). A policy is only shown to be optimal once the values stop changing (convergence), which is done in Part C.

---

## Part B — FrozenLake simulations

`FrozenLake-v1`, `map_name="4x4"`, default rewards (+1 at G, 0 otherwise), 100-step limit. Batch seeds 11, 22, 33; episode `i` reset with seed `1000 * batch_seed + i`. The random action generator is seeded with the batch seed. The same episode seeds are used in all four conditions.

**Fixed policy** Actions: 0 left, 1 down, 2 right, 3 up. Intended path 0 -> 4 -> 8 -> 9 -> 10 -> 14 -> 15.

| State | 0 | 1 | 2 | 3 | 4 | 6 | 8 | 9 | 10 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Action | down | left | down | left | down | down | right | right | down | right | right |

### Results

| Slippery? | Policy | Batch seed | Goals /50 | Holes /50 | Time limits /50 | Success % | Mean steps |
|---|---|---|---|---|---|---|---|
| False | random | 11 | 2 | 48 | 0 | 4.0 | 9.78 |
| False | random | 22 | 0 | 50 | 0 | 0.0 | 6.90 |
| False | random | 33 | 0 | 50 | 0 | 0.0 | 7.44 |
| False | fixed | 11 | 50 | 0 | 0 | 100.0 | 6.00 |
| False | fixed | 22 | 50 | 0 | 0 | 100.0 | 6.00 |
| False | fixed | 33 | 50 | 0 | 0 | 100.0 | 6.00 |
| True | random | 11 | 0 | 50 | 0 | 0.0 | 8.44 |
| True | random | 22 | 1 | 49 | 0 | 2.0 | 7.76 |
| True | random | 33 | 0 | 50 | 0 | 0.0 | 7.30 |
| True | fixed | 11 | 3 | 47 | 0 | 6.0 | 5.52 |
| True | fixed | 22 | 2 | 48 | 0 | 4.0 | 5.20 |
| True | fixed | 33 | 0 | 50 | 0 | 0.0 | 4.76 |

### Traces (states visited)

- Not slippery, fixed, goal: `[0, 4, 8, 9, 10, 14, 15]`
- Not slippery, random, hole: `[0, 0, 0, 0, 4, 8, 4, 8, 8, 4, 5]`
- Slippery, fixed, goal: `[0, 0, 0, 0, 0, 4, 8, 9, 13, 13, 13, 13, 14, 14, 10, 9, 13, 14, 14, 14, 14, 15]`
- Slippery, fixed, hole: `[0, 1, 1, 1, 1, 0, 4, 4, 5]`

Outcomes never observed: the fixed policy never fell into a hole without slipping, and no episode in any condition reached the 100-step time limit.

### Discussion

**What slipping changed.** Without slipping the fixed policy always follows its planned path and reaches the goal in exactly 6 steps in every episode. With slipping, FrozenLake moves in the chosen direction only with probability 1/3 and in each perpendicular direction with 1/3, so the agent keeps leaving the planned path. The fixed policy was designed from the map as a shortest path and ignores this risk: success dropped from 100% to 0–6%. The random policy fails almost always in both settings.

**Consistency.** Deterministic conditions (not slippery, fixed) are identical across batches. The stochastic conditions vary between batches (0% to 6% success for slippery fixed), which is random noise from the seeds.

**Why one success is insufficient.** The random policy reached the goal 3 times out of 300 episodes. A single success like that is luck, not evidence of a good policy. A policy has to be judged by its success rate over many episodes and several independent batches.

**Why this is not training.** Both policies are fixed before the runs and never change based on the results. Nothing is learned between episodes; we only measure how a given policy performs. Training would update the policy using the experience it collects.

---

## Part C — Value iteration solver

### C1. Comparison with paper

The solver prints V1 for every tile and V2 = 8.000, 10.000 and 5.210 at (1,2), (1,3) and (2,3). These match the paper results in Part A exactly; there were no discrepancies to correct.

### C2. Convergence and policy

Stopping rule: stop when the largest absolute change in a full update is below 0.000001; safeguard 10,000 iterations. Every round uses only the previous round's values (a new dictionary is filled each round). Ties are broken in the order up, right, down, left; no ties occurred.

**Original map:** converged after **12 iterations**, final max change **2.17e-07**.

```
Values:                                Policy:
 4.200 |  8.000 | 10.000 |  G           > > > G
 2.780 |    #   |  5.824 |  H           ^ # ^ H
 1.536 |  2.818 |  4.242 |  2.818       > > ^ <
```

### C3. Extended map

`D` (sand, -2) and `W` (shallow water, -5) were added as two new entries in `floors.py`. `value_iteration` was not changed.

**Extended map:** converged after **11 iterations**, final max change **2.41e-07**.

```
Values:                                Policy:
 4.200 |  8.000 | 10.000 |  G           > > > G
 2.780 |    #   |  5.824 |  H           ^ # ^ H
 1.502 |  2.818 |  4.242 |  2.818       ^ > ^ <
```

### C4. Simulations of the computed policies

Same seed scheme as Part B, 100-step limit. Discounted return `r0 + 0.9*r1 + 0.9^2*r2 + ...`.

| Map | Batch seed | Goals /50 | Holes /50 | Time limits /50 | Mean steps | Mean discounted return |
|---|---|---|---|---|---|---|
| Original | 11 | 42 | 8 | 0 | 4.98 | 0.891 |
| Original | 22 | 46 | 4 | 0 | 5.04 | 1.915 |
| Original | 33 | 48 | 2 | 0 | 5.04 | 2.492 |
| Extended | 11 | 50 | 0 | 0 | 5.00 | 1.502 |
| Extended | 22 | 50 | 0 | 0 | 5.00 | 1.502 |
| Extended | 33 | 50 | 0 | 0 | 5.00 | 1.502 |

**Finite simulations vs infinite-horizon values.** V(S) is an expected value over infinitely many episodes with no step limit. A batch of 50 episodes is a sample, so its mean return scatters around V(S): on the original map V(S) = 1.536, but the batch means are 0.891, 1.915 and 2.492 (batch 11 had 8 holes). Finite batches and the 100-step limit mean the two are related but not identical. On the extended map the policy never touches ice, so every episode is the same and the mean return equals V(S) exactly: -1 - 0.9 - 3(0.81) - 0.729 + 10(0.6561) = 1.502.

### C5. Comparison of the maps

- **Only one action changed: at S.** On the original map S goes right: -1 + 0.9(2.818) = 1.536, versus up -1 + 0.9(2.780) = 1.502. On the extended map, right now enters sand: -2 + 0.9(2.818) = 0.536, so up (1.502) becomes best.
- **Floor costs mattered at the start.** One extra point of cost on sand was enough to switch the route from the ice path to the mud path along the left column.
- **Water changed nothing.** The optimal path never enters W, so its -5 reward is never applied and every value stays the same.
- **Handling ice.** On the original map the policy accepts the ice because the alternative goes through mud (-3) and the two routes are almost equal (1.536 vs 1.502). The 10% chance of slipping right into H is what causes all 14 holes in the original-map simulations. On the extended map the policy avoids ice completely and never falls into a hole.

### Checks (saved in `outputs/part_c_results.txt`)

- Wall: (2,1) moving right stays at (2,1) with reward -1.
- Boundary: (3,1) moving down stays at (3,1) with reward -1.
- Ice: probabilities sum to 1.0 for all four actions.
- Floor rewards: M = -3, D = -2, W = -5.
- No reward after termination: V(G) = V(H) = 0.0.

---

## AI use declaration

- **Claude (Anthropic)** explained MDPs, the Bellman update and value iteration, and checked my Part A paper calculations. I made errors in my first attempt ; Claude explained the corrections and I rewrote the calculations by hand.
- **Code:** Claude wrote `part_b.py`, `floors.py` and `solver.py`. I ran them myself, checked that the solver's V1 and V2 match my paper values, and reviewed what each function does.
