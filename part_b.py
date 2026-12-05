import csv
import random
import gymnasium as gym

MAX_STEPS = 100
BATCH_SEEDS = [11, 22, 33]
EPISODES = 50

LEFT, DOWN, RIGHT, UP = 0, 1, 2, 3

HOLES = {5, 7, 11, 12}
GOAL = 15

FIXED_POLICY = {
    0: DOWN, 1: LEFT, 2: DOWN, 3: LEFT,
    4: DOWN, 6: DOWN,
    8: RIGHT, 9: RIGHT, 10: DOWN,
    13: RIGHT, 14: RIGHT,
}


def run_episode(env, policy_name, episode_seed, rng, render_env=None):
    # один эпизод: reset с seed, шаги до terminated/truncated или 100 шагов
    state, _ = env.reset(seed=episode_seed)
    total, steps = 0.0, 0
    trace = [state]
    terminated = truncated = False
    while steps < MAX_STEPS:
        if policy_name == "random":
            action = rng.randrange(4)
        else:
            action = FIXED_POLICY[state]
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        steps += 1
        trace.append(state)
        if terminated or truncated:
            break
    if terminated and state == GOAL:
        outcome = "goal"
    elif terminated and state in HOLES:
        outcome = "hole"
    else:
        outcome = "time_limit"
    return steps, total, outcome, trace


def save_text_render():
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False, render_mode="ansi")
    state, _ = env.reset(seed=11000)
    frames = [env.render()]
    while state not in HOLES and state != GOAL:
        state, _, term, trunc, _ = env.step(FIXED_POLICY[state])
        frames.append(env.render())
        if term or trunc:
            break
    env.close()
    with open("outputs/part_b_render.txt", "w") as f:
        f.write("\n".join(frames))


def main():
    save_text_render()
    rows, summary, traces = [], [], {}
    for slippery in [False, True]:
        env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=slippery)
        for policy_name in ["random", "fixed"]:
            condition = f"slippery={slippery}_{policy_name}"
            for batch in BATCH_SEEDS:
                # генератор случайных действий тоже с seed
                rng = random.Random(batch)
                goals = holes = limits = 0
                steps_sum = 0
                for i in range(EPISODES):
                    ep_seed = 1000 * batch + i
                    steps, total, outcome, trace = run_episode(env, policy_name, ep_seed, rng)
                    rows.append([condition, batch, ep_seed, policy_name, steps, total, outcome])
                    goals += outcome == "goal"
                    holes += outcome == "hole"
                    limits += outcome == "time_limit"
                    steps_sum += steps
                    # сохраняем первый успешный и первый неудачный трейс
                    key = (condition, outcome)
                    if key not in traces:
                        traces[key] = trace
                summary.append([slippery, policy_name, batch, goals, holes, limits,
                                round(100 * goals / EPISODES, 1), round(steps_sum / EPISODES, 2)])
        env.close()

    with open("outputs/part_b_episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "batch_seed", "episode_seed", "policy", "steps", "total_reward", "outcome"])
        w.writerows(rows)

    with open("outputs/part_b_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slippery", "policy", "batch_seed", "goals", "holes", "time_limits", "success_pct", "mean_steps"])
        w.writerows(summary)

    print("Slippery | Policy | Batch | Goals | Holes | Time limits | Success % | Mean steps")
    for s in summary:
        print(f"{s[0]!s:8} | {s[1]:6} | {s[2]:5} | {s[3]:2}/50 | {s[4]:2}/50 | {s[5]:2}/50 | {s[6]:5} | {s[7]}")

    print("\nTraces (states visited):")
    for (cond, outcome), tr in sorted(traces.items()):
        print(f"  {cond} {outcome}: {tr[:30]}{' ...' if len(tr) > 30 else ''}")


if __name__ == "__main__":
    main()