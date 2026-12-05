import csv
import random
from floors import FLOORS, WALL

GAMMA = 0.9
THETA = 0.000001
MAX_ITER = 10000
MAX_STEPS = 100
BATCH_SEEDS = [11, 22, 33]
EPISODES = 50

MAP_A = [".M.G", ".#IH", "S..."]
MAP_EXT = [".M.G", ".#IH", "SD.W"]

# сдвиг (строка, колонка) для каждого действия
ACTIONS = {"U": (-1, 0), "R": (0, 1), "D": (1, 0), "L": (0, -1)}
ARROWS = {"U": "^", "R": ">", "D": "v", "L": "<"}
PERP = {"U": ["L", "R"], "D": ["L", "R"], "L": ["U", "D"], "R": ["U", "D"]}


def cells(grid):
    return [(r, c) for r in range(len(grid)) for c in range(len(grid[0])) if grid[r][c] != WALL]


def is_terminal(grid, cell):
    r, c = cell
    return FLOORS[grid[r][c]]["terminal"]


def move(grid, cell, d):
    r, c = cell
    dr, dc = ACTIONS[d]
    nr, nc = r + dr, c + dc
    # за край или в стену - остаёмся на месте
    if nr < 0 or nr >= len(grid) or nc < 0 or nc >= len(grid[0]) or grid[nr][nc] == WALL:
        return cell
    return (nr, nc)


def transitions(grid, cell, action):
    # список (вероятность, следующая клетка, награда)
    r, c = cell
    if FLOORS[grid[r][c]]["slippery"]:
        dirs = [(0.8, action), (0.1, PERP[action][0]), (0.1, PERP[action][1])]
    else:
        dirs = [(1.0, action)]
    result = []
    for p, d in dirs:
        nxt = move(grid, cell, d)
        reward = FLOORS[grid[nxt[0]][nxt[1]]]["reward"]
        result.append((p, nxt, reward))
    return result


def q_value(grid, V, cell, action):
    # сумма по исходам
    total = 0.0
    for p, nxt, reward in transitions(grid, cell, action):
        total += p * (reward + GAMMA * V[nxt])
    return total


def value_iteration(grid):
    V = {cell: 0.0 for cell in cells(grid)}
    history = []
    delta = 0.0
    for it in range(1, MAX_ITER + 1):
        new_V = dict(V)
        delta = 0.0
        for cell in V:
            if is_terminal(grid, cell):
                continue
            # используем только V прошлого раунда
            best = max(q_value(grid, V, cell, a) for a in ACTIONS)
            delta = max(delta, abs(best - V[cell]))
            new_V[cell] = best
        V = new_V
        history.append(dict(V))
        if delta < THETA:
            return V, it, delta, True, history
    return V, MAX_ITER, delta, False, history


def extract_policy(grid, V):
    policy, ties = {}, {}
    for cell in V:
        if is_terminal(grid, cell):
            continue
        q = {a: q_value(grid, V, cell, a) for a in ACTIONS}
        best = max(q.values())
        tied = [a for a in ACTIONS if abs(q[a] - best) < 1e-9]
        policy[cell] = tied[0]
        ties[cell] = tied
    return policy, ties


def show_values(grid, V):
    lines = []
    for r in range(len(grid)):
        row = []
        for c in range(len(grid[0])):
            t = grid[r][c]
            if t == WALL:
                row.append("    #   ")
            elif is_terminal(grid, (r, c)):
                row.append(f"   {t}=0  ")
            else:
                row.append(f"{V[(r, c)]:8.3f}")
        lines.append(" |".join(row))
    return "\n".join(lines)


def show_policy(grid, policy):
    lines = []
    for r in range(len(grid)):
        row = ""
        for c in range(len(grid[0])):
            t = grid[r][c]
            row += t if t == WALL or is_terminal(grid, (r, c)) else ARROWS[policy[(r, c)]]
            row += " "
        lines.append(row)
    return "\n".join(lines)


def run_checks(grid):
    out = []
    # стена: из (2,1) вправо упираемся в # и остаёмся
    out.append(f"wall: (2,1) R -> {transitions(grid, (1, 0), 'R')}")
    # край: из (3,1) вниз остаёмся
    out.append(f"edge: (3,1) D -> {transitions(grid, (2, 0), 'D')}")
    # лёд: вероятности в сумме 1
    for a in ACTIONS:
        s = sum(p for p, _, _ in transitions(grid, (1, 2), a))
        out.append(f"ice (2,3) {a}: probs sum = {s}")
    # награды полов
    for t in "MDW":
        out.append(f"floor {t}: reward = {FLOORS[t]['reward']}")
    # после конца эпизода наград нет: V терминальных = 0
    V, _, _, _, _ = value_iteration(grid)
    for cell in cells(grid):
        if is_terminal(grid, cell):
            out.append(f"terminal {grid[cell[0]][cell[1]]} at {cell[0]+1},{cell[1]+1}: V = {V[cell]}")
    return "\n".join(out)


def find_start(grid):
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            if grid[r][c] == "S":
                return (r, c)


def simulate(grid, policy, map_name, writer):
    summary = []
    for batch in BATCH_SEEDS:
        goals = holes = limits = 0
        steps_list, returns = [], []
        for i in range(EPISODES):
            seed = 1000 * batch + i
            rng = random.Random(seed)
            cell = find_start(grid)
            steps, total, disc, outcome = 0, 0, 0.0, "time_limit"
            while steps < MAX_STEPS:
                outs = transitions(grid, cell, policy[cell])
                x, acc = rng.random(), 0.0
                for p, nxt, reward in outs:
                    acc += p
                    if x < acc:
                        break
                disc += (GAMMA ** steps) * reward
                total += reward
                steps += 1
                cell = nxt
                if is_terminal(grid, cell):
                    outcome = "goal" if grid[cell[0]][cell[1]] == "G" else "hole"
                    break
            writer.writerow([map_name, batch, seed, steps, total, round(disc, 4), outcome])
            goals += outcome == "goal"
            holes += outcome == "hole"
            limits += outcome == "time_limit"
            steps_list.append(steps)
            returns.append(disc)
        summary.append((batch, goals, holes, limits,
                        sum(steps_list) / EPISODES, sum(returns) / EPISODES))
    return summary


def main():
    f = open("outputs/part_c_episodes.csv", "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["map", "batch_seed", "episode_seed", "steps", "total_reward", "discounted_return", "outcome"])
    for name, grid in [("A", MAP_A), ("EXT", MAP_EXT)]:
        print(f"===== MAP {name} =====")
        print("\n".join(grid))
        V, iters, delta, ok, hist = value_iteration(grid)
        if name == "A":
            print("\nV1:")
            print(show_values(grid, hist[0]))
            print("\nV2 at (1,2), (1,3), (2,3):")
            for cell in [(0, 1), (0, 2), (1, 2)]:
                print(f"  ({cell[0]+1},{cell[1]+1}) = {hist[1][cell]:.3f}")
        status = "converged" if ok else "NOT converged (safeguard reached)"
        print(f"\n{status}: iterations = {iters}, final max change = {delta:.2e}")
        print("\nFinal values:")
        print(show_values(grid, V))
        policy, ties = extract_policy(grid, V)
        print("\nPolicy (ties broken in order U, R, D, L):")
        print(show_policy(grid, policy))
        tied = {f"{c[0]+1},{c[1]+1}": t for c, t in ties.items() if len(t) > 1}
        print(f"Tied cells: {tied if tied else 'none'}")
        print("\nChecks:")
        print(run_checks(grid))
        print("\nSimulation (batch, goals, holes, time limits, mean steps, mean discounted return):")
        for row in simulate(grid, policy, name, writer):
            print(f"  {row[0]}: {row[1]}/50 {row[2]}/50 {row[3]}/50 {row[4]:.2f} {row[5]:.3f}")
        print()
    f.close()


if __name__ == "__main__":
    main()