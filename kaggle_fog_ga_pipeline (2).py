"""
fogsim_core.py
================================================================
Constraint-Aware Multi-Objective GA for Fog Resource Allocation
================================================================

IMPORTANT — METHODOLOGY HONESTY NOTE (read before using in the paper):
This is a PYTHON SIMULATION, not real iFogSim (Java/CloudSim). It uses
the same linear power model (P_idle + (P_max-P_idle)*alpha) and the
same transmission+execution latency model that iFogSim / the fog
scheduling literature commonly use, with parameter ranges typical of
that literature (documented in NODE_PARAMS / TASK_PARAMS below). If
you cannot also produce a real iFogSim run to validate this, the
manuscript's Methodology section must describe this honestly as a
"Python-based discrete simulation with an iFogSim-equivalent linear
power/latency model" -- not as "implemented in iFogSim". Reviewers can
and do check this.

Every run in this file is seeded and every parameter is a named
constant so the paper's "Reproducibility" claims are actually true
this time.
"""

import random
import time
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

# ----------------------------------------------------------------
# 0. REPRODUCIBILITY
# ----------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


# ----------------------------------------------------------------
# 1. SYSTEM MODEL
# ----------------------------------------------------------------
@dataclass
class Node:
    id: int
    mips: float          # CPU capacity, million instructions/sec
    ram: float           # MB
    bw: float            # Mbps
    q_max: int           # max concurrent tasks
    p_idle: float        # Watts, idle power
    p_max: float         # Watts, fully loaded power
    available: bool = True


@dataclass
class Task:
    id: int
    cpu_demand: float    # million instructions required
    ram_demand: float    # MB
    bw_demand: float     # Mbps required
    size: float          # Mb, data to transmit
    deadline: float      # ms, relative to arrival
    arrival: float       # ms, simulation clock at arrival
    deps: List[int] = field(default_factory=list)  # task ids that must finish first


# Parameter ranges: documented explicitly for reproducibility.
# These mirror commonly used iFogSim surveillance-application profiles;
# adjust to match whatever you can cite/justify in the paper.
NODE_PARAMS = dict(
    mips_range=(1000, 4000),
    ram_range=(1024, 8192),
    bw_range=(10, 100),      # Mbps
    q_max_range=(5, 20),
    p_idle_range=(50, 100),  # Watts
    p_max_range=(150, 300),  # Watts
)

TASK_PARAMS = dict(
    cpu_demand_range=(50, 500),     # million instructions
    ram_demand_range=(50, 500),     # MB
    bw_demand_range=(1, 10),        # Mbps
    size_range=(1, 20),             # Mb
    deadline_range=(50, 300),       # ms
    arrival_rate=0.5,               # tasks/ms, Poisson process (lambda)
    dependency_prob=0.15,           # probability a task depends on an earlier one
)


def generate_nodes(m: int, seed: int, params: Dict = NODE_PARAMS) -> List[Node]:
    set_seed(seed)
    nodes = []
    for j in range(m):
        nodes.append(Node(
            id=j,
            mips=np.random.uniform(*params["mips_range"]),
            ram=np.random.uniform(*params["ram_range"]),
            bw=np.random.uniform(*params["bw_range"]),
            q_max=int(np.random.randint(*params["q_max_range"])),
            p_idle=np.random.uniform(*params["p_idle_range"]),
            p_max=np.random.uniform(*params["p_max_range"]),
        ))
    return nodes


def generate_tasks(n: int, seed: int, params: Dict = TASK_PARAMS) -> List[Task]:
    set_seed(seed + 10_000)  # decorrelate from node seed
    tasks = []
    # Poisson process for arrivals
    inter_arrival = np.random.exponential(1.0 / params["arrival_rate"], size=n)
    arrival_times = np.cumsum(inter_arrival)
    for i in range(n):
        deps = []
        if i > 0 and np.random.rand() < params["dependency_prob"]:
            deps = [int(np.random.randint(0, i))]
        tasks.append(Task(
            id=i,
            cpu_demand=np.random.uniform(*params["cpu_demand_range"]),
            ram_demand=np.random.uniform(*params["ram_demand_range"]),
            bw_demand=np.random.uniform(*params["bw_demand_range"]),
            size=np.random.uniform(*params["size_range"]),
            deadline=np.random.uniform(*params["deadline_range"]),
            arrival=arrival_times[i],
            deps=deps,
        ))
    return tasks


# ----------------------------------------------------------------
# 2. FEASIBILITY CHECK + REPAIR OPERATOR  (addresses R3#3)
# ----------------------------------------------------------------
def _node_loads(chromosome: List[int], nodes: List[Node], tasks: List[Task]):
    """Return per-node cumulative cpu/ram/bw load and assigned task id lists."""
    loads = {j: dict(cpu=0.0, ram=0.0, bw=0.0, tids=[]) for j in range(len(nodes))}
    for i, j in enumerate(chromosome):
        if j == -1:
            continue  # already dropped/unallocated
        loads[j]["cpu"] += tasks[i].cpu_demand
        loads[j]["ram"] += tasks[i].ram_demand
        loads[j]["bw"] += tasks[i].bw_demand
        loads[j]["tids"].append(i)
    return loads


def repair(chromosome: List[int], nodes: List[Node], tasks: List[Task]) -> Tuple[List[int], List[int]]:
    """
    Reassign least-urgent excess tasks off overloaded nodes onto nodes with
    residual capacity. Tasks that cannot be placed anywhere are dropped
    (returned separately) -- this is the honest outcome of overload, and the
    drop rate itself becomes a reported robustness metric (helps answer R2#8).
    """
    chromosome = list(chromosome)
    dropped = []
    changed = True
    max_iters = 3 * len(tasks) + 10
    it = 0
    while changed and it < max_iters:
        changed = False
        it += 1
        loads = _node_loads(chromosome, nodes, tasks)
        for j, node in enumerate(nodes):
            over_cpu = loads[j]["cpu"] > node.mips
            over_ram = loads[j]["ram"] > node.ram
            over_bw = loads[j]["bw"] > node.bw
            over_q = len(loads[j]["tids"]) > node.q_max
            if not (over_cpu or over_ram or over_bw or over_q):
                continue
            # order this node's tasks by ascending deadline slack (least urgent first)
            tids = sorted(loads[j]["tids"], key=lambda tid: tasks[tid].deadline)
            tids.reverse()  # largest deadline (least urgent) first
            for tid in tids:
                still_over = (
                    loads[j]["cpu"] > node.mips or loads[j]["ram"] > node.ram or
                    loads[j]["bw"] > node.bw or len(loads[j]["tids"]) > node.q_max
                )
                if not still_over:
                    break
                # try to find another feasible node
                placed = False
                candidates = sorted(
                    range(len(nodes)),
                    key=lambda k: nodes[k].mips - loads[k]["cpu"],
                    reverse=True,
                )
                for k in candidates:
                    if k == j or not nodes[k].available:
                        continue
                    t = tasks[tid]
                    if (loads[k]["cpu"] + t.cpu_demand <= nodes[k].mips and
                            loads[k]["ram"] + t.ram_demand <= nodes[k].ram and
                            loads[k]["bw"] + t.bw_demand <= nodes[k].bw and
                            len(loads[k]["tids"]) + 1 <= nodes[k].q_max):
                        # move task tid from j to k
                        chromosome[tid] = k
                        loads[j]["cpu"] -= t.cpu_demand
                        loads[j]["ram"] -= t.ram_demand
                        loads[j]["bw"] -= t.bw_demand
                        loads[j]["tids"].remove(tid)
                        loads[k]["cpu"] += t.cpu_demand
                        loads[k]["ram"] += t.ram_demand
                        loads[k]["bw"] += t.bw_demand
                        loads[k]["tids"].append(tid)
                        placed = True
                        changed = True
                        break
                if not placed:
                    # no feasible node anywhere: drop the task
                    if tid not in dropped:
                        dropped.append(tid)
                        loads[j]["cpu"] -= tasks[tid].cpu_demand
                        loads[j]["ram"] -= tasks[tid].ram_demand
                        loads[j]["bw"] -= tasks[tid].bw_demand
                        loads[j]["tids"].remove(tid)
                        chromosome[tid] = -1  # -1 marks "unallocated"
                        changed = True
    return chromosome, dropped


# ----------------------------------------------------------------
# 3. METRICS  (derived per §4.3 of the revised Problem Formulation)
# ----------------------------------------------------------------
def compute_latency_per_task(chromosome: List[int], nodes: List[Node], tasks: List[Task]) -> Dict[int, float]:
    lat = {}
    for i, j in enumerate(chromosome):
        if j == -1:
            continue
        node = nodes[j]
        t = tasks[i]
        transmission = t.size / node.bw
        execution = t.cpu_demand / node.mips
        lat[i] = transmission + execution
    return lat


def compute_metrics(chromosome: List[int], nodes: List[Node], tasks: List[Task]) -> Dict[str, float]:
    lat = compute_latency_per_task(chromosome, nodes, tasks)
    n_allocated = len(lat)
    n_total = len(tasks)
    dropped_rate = 1.0 - (n_allocated / n_total) if n_total else 0.0

    L = float(np.mean(list(lat.values()))) if lat else float("inf")

    # utilization: mean fraction of CPU capacity occupied across nodes
    util_fracs = []
    for j, node in enumerate(nodes):
        cpu_used = sum(tasks[i].cpu_demand for i, jj in enumerate(chromosome) if jj == j)
        util_fracs.append(min(cpu_used / node.mips, 1.0) if node.mips > 0 else 0.0)
    U = float(np.mean(util_fracs))

    # energy: static + dynamic term per node over the busy time implied by tasks assigned
    E = 0.0
    for j, node in enumerate(nodes):
        assigned = [i for i, jj in enumerate(chromosome) if jj == j]
        if not assigned:
            continue
        busy_time = sum(tasks[i].cpu_demand / node.mips for i in assigned)  # seconds
        alpha = min(sum(tasks[i].cpu_demand for i in assigned) / (node.mips * max(busy_time, 1e-9)), 1.0)
        E += node.p_idle * busy_time + (node.p_max - node.p_idle) * alpha * busy_time

    return dict(latency=L, utilization=U, energy=E, drop_rate=dropped_rate,
                n_allocated=n_allocated, n_total=n_total)


# ----------------------------------------------------------------
# 4. NORMALIZED FITNESS  (single minimization, §4.4)
# ----------------------------------------------------------------
def population_fitness(chroms: List[List[int]], nodes, tasks, weights=(0.4, 0.3, 0.3)):
    w1, w2, w3 = weights
    raw = [compute_metrics(c, nodes, tasks) for c in chroms]
    Ls = np.array([r["latency"] for r in raw])
    Us = np.array([r["utilization"] for r in raw])
    Es = np.array([r["energy"] for r in raw])

    def norm(x):
        lo, hi = np.min(x), np.max(x)
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

    Ln, Un, En = norm(Ls), norm(Us), norm(Es)
    F = w1 * Ln + w2 * (1 - Un) + w3 * En
    return F, raw


# ----------------------------------------------------------------
# 5. GA OPERATORS
# ----------------------------------------------------------------
def init_population(pop_size: int, n_tasks: int, m_nodes: int) -> List[List[int]]:
    return [[random.randint(0, m_nodes - 1) for _ in range(n_tasks)] for _ in range(pop_size)]


def roulette_select(pop: List[List[int]], fitness: np.ndarray, k: int) -> List[List[int]]:
    # lower fitness = better -> convert to selection weight
    inv = 1.0 / (fitness - fitness.min() + 1e-6)
    probs = inv / inv.sum()
    idx = np.random.choice(len(pop), size=k, p=probs)
    return [pop[i] for i in idx]


def crossover(p1: List[int], p2: List[int], pc: float) -> Tuple[List[int], List[int]]:
    if random.random() > pc or len(p1) < 2:
        return list(p1), list(p2)
    k = random.randint(1, len(p1) - 1)
    return p1[:k] + p2[k:], p2[:k] + p1[k:]


def mutate(c: List[int], pm: float, m_nodes: int) -> List[int]:
    c = list(c)
    for i in range(len(c)):
        if random.random() < pm:
            c[i] = random.randint(0, m_nodes - 1)
    return c


# ----------------------------------------------------------------
# 6. CONSTRAINT-AWARE GA MAIN LOOP  (addresses R1#2: seed, stopping, timing)
# ----------------------------------------------------------------
def run_ga(nodes, tasks, weights=(0.4, 0.3, 0.3), pop_size=50, generations=100,
           pc=0.8, pm=0.1, elitism_rate=0.05, patience=15, seed=0):
    set_seed(seed)
    t0 = time.perf_counter()
    m_nodes = len(nodes)
    n_tasks = len(tasks)
    n_elite = max(1, int(elitism_rate * pop_size))

    pop = init_population(pop_size, n_tasks, m_nodes)
    pop = [repair(c, nodes, tasks)[0] for c in pop]

    best_hist, avg_hist, drop_hist = [], [], []
    best_overall, best_fit_overall = None, np.inf
    no_improve = 0

    for gen in range(generations):
        F, raw = population_fitness(pop, nodes, tasks, weights)
        gen_best_idx = int(np.argmin(F))
        gen_best_fit = F[gen_best_idx]
        best_hist.append(gen_best_fit)
        avg_hist.append(float(np.mean(F)))
        drop_hist.append(float(np.mean([r["drop_rate"] for r in raw])))

        if gen_best_fit < best_fit_overall - 1e-9:
            best_fit_overall = gen_best_fit
            best_overall = pop[gen_best_idx]
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break  # explicit convergence stopping criterion

        elite_idx = np.argsort(F)[:n_elite]
        elites = [pop[i] for i in elite_idx]

        parents = roulette_select(pop, F, pop_size - n_elite)
        offspring = []
        for i in range(0, len(parents) - 1, 2):
            c1, c2 = crossover(parents[i], parents[i + 1], pc)
            c1 = mutate(c1, pm, m_nodes)
            c2 = mutate(c2, pm, m_nodes)
            c1, _ = repair(c1, nodes, tasks)
            c2, _ = repair(c2, nodes, tasks)
            offspring.extend([c1, c2])
        offspring = offspring[:pop_size - n_elite]
        while len(offspring) < pop_size - n_elite:
            extra = mutate(random.choice(parents), pm, m_nodes)
            extra, _ = repair(extra, nodes, tasks)
            offspring.append(extra)

        pop = elites + offspring

    exec_time = time.perf_counter() - t0
    final_metrics = compute_metrics(best_overall, nodes, tasks)
    return dict(
        best_chromosome=best_overall,
        best_fitness=best_fit_overall,
        metrics=final_metrics,
        best_history=best_hist,
        avg_history=avg_hist,
        drop_history=drop_hist,
        generations_run=len(best_hist),
        exec_time_sec=exec_time,
        seed=seed,
    )


# ----------------------------------------------------------------
# 7. BASELINES
# ----------------------------------------------------------------
def round_robin(nodes, tasks):
    t0 = time.perf_counter()
    m = len(nodes)
    chrom = [i % m for i in range(len(tasks))]
    chrom, _ = repair(chrom, nodes, tasks)
    exec_time = time.perf_counter() - t0
    return dict(best_chromosome=chrom, metrics=compute_metrics(chrom, nodes, tasks), exec_time_sec=exec_time)


def random_allocation(nodes, tasks, seed=0):
    set_seed(seed)
    t0 = time.perf_counter()
    m = len(nodes)
    chrom = [random.randint(0, m - 1) for _ in range(len(tasks))]
    chrom, _ = repair(chrom, nodes, tasks)
    exec_time = time.perf_counter() - t0
    return dict(best_chromosome=chrom, metrics=compute_metrics(chrom, nodes, tasks), exec_time_sec=exec_time)


"""
fogsim_experiments.py
================================================================
NSGA-II baseline, experiment runner, weight-sensitivity ablation,
scalability sweep, and full statistical analysis suite.

Import fogsim_core first (same directory / same Kaggle cell block).
================================================================
"""

import time
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations


# ----------------------------------------------------------------
# 8. NSGA-II  (same encoding + repair, addresses R3#7: matched params)
# ----------------------------------------------------------------
def _objectives(chrom, nodes, tasks):
    m = compute_metrics(chrom, nodes, tasks)
    # 3 objectives, all "smaller is better": latency, 1-utilization, energy
    return np.array([m["latency"], 1 - m["utilization"], m["energy"]])


def _dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def _fast_non_dominated_sort(objs):
    n = len(objs)
    S = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(objs[p], objs[q]):
                S[p].append(q)
            elif _dominates(objs[q], objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def _crowding_distance(objs, front):
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            dist[i] = np.inf
        return dist
    n_obj = objs.shape[1]
    for m in range(n_obj):
        vals = sorted(front, key=lambda i: objs[i, m])
        dist[vals[0]] = dist[vals[-1]] = np.inf
        vmin, vmax = objs[vals[0], m], objs[vals[-1], m]
        if vmax == vmin:
            continue
        for k in range(1, len(vals) - 1):
            dist[vals[k]] += (objs[vals[k + 1], m] - objs[vals[k - 1], m]) / (vmax - vmin)
    return dist


def run_nsga2(nodes, tasks, pop_size=50, generations=100, pc=0.8, pm=0.1, seed=0,
              weights_for_selection=(0.4, 0.3, 0.3), patience=15):
    """
    Same pop_size/generations/pc/pm as the GA for a fair, parameter-matched
    comparison (R3#7). Also now uses the SAME patience-based stopping rule as
    the GA (stop if the best weighted-compromise solution hasn't improved in
    `patience` generations) -- this makes the stopping criterion matched too,
    which R3#7 explicitly asked for, and stops NSGA-II from always burning all
    100 generations even after it has converged (previously ~50x slower than
    GA per run for no accuracy benefit).
    """
    set_seed(seed + 55_555)
    t0 = time.perf_counter()
    m_nodes, n_tasks = len(nodes), len(tasks)

    pop = init_population(pop_size, n_tasks, m_nodes)
    pop = [repair(c, nodes, tasks)[0] for c in pop]

    best_compromise = np.inf
    no_improve = 0
    gens_run = 0

    for gen in range(generations):
        gens_run = gen + 1
        # matched stopping criterion: track best weighted-sum compromise, same as GA
        F_check, _ = population_fitness(pop, nodes, tasks, weights_for_selection)
        cur_best = float(np.min(F_check))
        if cur_best < best_compromise - 1e-9:
            best_compromise = cur_best
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

        objs = np.array([_objectives(c, nodes, tasks) for c in pop])
        fronts = _fast_non_dominated_sort(objs)

        # tournament selection based on (front rank, crowding distance)
        rank = {}
        crowd = {}
        for f_idx, front in enumerate(fronts):
            cd = _crowding_distance(objs, front)
            for i in front:
                rank[i] = f_idx
                crowd[i] = cd[i]

        def better(i, j):
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if crowd[i] > crowd[j] else j

        offspring = []
        while len(offspring) < pop_size:
            i1, i2 = np.random.randint(0, pop_size, 2)
            p1 = pop[better(i1, i2)]
            i3, i4 = np.random.randint(0, pop_size, 2)
            p2 = pop[better(i3, i4)]
            if np.random.rand() < pc and n_tasks > 1:
                k = np.random.randint(1, n_tasks)
                c1, c2 = p1[:k] + p2[k:], p2[:k] + p1[k:]
            else:
                c1, c2 = list(p1), list(p2)
            c1 = mutate(c1, pm, m_nodes)
            c2 = mutate(c2, pm, m_nodes)
            c1, _ = repair(c1, nodes, tasks)
            c2, _ = repair(c2, nodes, tasks)
            offspring.extend([c1, c2])
        offspring = offspring[:pop_size]

        combined = pop + offspring
        combined_objs = np.array([_objectives(c, nodes, tasks) for c in combined])
        fronts = _fast_non_dominated_sort(combined_objs)

        new_pop = []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                new_pop.extend([combined[i] for i in front])
            else:
                cd = _crowding_distance(combined_objs, front)
                ordered = sorted(front, key=lambda i: cd[i], reverse=True)
                new_pop.extend([combined[i] for i in ordered[:pop_size - len(new_pop)]])
                break
        pop = new_pop

    exec_time = time.perf_counter() - t0
    F, raw = population_fitness(pop, nodes, tasks, weights_for_selection)
    best_idx = int(np.argmin(F))
    return dict(best_chromosome=pop[best_idx], metrics=compute_metrics(pop[best_idx], nodes, tasks),
                exec_time_sec=exec_time, generations_run=gens_run)


def run_pso(nodes, tasks, n_particles=50, generations=100, w_inertia=0.7, c1=1.5, c2=1.5,
            weights_for_selection=(0.4, 0.3, 0.3), patience=15, seed=0):
    """
    Discrete PSO for the same task->node assignment problem, using the standard
    Smallest-Position-Value (SPV) encoding: each particle holds a continuous
    position vector in [0, m_nodes) per task; positions are rounded to the
    nearest node index for fitness evaluation and repair. Same repair operator,
    same normalized weighted-sum fitness, and the same patience-based stopping
    rule as the GA/NSGA-II, for a fair parameter-matched comparison (R2#7, R3#7).
    """
    set_seed(seed + 77_777)
    t0 = time.perf_counter()
    m_nodes, n_tasks = len(nodes), len(tasks)

    pos = np.random.uniform(0, m_nodes, size=(n_particles, n_tasks))
    vel = np.random.uniform(-1, 1, size=(n_particles, n_tasks))

    def decode(p):
        c = np.clip(np.round(p), 0, m_nodes - 1).astype(int).tolist()
        c, _ = repair(c, nodes, tasks)
        return c

    chroms = [decode(pos[i]) for i in range(n_particles)]
    F, _ = population_fitness(chroms, nodes, tasks, weights_for_selection)
    pbest_pos = pos.copy()
    pbest_fit = F.copy()
    gbest_idx = int(np.argmin(F))
    gbest_pos = pos[gbest_idx].copy()
    gbest_fit = F[gbest_idx]
    gbest_chrom = chroms[gbest_idx]

    no_improve = 0
    gens_run = 0
    for gen in range(generations):
        gens_run = gen + 1
        r1 = np.random.rand(n_particles, n_tasks)
        r2 = np.random.rand(n_particles, n_tasks)
        vel = (w_inertia * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos))
        pos = np.clip(pos + vel, 0, m_nodes - 1e-6)

        chroms = [decode(pos[i]) for i in range(n_particles)]
        F, _ = population_fitness(chroms, nodes, tasks, weights_for_selection)

        improved = F < pbest_fit
        pbest_fit = np.where(improved, F, pbest_fit)
        pbest_pos = np.where(improved[:, None], pos, pbest_pos)

        cur_best_idx = int(np.argmin(F))
        if F[cur_best_idx] < gbest_fit - 1e-9:
            gbest_fit = F[cur_best_idx]
            gbest_pos = pos[cur_best_idx].copy()
            gbest_chrom = chroms[cur_best_idx]
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    exec_time = time.perf_counter() - t0
    return dict(best_chromosome=gbest_chrom, metrics=compute_metrics(gbest_chrom, nodes, tasks),
                exec_time_sec=exec_time, generations_run=gens_run)


# ----------------------------------------------------------------
# 9. EXPERIMENT RUNNER  (multiple seeded runs per method, per scale)
# ----------------------------------------------------------------
GA_PARAMS = dict(pop_size=50, generations=100, pc=0.8, pm=0.1, elitism_rate=0.05, patience=15)
NSGA2_PARAMS = dict(pop_size=50, generations=100, pc=0.8, pm=0.1, patience=15)  # matched to GA_PARAMS per R3#7
PSO_PARAMS = dict(n_particles=50, generations=100, w_inertia=0.7, c1=1.5, c2=1.5, patience=15)  # matched pop/gen/patience


def run_single_config(n_tasks, m_nodes, n_runs=30, weights=(0.4, 0.3, 0.3), base_seed=1000):
    rows = []
    for run in range(n_runs):
        seed = base_seed + run
        nodes = generate_nodes(m_nodes, seed=seed)
        tasks = generate_tasks(n_tasks, seed=seed)

        ga = run_ga(nodes, tasks, weights=weights, seed=seed, **GA_PARAMS)
        rr = round_robin(nodes, tasks)
        rnd = random_allocation(nodes, tasks, seed=seed)
        ns = run_nsga2(nodes, tasks, seed=seed, weights_for_selection=weights, **NSGA2_PARAMS)
        pso = run_pso(nodes, tasks, seed=seed, weights_for_selection=weights, **PSO_PARAMS)

        for method, res in [("GA", ga), ("RoundRobin", rr), ("Random", rnd), ("NSGA-II", ns), ("PSO", pso)]:
            rows.append(dict(
                method=method, n_tasks=n_tasks, m_nodes=m_nodes, run=run, seed=seed,
                latency=res["metrics"]["latency"], utilization=res["metrics"]["utilization"],
                energy=res["metrics"]["energy"], drop_rate=res["metrics"]["drop_rate"],
                exec_time_sec=res["exec_time_sec"],
                generations_run=res.get("generations_run", np.nan),
                w1=weights[0], w2=weights[1], w3=weights[2],
            ))
        print(f"    run {run+1}/{n_runs} done (n_tasks={n_tasks}, m_nodes={m_nodes})", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------
# 10. WEIGHT-SENSITIVITY ABLATION  (addresses R3#4)
# ----------------------------------------------------------------
WEIGHT_GRID = [
    (0.4, 0.3, 0.3),  # original manuscript default
    (0.6, 0.2, 0.2),
    (0.2, 0.6, 0.2),
    (0.2, 0.2, 0.6),
    (1/3, 1/3, 1/3),
]


def run_weight_ablation(n_tasks=50, m_nodes=10, n_runs=30, base_seed=2000, checkpoint_path=None):
    frames = []
    for wi, w in enumerate(WEIGHT_GRID):
        print(f"  weight combo {wi+1}/{len(WEIGHT_GRID)}: {w}", flush=True)
        df = run_single_config(n_tasks, m_nodes, n_runs=n_runs, weights=w, base_seed=base_seed)
        frames.append(df[df.method == "GA"])
        if checkpoint_path:
            pd.concat(frames, ignore_index=True).to_csv(checkpoint_path, index=False)
            print(f"    checkpoint saved -> {checkpoint_path}", flush=True)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------
# 11. SCALABILITY SWEEP  (addresses R2#9 / R3#5)
# ----------------------------------------------------------------
SCALE_GRID = [
    (50, 10), (100, 20), (250, 50), (500, 100),
]
# NOTE: ratio held constant at 5 tasks/node (matching the original 50/10 baseline).
# The previous grid -- (50,10),(100,15),(250,25),(500,50) -- let the tasks-per-node
# ratio drift from 5:1 up to 10:1, which structurally overloads the system at scale
# regardless of scheduler quality (confirmed empirically: GA/NSGA-II/RoundRobin/Random
# all showed nearly identical drop rates at the larger scales). Holding the ratio
# constant isolates what scalability testing should actually measure: whether solution
# quality and computation time hold up as problem size grows, not whether the testbed
# is adequately provisioned.


def run_scalability_sweep(n_runs=30, base_seed=3000, checkpoint_path=None):
    frames = []
    for si, (n_tasks, m_nodes) in enumerate(SCALE_GRID):
        print(f"  scale {si+1}/{len(SCALE_GRID)}: n_tasks={n_tasks}, m_nodes={m_nodes}", flush=True)
        frames.append(run_single_config(n_tasks, m_nodes, n_runs=n_runs, base_seed=base_seed))
        if checkpoint_path:
            pd.concat(frames, ignore_index=True).to_csv(checkpoint_path, index=False)
            print(f"    checkpoint saved -> {checkpoint_path}", flush=True)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------
# 12. STATISTICAL ANALYSIS SUITE  (addresses R2#8, R3#9)
# ----------------------------------------------------------------
def scalability_statistical_report(scale_df: pd.DataFrame, metrics=("latency", "utilization", "energy")):
    """
    Runs full_statistical_report separately within each (n_tasks, m_nodes) scale,
    so claims like "GA's energy advantage holds at every scale" are backed by
    per-scale significance tests rather than just eyeballing means across scales.
    """
    all_rows = []
    for (n_tasks, m_nodes), sub in scale_df.groupby(["n_tasks", "m_nodes"]):
        for metric in metrics:
            rep = full_statistical_report(sub, metric)
            rep["pairwise"]["metric"] = metric
            rep["pairwise"]["n_tasks"] = n_tasks
            rep["pairwise"]["m_nodes"] = m_nodes
            all_rows.append(rep["pairwise"])
    return pd.concat(all_rows, ignore_index=True)


def cohens_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    pooled_std = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / pooled_std if pooled_std > 0 else np.nan


def normality_check(x):
    stat, p = stats.shapiro(x)
    return dict(shapiro_stat=stat, shapiro_p=p, normal=p > 0.05)


def full_statistical_report(df: pd.DataFrame, metric: str, methods=("GA", "RoundRobin", "Random", "NSGA-II", "PSO")):
    """
    Produces: per-method normality check, one-way ANOVA (or Kruskal-Wallis if
    normality fails), pairwise t-tests (or Mann-Whitney) with Bonferroni-Holm
    correction, effect sizes, and 95% CIs. Addresses R3#9 in full.
    """
    groups = {m: df[df.method == m][metric].values for m in methods}

    normality = {m: normality_check(v) for m, v in groups.items()}
    all_normal = all(n["normal"] for n in normality.values())

    if all_normal:
        omni_stat, omni_p = stats.f_oneway(*groups.values())
        omni_test = "one-way ANOVA"
    else:
        omni_stat, omni_p = stats.kruskal(*groups.values())
        omni_test = "Kruskal-Wallis (normality failed for >=1 group)"

    pair_rows = []
    pairs = list(combinations(methods, 2))
    raw_p = []
    for m1, m2 in pairs:
        a, b = groups[m1], groups[m2]
        if all_normal:
            tstat, p = stats.ttest_ind(a, b, equal_var=False)  # Welch's t-test
            test_name = "Welch t-test"
        else:
            tstat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            test_name = "Mann-Whitney U"
        d = cohens_d(a, b)
        ci_low, ci_high = stats.t.interval(0.95, len(a) - 1, loc=a.mean(), scale=stats.sem(a))
        raw_p.append(p)
        pair_rows.append(dict(pair=f"{m1} vs {m2}", test=test_name, statistic=tstat, p_raw=p,
                               cohens_d=d, ci95_low_method1=ci_low, ci95_high_method1=ci_high))

    # Holm-Bonferroni correction
    order = np.argsort(raw_p)
    m = len(raw_p)
    corrected = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = raw_p[idx] * (m - rank)
        adj = max(adj, prev)
        corrected[idx] = min(adj, 1.0)
        prev = corrected[idx]
    for row, p_adj in zip(pair_rows, corrected):
        row["p_holm_corrected"] = p_adj
        row["significant_at_0.05"] = p_adj < 0.05

    return dict(
        metric=metric,
        normality=normality,
        omnibus_test=omni_test,
        omnibus_statistic=omni_stat,
        omnibus_p=omni_p,
        pairwise=pd.DataFrame(pair_rows),
        descriptive=df.groupby("method")[metric].agg(["mean", "std", "count"]).to_dict(orient="index"),
    )

# ================================================================
# 13. MAIN DRIVER — run everything, save every result to CSV
#     Each step is wrapped so a later failure/timeout can never erase
#     an earlier step's saved results, and each step checkpoints its
#     own partial progress (fixes the "silent death after Step 2/3"
#     failure mode from the first run).
# ================================================================
if __name__ == "__main__":
    import os
    import sys
    import traceback
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT = "results"
    os.makedirs(OUT, exist_ok=True)

    N_RUNS = 30          # independent seeded runs per method/config -- report this n in the paper
    MAIN_TASKS, MAIN_NODES = 50, 10   # matches original manuscript scale, for direct comparison

    def step(name, fn):
        print("\n" + "=" * 70, flush=True)
        print(name, flush=True)
        print("=" * 70, flush=True)
        try:
            fn()
            print(f"[OK] {name}", flush=True)
        except Exception:
            print(f"[FAILED] {name} -- see traceback below. Earlier steps' CSVs are unaffected.",
                  flush=True)
            traceback.print_exc(file=sys.stdout)

    main_df_holder = {}

    def step1():
        main_df = run_single_config(MAIN_TASKS, MAIN_NODES, n_runs=N_RUNS, base_seed=1000)
        main_df.to_csv(f"{OUT}/main_comparison_raw.csv", index=False)
        main_df_holder["df"] = main_df
        print(main_df.groupby("method")[["latency", "utilization", "energy", "drop_rate", "exec_time_sec"]]
              .agg(["mean", "std"]))

    step("STEP 1/5: Main comparison (GA vs RoundRobin vs Random vs NSGA-II)", step1)

    def step2():
        main_df = main_df_holder["df"]
        stat_rows = []
        for metric in ["latency", "utilization", "energy"]:
            rep = full_statistical_report(main_df, metric)
            rep["pairwise"]["metric"] = metric
            stat_rows.append(rep["pairwise"])
            print(f"\n-- {metric} -- omnibus: {rep['omnibus_test']}, p={rep['omnibus_p']:.4g}")
            print(rep["pairwise"][["pair", "test", "p_raw", "p_holm_corrected", "significant_at_0.05", "cohens_d"]])
        pd.concat(stat_rows, ignore_index=True).to_csv(f"{OUT}/statistical_tests.csv", index=False)

    step("STEP 2/5: Statistical tests on main comparison", step2)

    def step3():
        ablation_df = run_weight_ablation(
            n_tasks=MAIN_TASKS, m_nodes=MAIN_NODES, n_runs=N_RUNS, base_seed=2000,
            checkpoint_path=f"{OUT}/weight_ablation_raw.csv",
        )
        print(ablation_df.groupby(["w1", "w2", "w3"])[["latency", "utilization", "energy"]].agg(["mean", "std"]))

    step("STEP 3/5: Weight-sensitivity ablation (R3#4) -- checkpoints after each weight combo", step3)

    def step4():
        scale_df = run_scalability_sweep(
            n_runs=N_RUNS, base_seed=3000, checkpoint_path=f"{OUT}/scalability_sweep_raw.csv",
        )
        print(scale_df.groupby(["method", "n_tasks", "m_nodes"])
              [["latency", "utilization", "energy", "drop_rate", "exec_time_sec"]].mean())
        print("\nRunning per-scale statistical tests (this is what makes scalability claims defensible)...")
        scale_stats = scalability_statistical_report(scale_df)
        scale_stats.to_csv(f"{OUT}/scalability_statistical_tests.csv", index=False)
        sig_summary = scale_stats[scale_stats["significant_at_0.05"] == True].groupby(  # noqa: E712
            ["metric", "n_tasks", "m_nodes"])["pair"].apply(list)
        print("\nSignificant (Holm-corrected) pairwise differences by scale:")
        print(sig_summary)

    step("STEP 4/5: Scalability sweep (R2#9 / R3#5) -- checkpoints after each scale, now with per-scale stats", step4)

    def step5():
        nodes = generate_nodes(MAIN_NODES, seed=9999)
        tasks = generate_tasks(MAIN_TASKS, seed=9999)
        single_ga = run_ga(nodes, tasks, seed=9999, **GA_PARAMS)
        plt.figure(figsize=(6, 4))
        plt.plot(single_ga["best_history"], label="Best fitness")
        plt.plot(single_ga["avg_history"], label="Average fitness", alpha=0.6)
        plt.xlabel("Generation")
        plt.ylabel("Fitness (lower = better)")
        plt.title("GA Convergence (single representative run)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{OUT}/convergence_plot.png", dpi=150)
        plt.close()

        if "df" in main_df_holder:
            overhead = main_df_holder["df"].groupby("method")[["exec_time_sec", "generations_run"]].agg(["mean", "std"])
            overhead.to_csv(f"{OUT}/execution_overhead.csv")
            print(overhead)

    step("STEP 5/5: Convergence plot + overhead table", step5)

    print(f"\nAll raw results saved under ./{OUT}/ (whatever completed, even if a later step failed).")
    print("These CSVs are what should back every number you put in the manuscript.")
    print("Do not hand-type numbers into tables; pull them directly from these files.")
