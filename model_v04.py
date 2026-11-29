"""Recovery Evidence Lab v0.4 -- synthetic research prototype.

What changed relative to v0.3 (see REPORT_v04.md):
  * No global "recovery cohort". Compatibility is a set of PAIRWISE constraints
    on dependency edges and on small "transaction groups" (max epoch skew).
  * The claim is a posterior P(system recoverable | all selected tests pass),
    computed exactly (closed form over shared common causes), not coverage.
  * The budget is binding (fractions of the cheapest full-cover cost).
  * Ground truth contains a hidden failure mode: violating a pairwise
    constraint causes an integration failure with probability pI that no test
    detects. The "true" posterior is therefore exact too:
        true_post = model_post * (1 - pI) ** n_violations
    so false-claim risk is MEASURED against a world the selectors do not
    define, instead of being implied by the constraint the selector enforces.
  * Selectors: naive (ignores skew), global_epoch (the v0.3 rule), hard
    (pairwise constraints), soft (penalises violations; knows pI), and an
    exhaustive oracle for small instances.

All numbers are synthetic. pI is an assumption, not an estimate.
"""
from __future__ import annotations

import itertools
import json
import random
import statistics
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Item:
    id: str
    comp: int
    epoch: int
    cost: float
    sens: float   # P(test fails | component failed)
    fa: float     # P(test fails | component ok)  (false alarm)


@dataclass
class Instance:
    n: int
    epochs: int
    deps: List[Tuple[int, ...]]
    skew: Dict[Tuple[int, int], int]          # (a, b), a < b -> max epoch skew
    items: List[List[Item]]
    p_local: List[float]
    causes: List[Tuple[float, frozenset]]     # (prior, affected components)
    min_cover_cost: float
    neighbors: List[List[Tuple[int, int]]] = field(default_factory=list)
    static: Optional["Belief"] = None


def check_dag(deps: List[Tuple[int, ...]]) -> List[int]:
    """Dependency-first order; rejects missing dependencies and cycles."""
    n = len(deps)
    for i, d in enumerate(deps):
        for j in d:
            if not 0 <= j < n:
                raise ValueError(f"missing dependency {j} for c{i}")
    indeg = [len(set(d)) for d in deps]
    users: List[List[int]] = [[] for _ in range(n)]
    for i, d in enumerate(deps):
        for j in set(d):
            users[j].append(i)
    order = [i for i in range(n) if indeg[i] == 0]
    k = 0
    while k < len(order):
        v = order[k]
        k += 1
        for u in users[v]:
            indeg[u] -= 1
            if indeg[u] == 0:
                order.append(u)
    if len(order) != n:
        raise ValueError("dependency cycle")
    return order


class Belief:
    """Exact posterior over 'system recoverable' given that all selected tests pass.

    Latent state: K binary common causes (each makes every affected component
    fail) plus independent local component failures. Given the state, tests
    are conditionally independent. Marginalising over components analytically
    leaves a sum over 2^K cause configurations.
    """

    def __init__(self, inst: Instance):
        self.inst = inst
        n, K = inst.n, len(inst.causes)
        self.Z = 1 << K
        self.pz = []
        for z in range(self.Z):
            p = 1.0
            for k, (pk, _) in enumerate(inst.causes):
                p *= pk if (z >> k) & 1 else 1.0 - pk
            self.pz.append(p)
        self.q = [[0.0] * self.Z for _ in range(n)]   # P(component c failed | z)
        for c in range(n):
            for z in range(self.Z):
                hit = any((z >> k) & 1 and c in inst.causes[k][1] for k in range(K))
                self.q[c][z] = 1.0 if hit else inst.p_local[c]
        self.okbase_sum = 0.0                          # sum_z P(z) prod_c (1 - q_c(z))
        for z in range(self.Z):
            t = self.pz[z]
            for c in range(n):
                t *= 1.0 - self.q[c][z]
            self.okbase_sum += t
        # incremental state (all-pass likelihood terms)
        self.T = [1.0] * self.Z
        self.Aprod = 1.0
        self.A = [1.0] * n
        self.B = [1.0] * n

    # -- stateless, from scratch ------------------------------------------------
    def posterior_of(self, chosen: Dict[int, Item]) -> float:
        den = 0.0
        for z in range(self.Z):
            t = self.pz[z]
            for c, it in chosen.items():
                qz = self.q[c][z]
                t *= (1.0 - qz) * (1.0 - it.fa) + qz * (1.0 - it.sens)
            den += t
        aprod = 1.0
        for it in chosen.values():
            aprod *= 1.0 - it.fa
        return self.okbase_sum * aprod / den

    # -- incremental (one evidence item per component) --------------------------
    def post(self) -> float:
        den = sum(self.pz[z] * self.T[z] for z in range(self.Z))
        return self.okbase_sum * self.Aprod / den

    def peek(self, c: int, it: Item) -> float:
        a2, b2 = 1.0 - it.fa, 1.0 - it.sens
        a0, b0 = self.A[c], self.B[c]
        qc = self.q[c]
        den = 0.0
        for z in range(self.Z):
            q = qc[z]
            den += self.pz[z] * self.T[z] * ((1 - q) * a2 + q * b2) / ((1 - q) * a0 + q * b0)
        return self.okbase_sum * self.Aprod * a2 / a0 / den

    def apply(self, c: int, it: Item) -> None:
        a2, b2 = 1.0 - it.fa, 1.0 - it.sens
        a0, b0 = self.A[c], self.B[c]
        qc = self.q[c]
        for z in range(self.Z):
            q = qc[z]
            self.T[z] *= ((1 - q) * a2 + q * b2) / ((1 - q) * a0 + q * b0)
        self.Aprod *= a2 / a0
        self.A[c], self.B[c] = a2, b2


def generate(seed: int, n: int, E: int = 4) -> Instance:
    rng = random.Random(seed)
    deps: List[Tuple[int, ...]] = []
    skew: Dict[Tuple[int, int], int] = {}
    for i in range(n):
        d: Tuple[int, ...] = ()
        if i > 0 and rng.random() < 0.8:                  # partial dependency graph
            k = min(i, rng.choice((1, 1, 2)))
            d = tuple(sorted(rng.sample(range(i), k)))
        deps.append(d)
        for j in d:                                       # heterogeneous per-edge skew
            skew[(j, i)] = 0 if rng.random() < 0.3 else 1
    if n >= 6:                                            # transaction groups: same epoch
        for _ in range(n // 10):
            for a, b in itertools.combinations(sorted(rng.sample(range(n), 3)), 2):
                skew[(a, b)] = 0
    check_dag(deps)
    p_local = [0.2 / n * rng.uniform(0.5, 1.5) for _ in range(n)]

    def pick(frac: float) -> frozenset:
        return frozenset(rng.sample(range(n), max(1, round(frac * n))))

    causes = [(0.04, pick(0.10)), (0.05, pick(0.30)), (0.04, pick(0.30))]
    items = [[Item(f"c{c}e{e}", c, e, round(rng.uniform(0.5, 2.0), 3),
                   round(rng.uniform(0.60, 0.97), 3), 0.02)
              for e in range(E)] for c in range(n)]
    nb: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for (a, b), ms in skew.items():
        nb[a].append((b, ms))
        nb[b].append((a, ms))
    inst = Instance(n, E, deps, skew, items, p_local, causes,
                    sum(min(it.cost for it in items[c]) for c in range(n)), nb)
    inst.static = Belief(inst)
    return inst


def violations(inst: Instance, chosen: Dict[int, Item]) -> int:
    return sum(1 for (a, b), ms in inst.skew.items()
               if a in chosen and b in chosen
               and abs(chosen[a].epoch - chosen[b].epoch) > ms)


def greedy(inst: Instance, budget: float, mode: str, pI: float = 0.0,
           pool_epoch: Optional[int] = None) -> Dict[int, Item]:
    """Cost-effectiveness greedy on the posterior.

    mode 'naive': ignores skew constraints.
    mode 'hard' : only adds items compatible with already chosen neighbours.
    mode 'soft' : objective = posterior * (1 - pI) ** violations.
    """
    b = Belief(inst)
    chosen: Dict[int, Item] = {}
    spent, V = 0.0, 0
    pw = (1.0 - pI) if mode == "soft" else 1.0
    cur = b.post()
    while True:
        best = None
        for c in range(inst.n):
            if c in chosen:
                continue
            for it in inst.items[c]:
                if pool_epoch is not None and it.epoch != pool_epoch:
                    continue
                if spent + it.cost > budget + 1e-12:
                    continue
                viol = 0
                if mode != "naive":
                    for o, ms in inst.neighbors[c]:
                        oc = chosen.get(o)
                        if oc is not None and abs(oc.epoch - it.epoch) > ms:
                            viol += 1
                    if mode == "hard" and viol:
                        continue
                val = b.peek(c, it) * pw ** (V + viol)
                gain = val - cur
                if gain <= 1e-12:
                    continue
                r = gain / it.cost
                if best is None or r > best[0]:
                    best = (r, c, it, viol, val)
        if best is None:
            break
        _, c, it, viol, val = best
        b.apply(c, it)
        chosen[c] = it
        spent += it.cost
        V += viol
        cur = val
    return chosen


def global_epoch(inst: Instance, budget: float) -> Dict[int, Item]:
    """The v0.3 rule: all evidence from one epoch; best epoch wins."""
    best = None
    for e in range(inst.epochs):
        ch = greedy(inst, budget, "naive", pool_epoch=e)
        p = inst.static.posterior_of(ch)
        if best is None or p > best[0]:
            best = (p, ch)
    return best[1]


def local_search(inst: Instance, budget: float, start: Dict[int, Item], mode: str,
                 pI: float = 0.0) -> Dict[int, Item]:
    """Hill-climb from a feasible start: add / swap one item at a time.

    mode 'hard': moves must keep zero constraint violations, so a feasible
                 start (e.g. the global-epoch solution) can only improve.
    mode 'soft': objective = posterior * (1 - pI) ** violations.
    """
    b = Belief(inst)
    chosen: Dict[int, Item] = {}
    for c, it in start.items():
        b.apply(c, it)
        chosen[c] = it
    spent = sum(it.cost for it in chosen.values())
    V = violations(inst, chosen)
    pw = (1.0 - pI) if mode == "soft" else 1.0
    cur = b.post() * pw ** V

    def vc(c: int, it: Item) -> int:
        return sum(1 for o, ms in inst.neighbors[c]
                   if o in chosen and abs(chosen[o].epoch - it.epoch) > ms)

    while True:
        best = None
        for c in range(inst.n):
            old = chosen.get(c)
            vold = vc(c, old) if old else 0
            for it in inst.items[c]:
                if it is old:
                    continue
                dc = it.cost - (old.cost if old else 0.0)
                if spent + dc > budget + 1e-12:
                    continue
                vnew = vc(c, it)
                if mode == "hard" and vnew:
                    continue
                val = b.peek(c, it) * pw ** (V - vold + vnew)
                gain = val - cur
                if gain > 1e-12 and (best is None or gain > best[0]):
                    best = (gain, c, it, vold, vnew, dc, val)
        if best is None:
            break
        _, c, it, vold, vnew, dc, val = best
        b.apply(c, it)
        chosen[c] = it
        spent += dc
        V += vnew - vold
        cur = val
    return chosen


def hard_select(inst: Instance, budget: float) -> Dict[int, Item]:
    starts = [greedy(inst, budget, "hard"), global_epoch(inst, budget)]
    start = max(starts, key=lambda ch: inst.static.posterior_of(ch))
    return local_search(inst, budget, start, "hard")


def soft_select(inst: Instance, budget: float, pI: float) -> Dict[int, Item]:
    def obj(ch):
        return inst.static.posterior_of(ch) * (1.0 - pI) ** violations(inst, ch)
    starts = [greedy(inst, budget, "soft", pI=pI), global_epoch(inst, budget)]
    return local_search(inst, budget, max(starts, key=obj), "soft", pI)


def oracle_hard(inst: Instance, budget: float) -> Tuple[Dict[int, Item], float]:
    """Exhaustive optimum under hard pairwise constraints (small n only)."""
    if inst.n > 9:
        raise ValueError("oracle limited to n <= 9")
    best = [-1.0, {}]
    chosen: Dict[int, Item] = {}

    def dfs(c: int, spent: float) -> None:
        if c == inst.n:
            p = inst.static.posterior_of(chosen)
            if p > best[0] + 1e-12:
                best[0], best[1] = p, dict(chosen)
            return
        dfs(c + 1, spent)
        for it in inst.items[c]:
            if spent + it.cost > budget + 1e-12:
                continue
            if any(o in chosen and abs(chosen[o].epoch - it.epoch) > ms
                   for o, ms in inst.neighbors[c]):
                continue
            chosen[c] = it
            dfs(c + 1, spent + it.cost)
            del chosen[c]

    dfs(0, 0.0)
    return best[1], best[0]


def evaluate(inst: Instance, chosen: Dict[int, Item], pI: float, knows_pI: bool) -> dict:
    post = inst.static.posterior_of(chosen)
    v = violations(inst, chosen)
    true_post = post * (1.0 - pI) ** v
    own = true_post if knows_pI else post
    return {"own_belief": own, "true_post": true_post, "violations": v,
            "cost": sum(it.cost for it in chosen.values()),
            "coverage": len(chosen) / inst.n}


def run_instance(seed: int, n: int, bf: float, worlds, tau: float) -> dict:
    inst = generate(seed, n)
    budget = bf * inst.min_cover_cost
    base = {"naive": greedy(inst, budget, "naive"),
            "global_epoch": global_epoch(inst, budget),
            "hard_greedy": greedy(inst, budget, "hard"),
            "hard": hard_select(inst, budget)}
    out = {}
    for w in worlds:
        sels = dict(base)
        sels["soft"] = base["naive"] if w == 0 else soft_select(inst, budget, w)
        for name, ch in sels.items():
            r = evaluate(inst, ch, w, name == "soft")
            r["claim"] = r["own_belief"] >= tau
            r["budget"] = budget
            out[(w, name)] = r
    return out


def run_benchmark(sizes=((20, 20), (60, 15), (150, 8)), budget_fracs=(1.0, 1.5),
                  worlds=(0.0, 0.01, 0.03, 0.1), tau: float = 0.95) -> dict:
    table = []
    for n, seeds in sizes:
        for bf in budget_fracs:
            rows = [run_instance(700000 + n * 100 + s, n, bf, worlds, tau)
                    for s in range(seeds)]
            for w in worlds:
                for name in ("naive", "global_epoch", "hard_greedy", "hard", "soft"):
                    xs = [r[(w, name)] for r in rows]
                    claimed = [x for x in xs if x["claim"]]
                    table.append({
                        "n": n, "seeds": seeds, "budget_x_mincover": bf,
                        "world_pI": w, "selector": name,
                        "claim_rate": sum(x["claim"] for x in xs) / len(xs),
                        "false_claim_risk_among_claims":
                            (statistics.mean(1 - x["true_post"] for x in claimed)
                             if claimed else None),
                        "mean_true_post": statistics.mean(x["true_post"] for x in xs),
                        "mean_violations": statistics.mean(x["violations"] for x in xs),
                        "mean_coverage": statistics.mean(x["coverage"] for x in xs),
                        "mean_cost_over_budget":
                            statistics.mean(x["cost"] / x["budget"] for x in xs),
                    })
    # small exact-oracle check (hard constraints)
    gaps, matches, total = [], 0, 0
    gaps_greedy, matches_greedy = [], 0
    for bf in (0.8, 1.2):
        for s in range(20):
            inst = generate(910000 + s, 7, E=3)
            budget = bf * inst.min_cover_cost
            g = inst.static.posterior_of(hard_select(inst, budget))
            g0 = inst.static.posterior_of(greedy(inst, budget, "hard"))
            _, o = oracle_hard(inst, budget)
            gaps.append(o - g)
            gaps_greedy.append(o - g0)
            matches += abs(o - g) < 1e-9
            matches_greedy += abs(o - g0) < 1e-9
            total += 1
    return {"tau": tau, "table": table,
            "oracle_check": {"instances": total,
                             "hard_equals_oracle": matches,
                             "hard_mean_gap": statistics.mean(gaps), "hard_max_gap": max(gaps),
                             "hard_greedy_equals_oracle": matches_greedy,
                             "hard_greedy_mean_gap": statistics.mean(gaps_greedy),
                             "hard_greedy_max_gap": max(gaps_greedy)}}


def markdown(res: dict, n: int, bf: float) -> str:
    rows = [r for r in res["table"] if r["n"] == n and r["budget_x_mincover"] == bf]
    lines = ["| world pI | selector | claim rate | risk among claims | mean true post | violations | coverage |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        risk = "-" if r["false_claim_risk_among_claims"] is None else f'{r["false_claim_risk_among_claims"]:.3f}'
        lines.append(f'| {r["world_pI"]} | {r["selector"]} | {r["claim_rate"]:.2f} | {risk} | '
                     f'{r["mean_true_post"]:.3f} | {r["mean_violations"]:.1f} | {r["mean_coverage"]:.2f} |')
    return "\n".join(lines)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    res = run_benchmark(sizes=((20, 4), (40, 3)) if quick else ((20, 20), (60, 15), (150, 8)))
    print(json.dumps(res, indent=2))
