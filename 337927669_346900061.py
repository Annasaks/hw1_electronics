import csv
import os
import random
import networkx as nx
import pandas as pd
import numpy as np

from campaign_simulation import (
    read_graph,
    read_probabilities,
    read_costs,
    submit_influencers,
    BUDGET,
)


STUDENT_ID_1 = '337927669'
STUDENT_ID_2 = '346900061'

ALPHA = 0.5


def compute_node_value(graph, probs, alpha):
    val_1 = {u: probs[u]['p_plus'] - probs[u]['p_minus'] for u in probs}
    val_2 = {}
    for u in graph.nodes():
        if u not in val_1:
            val_2[u] = 0.0
            continue
        forward = sum(val_1.get(w, 0.0) for w in graph.neighbors(u))
        val_2[u] = val_1[u] * (1.0 + alpha * forward)
    return val_2


def greedy_marginal_selection(graph, probs, costs, alpha=ALPHA, budget=BUDGET):
    val = compute_node_value(graph, probs, alpha)
    candidates = [v for v in graph.nodes() if v in costs]
    nbrs = {v: set(graph.neighbors(v)) for v in candidates}

    covered = set()
    picked = []
    total_cost = 0.0
    remaining = set(candidates)

    while remaining:
        best_v = None
        best_ratio = -float('inf')

        for v in remaining:
            cv = costs[v]
            if total_cost + cv > budget:
                continue
            gain = 0.0
            for u in nbrs[v]:
                if u in covered or u == v:
                    continue
                gain += val.get(u, 0.0)
            ratio = gain / cv if cv > 0 else 0.0
            if ratio > best_ratio:
                best_ratio = ratio
                best_v = v

        if best_v is None or best_ratio <= 0:
            break

        picked.append(best_v)
        total_cost += costs[best_v]
        covered.add(best_v)
        covered.update(nbrs[best_v])
        remaining.discard(best_v)

    return picked


if __name__ == '__main__':
    graph = read_graph()
    probs = read_probabilities()
    costs = read_costs()

    seeds = greedy_marginal_selection(graph, probs, costs)
    print(f'Nombre de seeds : {len(seeds)}')
    print(f'Cout total      : {sum(costs[s] for s in seeds):.0f} / {BUDGET}')
    print(f'Seeds           : {sorted(seeds)}')

    submit_influencers(seeds, STUDENT_ID_1, STUDENT_ID_2, costs)
