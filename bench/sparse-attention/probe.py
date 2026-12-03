#!/usr/bin/env python3
"""Early hierarchical KV-page selection experiment, distinct from the IRA IVF runtime."""
import argparse
import heapq
import json
import math
import random
from dataclasses import dataclass


@dataclass
class Node:
    start: int
    stop: int
    lo: tuple
    hi: tuple
    left: object = None
    right: object = None


def make_tree(keys, page):
    """Build a balanced interval tree; production must update it incrementally."""
    leaves = []
    for start in range(0, len(keys), page):
        rows = keys[start:start + page]
        dims = list(zip(*rows))
        leaves.append(Node(start, start + len(rows), tuple(map(min, dims)),
                           tuple(map(max, dims))))
    while len(leaves) > 1:
        parents = []
        for i in range(0, len(leaves), 2):
            a = leaves[i]
            if i + 1 == len(leaves):
                parents.append(a)
                continue
            b = leaves[i + 1]
            parents.append(Node(a.start, b.stop, tuple(map(min, zip(a.lo, b.lo))),
                                tuple(map(max, zip(a.hi, b.hi))), a, b))
        leaves = parents
    return leaves[0]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def select(root, query, page_budget, visit_budget, recent):
    """Best-first page search with a hard bound on index work per query."""
    scale = 1 / math.sqrt(len(query))
    queue = []
    selected = set(range(max(0, root.stop - recent), root.stop))
    visited = 0
    pages = 0

    def push(node):
        nonlocal visited
        # A coordinate-wise upper bound on every key in this interval.
        score = sum(q * (hi if q >= 0 else lo)
                    for q, lo, hi in zip(query, node.lo, node.hi)) * scale
        heapq.heappush(queue, (-score, node.start, node.stop, node))
        visited += 1

    push(root)
    while queue and pages < page_budget:
        _, _, _, node = heapq.heappop(queue)
        if node.start >= root.stop - recent:
            continue
        if node.left is None:
            selected.update(range(node.start, node.stop))
            pages += 1
        elif visited + 2 <= visit_budget:
            push(node.left)
            push(node.right)
        else:
            # Remaining scored leaves are still usable; never expand this node.
            continue
    return sorted(selected), visited


def select_flat(root, query, page_budget, recent):
    """Quest-style exhaustive leaf-summary scan: a quadratic-prefill control."""
    leaves, stack = [], [root]
    while stack:
        node = stack.pop()
        if node.left is None:
            score = sum(q * (hi if q >= 0 else lo)
                        for q, lo, hi in zip(query, node.lo, node.hi))
            leaves.append((score, node.start, node.stop))
        else:
            stack.extend((node.left, node.right))
    selected = set(range(max(0, root.stop - recent), root.stop))
    candidates = [leaf for leaf in leaves if leaf[1] < root.stop - recent]
    for _, start, stop in heapq.nlargest(page_budget, candidates):
        selected.update(range(start, stop))
    return sorted(selected), len(leaves)


def attention(query, keys, values, indices):
    scale = 1 / math.sqrt(len(query))
    scores = [dot(query, keys[i]) * scale for i in indices]
    peak = max(scores)
    weights = [math.exp(x - peak) for x in scores]
    total = sum(weights)
    out = [0.] * len(values[0])
    for i, w in zip(indices, weights):
        for d, v in enumerate(values[i]):
            out[d] += w * v / total
    return out, peak + math.log(total)


def evaluate(query, keys, values, page=32, pages=8, visits=128, recent=128, selector="tree"):
    if not keys or not query or len(keys) != len(values):
        raise ValueError('invalid Q/K/V lengths')
    if min(page, pages, visits, recent) < 1:
        raise ValueError('budgets must be positive')
    if any(len(k) != len(query) for k in keys) or not values[0] or any(
            len(v) != len(values[0]) for v in values):
        raise ValueError('inconsistent Q/K/V dimensions')
    tree = make_tree(keys, page)
    if selector == 'tree':
        chosen, visited = select(tree, query, pages, visits, recent)
    elif selector == 'flat':
        chosen, visited = select_flat(tree, query, pages, recent)
    else:
        raise ValueError('unknown selector')
    dense, dense_lse = attention(query, keys, values, range(len(keys)))
    sparse, sparse_lse = attention(query, keys, values, chosen)
    mass = min(1., math.exp(sparse_lse - dense_lse))
    error = math.sqrt(sum((a - b)**2 for a, b in zip(dense, sparse)))
    return {'selector': selector, 'tokens': len(keys), 'selected': len(chosen), 'index_nodes': visited,
            'retained_softmax_mass': mass, 'output_l2_error': error,
            'candidate_dot_fraction': (visited + len(chosen)) / len(keys)}


def synthetic(n, dim, kind, seed=7):
    rng = random.Random(seed)
    q = [rng.gauss(0, 1) for _ in range(dim)]
    keys = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n)]
    values = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(n)]
    if kind == 'needle':
        keys[n // 4] = [x * 6 for x in q]
    return q, keys, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', nargs='+', type=int, default=[2048, 8192, 32768])
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--page', type=int, default=32)
    parser.add_argument('--pages', type=int, default=16)
    parser.add_argument('--visits', type=int, default=256)
    parser.add_argument('--recent', type=int, default=128)
    parser.add_argument('--selector', choices=['tree', 'flat'], default='tree')
    parser.add_argument('--trace', help='JSON with query, keys, values for one causal head')
    args = parser.parse_args()
    opts = dict(page=args.page, pages=args.pages, visits=args.visits, recent=args.recent, selector=args.selector)
    if args.trace:
        with open(args.trace) as f:
            data = json.load(f)
        print(json.dumps(evaluate(data['query'], data['keys'], data['values'], **opts)))
        return
    for n in args.tokens:
        for kind in ('diffuse', 'needle'):
            result = evaluate(*synthetic(n, args.dim, kind), **opts)
            print(json.dumps({'case': kind, **result}))


if __name__ == '__main__':
    main()
