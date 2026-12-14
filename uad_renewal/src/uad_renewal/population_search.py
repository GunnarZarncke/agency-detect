"""Find functional components and cross-context use in an ordered operand DAG."""
from collections import defaultdict

import numpy as np

from .free_discovery import information
from .trace_search import tail


def components(edges, hubs):
    adj = {i: set() for i in edges if i not in hubs}
    for i in adj:
        for j in edges[i]:
            if j in adj:
                adj[i].add(j)
                adj[j].add(i)
    groups = []
    remaining = set(adj)
    while remaining:
        stack = [remaining.pop()]
        group = set(stack)
        while stack:
            new = adj[stack.pop()] & remaining
            stack.extend(new)
            group.update(new)
            remaining.difference_update(new)
        groups.append(group)
    return groups


def discover(values, edges, flexible=False):
    cut = values.shape[1]//2
    train, test = values[:, :cut].astype(int), values[:, cut:].astype(int)
    children = defaultdict(list)
    ancestors = {}
    time = {i: t for t, i in enumerate(edges)}
    for j, args in edges.items():
        ancestors[j] = set(args)
        for i in args:
            children[i].append(j)
            ancestors[j].update(ancestors[i])
    hubs = {i for i in edges if len(children[i]) >= 4}
    groups = components(edges, hubs)

    def equivalent(i, j):
        same = train[i] == train[j]
        return same.all() or not same.any()

    rows = []
    for a, args in edges.items():
        if len(args) != 1 or not children[a]:
            continue
        if flexible:
            if equivalent(a, args[0]) or not any(equivalent(a, j) for j in children[a]):
                continue
        elif len(children[a]) < 2:
            continue
        sent, = args
        q = sent
        while len(edges[q]) == 1 and edges[edges[q][0]] and equivalent(q, edges[q][0]):
            q = edges[q][0]
        options = []
        for y, parents in edges.items():
            if len(parents) != 2 or any(edges[j] for j in parents):
                continue
            b, c = sorted(parents, key=time.get)
            if c not in hubs or not time[a] < time[c]:
                continue
            bv, qv, av, cv, yv = train[[b, sent, a, c, y]]
            code = 3*bv+qv
            gain = information(code, av, yv, cv).reshape(3, 3)[:2, :2]
            score = gain[bv, qv].mean()
            options.append((score, b, c, y, gain))
        if not options:
            continue
        score, b, c, y, gain = max(options, key=lambda x: x[0])
        if flexible and score < .1:
            continue
        bv, qv, av, cv, yv = test[[b, sent, a, c, y]]
        code = 3*train[b]+train[sent]
        support = np.bincount(code, minlength=5)[[0, 1, 3, 4]].min() >= 4
        pref = gain.argmax(1)
        prob = tail(bv, qv, pref)
        contrast = np.ptp(gain, axis=1).min()
        held = information(3*bv+qv, av, yv, cv).reshape(3, 3)[:2, :2]
        useful = float(held[bv, qv].mean())
        selected = bool(support and contrast > .1 and prob is not False and
                        prob <= .01/len(edges) and b in ancestors[sent])
        paths = []
        for p in children[c]:
            if a not in ancestors[p] or time[p] >= time[y]:
                continue
            orientation = (train[p] == train[y]).mean() >= .5
            agreement = (test[p] == yv) == orientation
            rates = [float(agreement[cv == j].mean()) for j in (0, 1)]
            paths.append((min(rates), p, rates))
        floor, p, rates = max(paths, default=(0., None, []))
        # Join the inferred outcome to the reply component even if its inputs
        # are both shared, then remove the candidate environment registers.
        linked = next(g for g in groups if a in g) | {y}
        client = linked - {b, a, y}
        rows.append(dict(client=sorted(client), b=b, q=q, sent=sent, a=a, c=c, p=p, y=y,
                         support=bool(support), selected=selected, bits=useful,
                         retained=any(time[j] > time[c] and a in ancestors[j]
                                      and equivalent(a, j) for j in edges),
                         rates=rates, transfer=floor > .60 and useful > .1,
                         flag=selected and floor > .60 and useful > .1))
    return groups, rows
