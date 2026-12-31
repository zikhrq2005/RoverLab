"""Conservative grid search. Rows increase with world y."""

from __future__ import annotations

import heapq
import math

import numpy as np


def line_of_sight(blocked, a, b):
    """Conservative segment versus CLOSED occupied cell squares.

    A line that touches a blocked corner is rejected. This exact slab test
    avoids the missed thin obstacle problem of sampling along a segment.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    h, w = blocked.shape
    if any(p[0] < 0 or p[0] >= h or p[1] < 0 or p[1] >= w for p in (a, b)):
        return False
    low = np.maximum(0, np.floor(np.minimum(a, b) - 0.5).astype(int))
    high = np.minimum([h - 1, w - 1], np.ceil(np.maximum(a, b) + 0.5).astype(int))
    for r, c in np.argwhere(blocked[low[0] : high[0] + 1, low[1] : high[1] + 1]) + low:
        enter, leave = 0.0, 1.0
        for axis, centre in enumerate((r, c)):
            delta = b[axis] - a[axis]
            if abs(delta) < 1e-12:
                if abs(a[axis] - centre) > 0.5:
                    enter, leave = 1.0, 0.0
                    break
            else:
                t0, t1 = sorted(
                    ((centre - 0.5 - a[axis]) / delta, (centre + 0.5 - a[axis]) / delta)
                )
                enter, leave = max(enter, t0), min(leave, t1)
        if enter <= leave + 1e-12:
            return False
    return True


def search(blocked, start, goal, algorithm="astar"):
    """Four-connected BFS/Dijkstra/A*, or eight-connected Basic Theta*.

    On the four-connected unit-cost grid BFS and Dijkstra have equal cost.
    Theta* uses Euclidean distance; it need not find the continuous optimum.
    """
    if algorithm not in ("bfs", "dijkstra", "astar", "theta"):
        raise ValueError("unknown search algorithm")
    h, w = blocked.shape
    for p in (start, goal):
        if not (0 <= p[0] < h and 0 <= p[1] < w) or blocked[p]:
            raise ValueError("start and goal must be free cells")

    def distance(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def heuristic(p):
        if algorithm == "theta":
            return distance(p, goal)
        if algorithm == "astar":
            return abs(p[0] - goal[0]) + abs(p[1] - goal[1])
        return 0

    parent, cost, closed = {start: start}, {start: 0.0}, set()
    frontier = [(heuristic(start), 0, start)]
    serial = 0
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node in closed:
            continue
        closed.add(node)
        if node == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1], len(closed)
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if algorithm == "theta":
            moves += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        for dr, dc in moves:
            nb = node[0] + dr, node[1] + dc
            if nb in closed or not line_of_sight(blocked, node, nb):
                continue
            previous = (
                parent[node]
                if algorithm == "theta" and line_of_sight(blocked, parent[node], nb)
                else node
            )
            candidate = cost[previous] + distance(previous, nb)
            if candidate < cost.get(nb, float("inf")):
                cost[nb], parent[nb] = candidate, previous
                serial += 1
                heapq.heappush(frontier, (candidate + heuristic(nb), serial, nb))
    return [], len(closed)


def inflate(grid, cells):
    blocked = grid != 0  # unknown is blocked for this conservative planner
    output = blocked.copy()
    h, w = blocked.shape
    # Shift slices once per disk offset instead of looping over every occupied cell.
    for dr in range(-min(cells, h - 1), min(cells, h - 1) + 1):
        for dc in range(-min(cells, w - 1), min(cells, w - 1) + 1):
            if dr * dr + dc * dc <= cells * cells:
                output[max(0, dr) : h + min(0, dr), max(0, dc) : w + min(0, dc)] |= (
                    blocked[max(0, -dr) : h - max(0, dr), max(0, -dc) : w - max(0, dc)]
                )
    if cells:
        output[:cells] = True
        output[-cells:] = True
        output[:, :cells] = True
        output[:, -cells:] = True
    return output
