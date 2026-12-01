"""MH-MCTS (Kent et al., "Multi-Horizon Multi-Agent Planning Using Decentralised Monte Carlo
Tree Search", 2024) for the lattice mapping problem, built step by step.

Step 1: Regions, the square tiles the long-horizon part of the planner reasons about.
Step 2: MissionTime, the paper's estimate of the mission time (g2, Alg. 2) on these regions.
Step 3: MHMCTS, the low-level planner: Dec-MCTS over lattice moves (short horizon, `mcts`
        section, single-intent variant as in the paper) whose reward adds g2 (eq. 6-8):

            f = g1(sequence after the teammates' plans)
                + w * lam * (T[own plan = stay at the current pose] - T[own plan = tree part])

        g1 is the entropy drop Dec-MCTS already maximises. T is MissionTime: teammates enter it
        through their shared plans (length, end waypoint). Only the part of the sequence inside
        the tree enters g2; the rollout part is ignored (paper Sec. VI). lam converts the steps
        saved into bits. With no open region left, g2 = 0 and the planner is plain Dec-MCTS
        with the short horizon; w = 0 gives Dec-MCTS (single variant) as well.
Step 5: the high-level planner (HLP, paper Sec. V-VI). Every UAV also grows a RegionTree: an
        action is the next region, a path an order of the open regions, terminal when none is
        left; below the tree the order is completed nearest-first (`hl_rollout: nearest`) or at
        random (the paper's default policy, `random`). Its reward is
            w * lam * (T[own order = nearest-first] - T[own order = this order])
        with every known low-level plan fixed (one sampled realisation per round). Each round a
        UAV grows its low-level tree, then its HL tree (`hl_rollouts` expansions), and sends both
        intents (low-level sequence and order) in one message. In g2, every UAV follows its order
        (MissionTime); the low-level reward thus pulls towards the first open region of the
        UAV's own order. The HL tree is kept across time steps and rebuilt only when the set of
        open regions changes incompatibly (paper: hysteresis, gamma 0.9999): regions that close
        are dropped from the search; it is rebuilt when a region reopens or fewer than
        `hl_rebuild` of its regions are left. hl_rollouts = 0: no HLP, every UAV goes
        nearest-first (step 3).
Step 6 (exploratory): MHGreedy, the same g2 with a greedy low level instead of the tree: every
        UAV scores each move a by  IG(a) + w lam (T[stay] - T[a])  (IGd's overlap discount on IG
        in IGd settings) and the HLP orders the regions as above. budget: T is the work left
        undone when the mission's steps run out (MissionTime with `budget`) instead of the mean
        finishing time, so the regions only pull while the steps left are too few for them.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from mh_dec_mcts.planning.dec_mcts import DecMCTS, DecMCTSConfig, Node, Tree
from mh_dec_mcts.planning.information import binary_entropy
from mh_dec_mcts.planning.objective import PlanGrid
from mh_dec_mcts.sensing.lattice import Lattice, Pose
from mh_dec_mcts.sensing.sensor import SensorRates


Robot = tuple[int, tuple[int, int]]  # a UAV in MissionTime: (steps already planned, waypoint (ix, iy))
Order = tuple[int, ...]  # a high-level plan: regions in the order a UAV intends to finish them


@dataclass
class MHConfig:
    tile: float = 25.0  # region side, metres (100 x 50 m field -> 4 x 2 regions)
    done_entropy: float = 0.3  # a region is finished below this mean cell entropy (bits; prior = 1)
    rate: float | str = "auto"  # lam, entropy drop per step in bits ("auto": look_rate at level 0)
    g2_weight: float = 1.0  # w in f = g1 + w lam (T_stay - T_plan); 0 = Dec-MCTS
    hl_rollouts: int = 10  # high-level expansions per UAV per round; 0 = no HLP (nearest-first)
    hl_gamma: float = 0.9999  # D-UCT discount of the HL tree (paper: 0.9999; it lives many steps)
    hl_cp: float = 0.5  # exploration constant of the HL tree
    hl_rollout: str = "nearest"  # HL default policy: nearest (open region nearest to the last) | random
    hl_rebuild: float = 0.5  # rebuild the HL tree once fewer than this share of its regions are open
    budget: bool = False  # mhgreedy only: g2 = work left undone at the mission's end (steps left), not
    #                       the mean finishing time
    # TEMPORARY (strip study, 1 Dec 2026): a region stays open while more than this share of its cells is
    # unseen (belief exactly 0.5), and its work is at least its unseen bits. None = off (paper rule).
    unseen: float | None = None
    # TEMPORARY (strip study): work = "floor" (paper: entropy above done_entropy, unseen bonus with `unseen`)
    # or "entropy" (A2: the region's full entropy, no floor, no unseen bonus); deadline: g2 = work left
    # undone when the mission's steps run out (MissionTime with budget) instead of the mean finishing time.
    work: str = "floor"
    deadline: bool = False
    guided: int = 0  # TEMPORARY (strip study): extra rollout steps towards the first open region of the own
    #                  order after the horizon; their looks count in g1 (0 = off)


class Regions:
    """Square tiles of the field, seen two ways:

    on the planning sub-grid (every stride-th cell, as PlanGrid): `label` gives each cell its
        region, so the entropy of a belief per region is one bincount;
    on the lattice: `box` gives each region's waypoint bounds, so the travel distance from a
        waypoint to a region is a Manhattan distance in waypoint steps.

    Region id = ry * nrx + rx, rx counted eastwards from the west edge, ry northwards from the
    south edge. Tiles are `tile` metres (rounded to whole waypoint steps); the last row and
    column take what is left of the field.
    """

    def __init__(self, lat: Lattice, stride: int, tile: float):
        g = lat.grid
        self.per = per = max(1, round(tile / lat.xy_step))  # waypoint steps per tile side
        self.nrx = max(1, math.ceil((lat.nx - 1) / per))
        self.nry = max(1, math.ceil((lat.ny - 1) / per))
        self.n = self.nrx * self.nry
        rows = np.arange(0, g.rows, stride)
        cols = np.arange(0, g.cols, stride)
        x, _ = g.ij_to_xy(np.zeros_like(cols), cols)
        _, y = g.ij_to_xy(rows, np.zeros_like(rows))
        rx = np.clip(((x - lat.x0) / (per * lat.xy_step)).astype(int), 0, self.nrx - 1)
        ry = np.clip(((y - lat.y0) / (per * lat.xy_step)).astype(int), 0, self.nry - 1)
        self.label = (ry[:, None] * self.nrx + rx[None, :]).ravel()
        self.cells = np.bincount(self.label, minlength=self.n).astype(float)  # sub-grid cells
        self.scale = float(stride * stride)  # full-resolution cells per sub-grid cell
        self.box = []  # (ix_lo, ix_hi, iy_lo, iy_hi): waypoint bounds, inclusive
        for r in range(self.n):
            ax, ay = r % self.nrx, r // self.nrx
            self.box.append((ax * per, min((ax + 1) * per, lat.nx - 1),
                             ay * per, min((ay + 1) * per, lat.ny - 1)))
        self.center = [((a + b) // 2, (c + d) // 2) for a, b, c, d in self.box]
        self._box = np.array(self.box)  # (n, 4)
        self.from_center = self.dist_all(np.array(self.center))  # (n, n): centre of r -> region j

    def entropy(self, b0: np.ndarray) -> np.ndarray:
        """Entropy (bits, full resolution) of each region of a sub-grid belief."""
        return np.bincount(self.label, weights=binary_entropy(b0).ravel(), minlength=self.n) * self.scale

    def unseen(self, b0: np.ndarray) -> np.ndarray:  # TEMPORARY (strip study)
        """Unseen cells (belief exactly the prior 0.5) of each region, full resolution."""
        return np.bincount(self.label, weights=(b0 == 0.5).ravel(), minlength=self.n) * self.scale

    def mean_entropy(self, b0: np.ndarray) -> np.ndarray:
        """Mean cell entropy (bits) of each region; 1 = unknown, 0 = certain."""
        return self.entropy(b0) / (self.cells * self.scale)

    def dist_all(self, xy) -> np.ndarray:
        """Waypoint steps from waypoint xy = (ix, iy) (or an array of them, shape (..., 2)) to
        every region: shape (..., n)."""
        xy = np.asarray(xy)
        x, y = xy[..., 0:1], xy[..., 1:2]
        a, b, c, d = self._box.T
        return np.maximum(0, np.maximum(a - x, x - b)) + np.maximum(0, np.maximum(c - y, y - d))

    def dist(self, xy: tuple[int, int], r: int) -> int:
        """Waypoint steps from waypoint xy = (ix, iy) to the nearest waypoint of region r."""
        a, b, c, d = self.box[r]
        return max(0, a - xy[0], xy[0] - b) + max(0, c - xy[1], xy[1] - d)


def look_rate(lat: Lattice, rates: SensorRates, stride: int, level: int = 0) -> float:
    """Bits removed by one look at altitude `level` over unknown ground (belief 0.5): the
    nominal entropy drop per step that converts entropy into steps of work."""
    g = PlanGrid(np.full(lat.grid.shape, 0.5), lat, rates, stride)
    return g.gain(g.new(np.random.default_rng(0)), Pose(lat.nx // 2, lat.ny // 2, level))


class MissionTime:
    """g2 of the paper (Alg. 2): an estimate of the time, in steps, to finish the open regions.

    A region is open while its mean cell entropy is above `done`. Every UAV starts where its
    low-level plan ends, at time = the plan's length. Then, repeatedly, the UAV with the
    earliest time takes its next region and spends
        travel  waypoint steps to the region (Regions.dist), plus
        work    the region's entropy above the closing level, divided by `lam` (bits/step),
    on it, and continues from the region's centre. A UAV's next region is the first one of its
    order (high-level plan) that is still open; without an order, or once it is used up, the
    nearest open region (lowest id on ties). The estimate is the mean of the UAVs' finishing
    times, as in the paper (a UAV that gets no region finishes at its start time).

    Cost: one numpy pass over the regions per region assigned. For a single UAV the work does not
    depend on the order, so T = t0 + travel of its tour + total work, and nearest-first tours are
    cached per (start waypoint, open regions, order): most rollouts of a planning step repeat one.
    """

    def __init__(self, reg: Regions, lam: float, done: float, unseen: float | None = None, work: str = "floor"):
        self.reg, self.lam, self.done = reg, lam, done
        self.unseen = unseen  # TEMPORARY (strip study): see MHConfig.unseen
        self.work_mode = work  # TEMPORARY (strip study): see MHConfig.work
        self._tours: dict = {}  # (start waypoint, open regions) -> nearest-first travel

    def open(self, b0: np.ndarray) -> frozenset[int]:
        """Regions not finished yet in the sub-grid belief b0."""
        is_open = self.reg.mean_entropy(b0) > self.done
        if self.unseen is not None:  # TEMPORARY (strip study)
            is_open |= self.reg.unseen(b0) / (self.reg.cells * self.reg.scale) > self.unseen
        return frozenset(int(r) for r in np.flatnonzero(is_open))

    def measure(self, b: np.ndarray) -> np.ndarray:
        """What works() needs of a sub-grid belief: region entropies (bits); with `unseen` (TEMPORARY,
        strip study) stacked with the regions' unseen cells, shape (2, n)."""
        if self.unseen is None:
            return self.reg.entropy(b)
        return np.stack([self.reg.entropy(b), self.reg.unseen(b)])

    def work(self, E: np.ndarray, r: int) -> float:
        """Steps to bring region r (entropies E, bits) down to the closing level."""
        return float(self.works(E)[r])

    def works(self, E: np.ndarray) -> np.ndarray:
        """work() of every region."""
        if self.work_mode == "entropy":  # TEMPORARY (strip study, A2): full entropy, no floor
            return (E[0] if E.ndim == 2 else E) / self.lam
        if E.ndim == 2:  # TEMPORARY (strip study): unseen cells count 1 bit each, never below the floor
            return np.maximum(E[0] - self.done * self.reg.cells * self.reg.scale, E[1]) / self.lam
        return np.maximum(0.0, E - self.done * self.reg.cells * self.reg.scale) / self.lam

    def __call__(self, E: np.ndarray, open_: frozenset[int], robots: list[Robot],
                 orders: list[Order | None] | None = None, budget: float | None = None) -> float:
        """robots: [(t0, (ix, iy))], each UAV's time and waypoint at the end of its plan;
        orders: per UAV, its order of regions (high-level plan) or None for nearest-first.
        budget: steps left in the mission; then the result is the work (steps) of the open regions
        not done by then, same assignment (work on a region stops at the budget)."""
        orders = orders or [None] * len(robots)
        if budget is not None:
            return self.left_undone(E, open_, robots, orders, budget)
        if not open_:
            return float(np.mean([t0 for t0, _ in robots]))
        w = self.works(E)
        if len(robots) == 1:
            (t0, xy), order = robots[0], orders[0]
            return t0 + self._travel(xy, open_, order) + float(w[sorted(open_)].sum())
        is_open = np.zeros(self.reg.n, bool)
        is_open[list(open_)] = True
        t = [float(t0) for t0, _ in robots]
        d = [self.reg.dist_all(xy) for _, xy in robots]  # per UAV: steps to every region
        nxt_in_order = [0] * len(robots)
        for _ in range(len(open_)):
            i = int(np.argmin(t))
            r = self._next(i, orders[i], nxt_in_order, is_open, d[i])
            t[i] += d[i][r] + w[r]
            d[i] = self.reg.from_center[r]
            is_open[r] = False
        return float(np.mean(t))

    def left_undone(self, E: np.ndarray, open_: frozenset[int], robots: list[Robot],
                    orders: list[Order | None], budget: float) -> float:
        """Work (steps) of the open regions not finished within `budget` steps: the assignment of
        __call__, each region's work cut where the budget ends."""
        if not open_:
            return 0.0
        w = self.works(E)
        is_open = np.zeros(self.reg.n, bool)
        is_open[list(open_)] = True
        t = [float(t0) for t0, _ in robots]
        d = [self.reg.dist_all(xy) for _, xy in robots]
        pointer, left = [0] * len(robots), 0.0
        for _ in range(len(open_)):
            i = int(np.argmin(t))
            r = self._next(i, orders[i], pointer, is_open, d[i])
            start = t[i] + d[i][r]
            left += w[r] - min(w[r], max(0.0, budget - start))
            t[i] = start + w[r]
            d[i] = self.reg.from_center[r]
            is_open[r] = False
        return left

    def _next(self, i: int, order, pointer: list[int], is_open: np.ndarray, d: np.ndarray) -> int:
        """UAV i's next region: the first still-open one of its order, else the nearest open."""
        if order:
            while pointer[i] < len(order) and not is_open[order[pointer[i]]]:
                pointer[i] += 1
            if pointer[i] < len(order):
                return order[pointer[i]]
        return int(np.argmin(np.where(is_open, d, np.iinfo(np.int64).max)))

    def _travel(self, xy: tuple[int, int], open_: frozenset[int], order) -> int:
        """Travel of one UAV from xy through all open regions (its order, then nearest-first),
        cached per (start, open regions, order)."""
        key = (xy, open_, tuple(order or ()))
        if key not in self._tours:
            if len(self._tours) > 20000:
                self._tours.clear()
            self._tours[key] = self._tour_travel(xy, open_, order)
        return self._tours[key]

    def _tour_travel(self, xy, open_: frozenset[int], order) -> int:
        is_open = np.zeros(self.reg.n, bool)
        is_open[list(open_)] = True
        d, total, pointer = self.reg.dist_all(xy), 0, [0]
        for _ in range(len(open_)):
            r = self._next(0, order, pointer, is_open, d)
            total += int(d[r])
            d = self.reg.from_center[r]
            is_open[r] = False
        return total


class RangeTree(Tree):
    """Dec-MCTS tree whose UCB scales the discounted means by the range [f_min, f_max] of the
    rewards seen instead of dividing by f_max: with g2 a reward can be negative."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.f_min, self.f_max = math.inf, -math.inf

    def backprop(self, node: Node, f: float) -> None:
        self.f_min = min(self.f_min, f)
        super().backprop(node, f)

    def score(self, mean: float) -> float:
        return (mean - self.f_min) / max(self.f_max - self.f_min, 1e-12)


class _HLConfig:
    """What Tree reads from its config, for the HL tree."""

    def __init__(self, horizon: int, gamma: float, cp: float):
        self.horizon, self.gamma, self.cp = horizon, gamma, cp


class RegionTree(RangeTree):
    """HL tree of one UAV over the orders of the regions `key` that were open when it was built.
    A node's `pose` is a region id, its path from the root the start of an order; `seq` of a node
    is the full order of its first visit (path + default policy), as for the low-level tree.

    Regions close while the tree lives (`close`): their nodes are kept but no longer selected,
    expanded or reported, so the search over the remaining regions continues (paper: the HL tree
    is only invalidated by an incompatible change of the problem)."""

    def __init__(self, regions: frozenset[int], gamma: float, cp: float):
        self.lat, self.cfg, self.key = None, _HLConfig(len(regions), gamma, cp), regions
        self.open = regions  # still open, a subset of key
        self.root = Node(None, 0, None, sorted(regions))
        self.nodes: list[Node] = []
        self.f_min, self.f_max = math.inf, -math.inf

    def close(self, open_: frozenset[int]) -> None:
        """The open regions are now open_ (a subset of key)."""
        self.open = open_

    def _live(self, node: Node) -> list[Node]:
        return [c for c in node.children.values() if c.pose in self.open]

    def select_expand(self, rng: np.random.Generator) -> Node:
        node = self.root
        while True:
            node.untried = [a for a in node.untried if a in self.open]
            live = self._live(node)
            if node.untried or not live:
                break
            node = max(live, key=lambda c: self._ucb(node, c, live))
        if not node.untried:
            return node  # a complete order of the open regions: re-evaluate it
        a = node.untried.pop(rng.integers(len(node.untried)))
        used = set(self.prefix(node)) | {a}
        child = Node(a, node.depth + 1, node, [x for x in sorted(self.open) if x not in used])
        node.children[a] = child
        self.nodes.append(child)
        return child

    def _ucb(self, node: Node, c: Node, live: list[Node]) -> float:
        t = max(sum(x.n for x in live), 1.0)
        return self.score(c.mean) + 2 * self.cfg.cp * math.sqrt(math.log(t) / max(c.n, 1e-12))

    def exploit_sequence(self) -> Order:
        """Descend by the best discounted mean over open regions; that node's first-visit order,
        without the regions closed since."""
        node = self.root
        while live := self._live(node):
            node = max(live, key=lambda c: c.mean)
        return tuple(x for x in node.seq if x in self.open)

    def complete(self, node: Node, rng: np.random.Generator, reg: Regions | None,
                 start: tuple[int, int]) -> Order:
        """The node's path, then the other open regions: nearest-first from the last one (from
        `start` if the path is empty) when reg is given, else in random order."""
        order = self.prefix(node)
        rest = [x for x in sorted(self.open) if x not in set(order)]
        if reg is None:
            return tuple(order + [rest[i] for i in rng.permutation(len(rest))])
        d = reg.from_center[order[-1]] if order else reg.dist_all(start)
        while rest:
            k = int(np.argmin(d[rest]))  # lowest id on ties: rest is sorted
            order.append(rest.pop(k))
            d = reg.from_center[order[-1]]
        return tuple(order)


class MHMCTS(DecMCTS):
    """Dec-MCTS, single-intent variant, whose rollouts add g2 to the reward of their tree part.
    Interface as DecMCTS: plan(beliefs, poses, nbrs) -> actions, choose(belief, pose)."""

    def __init__(self, lat: Lattice, rates: SensorRates, cfg: DecMCTSConfig | None = None,
                 mh: MHConfig | None = None, seed: int | Sequence[int] = 0):
        cfg = cfg or DecMCTSConfig()
        cfg.variant = "single"
        super().__init__(lat, rates, cfg, seed)
        self.mh = mh or MHConfig()
        if self.mh.budget:
            raise ValueError("MHConfig.budget is for mhgreedy only")
        if cfg.reward != "entropy" and self.mh.g2_weight:
            raise ValueError("g2 counts entropy (bits): reward 'variance' needs g2_weight 0")
        self._times: dict[int, MissionTime] = {}  # per planning stride (coverage-adaptive stride)
        self.T = self.time_at(cfg.stride)  # at the base stride (inspection, tests)
        self.reg = self.T.reg
        self.last_open: list[frozenset[int]] = []  # per UAV, regions open at the last plan()
        self.hl_trees: dict[int, RegionTree] = {}  # per UAV, kept across plan() calls
        self.last_hl: list[Order | None] = []  # per UAV, its current order (HL intent)
        self._hl_known: list[dict[int, Order | None]] = []  # per UAV, teammates' orders received
        self._grids: list[PlanGrid] = []
        self.steps, self.t, self._calls = None, 0, 0  # TEMPORARY (strip study): mission length, this step's index

    def time_at(self, stride: int) -> "MissionTime":
        """g2 (regions + mission time) on the planning sub-grid of `stride`. Region ids, boxes and
        distances do not depend on the stride, so HL trees and orders carry over when it changes."""
        if stride not in self._times:
            lam = look_rate(self.lat, self.rates, stride) if self.mh.rate == "auto" else float(self.mh.rate)
            self._times[stride] = MissionTime(Regions(self.lat, stride, self.mh.tile), lam, self.mh.done_entropy,
                                              self.mh.unseen, self.mh.work)
        return self._times[stride]

    def _budget(self) -> float | None:
        """TEMPORARY (strip study): steps left in the mission with MHConfig.deadline, else None."""
        return float(self.steps - self.t) if self.mh.deadline and self.steps else None

    def _start_plan(self, grids) -> None:
        self._grids = grids
        self.t, self._calls = self._calls, self._calls + 1  # TEMPORARY (strip study)
        self.last_open = [self.time_at(g.s).open(g.base) for g in grids]  # each UAV judges with its own belief
        for r, op in enumerate(self.last_open):  # HL trees persist while regions only close
            tree = self.hl_trees.get(r)
            if not self.mh.hl_rollouts or not op:
                continue
            if tree is None or not op <= tree.key or len(op) < self.mh.hl_rebuild * len(tree.key):
                self.hl_trees[r] = RegionTree(op, self.mh.hl_gamma, self.mh.hl_cp)
            else:
                tree.close(op)
        self.last_hl = [self._hl_intent(r) for r in range(len(grids))]
        self._hl_known = [{} for _ in grids]

    def _hl_intent(self, r: int) -> Order | None:
        tree = self.hl_trees.get(r)
        if not self.mh.hl_rollouts or not self.last_open[r] or tree is None or tree.open != self.last_open[r]:
            return None
        return tree.exploit_sequence() or None

    def _new_tree(self, root: Pose) -> Tree:
        return (RangeTree if self.mh.g2_weight else Tree)(self.lat, root, self.cfg)  # w = 0: Dec-MCTS

    def _teammates(self, r: int, known: dict) -> tuple[list[Robot], list[Order | None]]:
        """Agent r's teammates in g2: their last shared plans as (length, end waypoint), and the
        orders that came with them."""
        mates = [(j, s[0]) for j, (s, _) in sorted(known.items()) if s[0]]
        return ([(len(seq), (seq[-1].ix, seq[-1].iy)) for _, seq in mates],
                [self._hl_known[r].get(j) for j, _ in mates])

    def _rollout_context(self, r: int, known: dict):
        """Agent r's open regions, its order, and its teammates (plans and orders)."""
        return (self.last_open[r], self.last_hl[r], *self._teammates(r, known))

    def _tree_reward(self, tree, grid, g, seq, ctx) -> float:
        """g1 of the tree part plus w lam (T[stay] - T[tree part]); the rollout part gets g1 only."""
        open_, mine, others, theirs = ctx
        if not open_ or self.mh.g2_weight == 0:
            return super()._tree_reward(tree, grid, g, seq, ctx)
        pose, T = tree.root.pose, self.time_at(grid.s)
        e_stay = T.measure(g.b)  # after the teammates' looks, before own
        f = super()._tree_reward(tree, grid, g, seq, ctx)
        e_plan = T.measure(g.b) if seq else e_stay
        end = seq[-1] if seq else pose
        orders = [mine] + theirs
        budget = self._budget()  # TEMPORARY (strip study): None = paper's mean finishing time
        t_stay = T(e_stay, open_, [(0, (pose.ix, pose.iy))] + others, orders, budget)
        t_plan = T(e_plan, open_, [(len(seq), (end.ix, end.iy))] + others, orders, budget)
        return f + self.mh.g2_weight * T.lam * (t_stay - t_plan)

    def _rollout_tail(self, grid, g, pose, ctx, w: float) -> float:
        """TEMPORARY (strip study, MHConfig.guided): `guided` more steps after the horizon, towards the first open
        region of the UAV's order (nearest open region without one), then greedy inside it; the looks count."""
        if not self.mh.guided or not ctx or not ctx[0]:
            return 0.0
        open_, mine = ctx[0], ctx[1]
        T = self.time_at(grid.s)
        target = next((r for r in (mine or ()) if r in open_), None)
        if target is None:
            d = T.reg.dist_all((pose.ix, pose.iy))
            target = min(open_, key=lambda r: (d[r], r))
        f = 0.0
        for _ in range(self.mh.guided):
            nxt = [q for a in self.lat.admissible(pose) if (q := self.lat.move(pose, a)) is not None]
            d0 = T.reg.dist((pose.ix, pose.iy), target)
            if d0 > 0:  # head for the region (best look among the moves that get closer)
                closer = [q for q in nxt if T.reg.dist((q.ix, q.iy), target) < d0] or nxt
                pose = closer[int(np.argmax([grid.gain(g, q) for q in closer]))]
            else:
                pose = nxt[int(np.argmax([grid.gain(g, q) for q in nxt]))]
            f += w * grid.observe(g, pose, self.rng)
            w *= self.cfg.reward_discount
        return f

    def _round_done(self, r: int, tree: Tree, known: dict) -> None:
        """Agent r's HL rollouts of this round, against its new low-level intent and the known
        teammates' plans and orders (one sampled realisation of all their looks)."""
        hl, open_ = self.hl_trees.get(r), self.last_open[r]
        if not self.mh.hl_rollouts or not self.mh.g2_weight or hl is None or hl.open != open_:
            return
        ll = tree.exploit_sequence()
        pose = tree.root.pose
        me = (len(ll), (ll[-1].ix, ll[-1].iy)) if ll else (0, (pose.ix, pose.iy))
        others, theirs = self._teammates(r, known)
        st = self._grids[r].with_others([ll] + [s[0] for s, _ in known.values()], self.rng)
        T = self.time_at(self._grids[r].s)
        E = T.measure(st.b)
        budget = self._budget()  # TEMPORARY (strip study)
        t_null = T(E, open_, [me] + others, [None] + theirs, budget)
        reg = T.reg if self.mh.hl_rollout == "nearest" else None
        for _ in range(self.mh.hl_rollouts):
            node = hl.select_expand(self.rng)
            order = hl.complete(node, self.rng, reg, me[1])
            if not node.seq:
                node.seq = order
            t = T(E, open_, [me] + others, [order] + theirs, budget)
            hl.backprop(node, self.mh.g2_weight * T.lam * (t_null - t))
        self.last_hl[r] = hl.exploit_sequence() or None

    def _delivered(self, sender: int, receiver: int) -> None:
        self._hl_known[receiver][sender] = self.last_hl[sender]  # the order travels with the plan


class MHGreedy:
    """MH with a greedy low level (step 6 of the module docstring). Team interface as IGd:
    plan(beliefs, poses, nbrs) -> actions. With g2_weight 0 it is greedy exactly: IG (one UAV, or
    overlap=False) or IGd (overlap=True), the same generators and decision order.

    Per step: an IG pass as IGd (tie-breaks from rngs), then the UAVs decide in a random order
    (order_rng). UAV r scores move a to pose q by
        IG(q) [x (1 - IoU) with each neighbour's predicted footprint, overlap only]
        + w lam (T[stay] - T[q])
    T on its own belief (planning sub-grid of `stride`): its open regions, entropies after the
    look (expected per cell, the IG) for T[q], its order (HL tree as in MHMCTS, against the
    neighbours at their current or already-decided poses), neighbours = the UAVs within range,
    t0 = 1 once decided. budget: T = MissionTime.left_undone with the steps left (steps - steps
    already planned)."""

    def __init__(self, lat: Lattice, rates: SensorRates, mh: MHConfig, rngs, order_rng, range_,
                 overlap: bool, steps: int, stride: int = 1, tie_eps: float = 1e-4, seed=0):
        from mh_dec_mcts.planning.planners import GreedyIG

        self.lat, self.rates, self.mh, self.stride = lat, rates, mh, stride
        self.g = GreedyIG(lat, rates, tie_eps, stride)
        self.rngs, self.order_rng, self.range, self.overlap = rngs, order_rng, range_, overlap
        self.tie_eps, self.steps, self.t = tie_eps, steps, 0
        self.rng = np.random.default_rng(seed)  # HL tree only
        lam = look_rate(lat, rates, stride) if mh.rate == "auto" else float(mh.rate)
        if mh.unseen is not None or mh.work != "floor" or mh.deadline or mh.guided:  # TEMPORARY (strip study)
            raise ValueError("MHConfig.unseen / work / deadline are for mhmcts only")
        self.T = MissionTime(Regions(lat, stride, mh.tile), lam, mh.done_entropy)
        self.hl_trees: dict[int, RegionTree] = {}
        self.last_hl: list[Order | None] = []
        self.g2_changed: list[float] = []  # per step: share of UAVs whose move g2 changed (vs IG / IGd)

    def plan(self, beliefs, poses, nbrs) -> list[str]:
        from mh_dec_mcts.comms.network import neighbours
        from mh_dec_mcts.planning.planners import iou, pick_best

        lat, n, w = self.lat, len(poses), self.mh.g2_weight
        budget = float(self.steps - self.t) if self.mh.budget else None
        self.t += 1
        scores = [self.g.scores(beliefs[a], poses[a]) for a in range(n)]
        actions = [pick_best(scores[a], self.rngs[a], self.tie_eps) for a in range(n)]  # IG pass
        if not w and not (self.overlap and n > 1):
            return actions  # IG
        predicted, decided = list(poses), [False] * n
        actions = ["hover"] * n
        self.last_hl = [None] * n
        changed = 0
        for a in (self.order_rng.permutation(n) if n > 1 else [0]):
            mates = neighbours(predicted, self.range)[a] if n > 1 else []
            if self.overlap and n > 1:
                for nb in mates:
                    nb_fp = lat.footprint(predicted[nb])
                    for act in scores[a]:
                        scores[a][act] *= 1.0 - iou(nb_fp, lat.footprint(lat.step(poses[a], act)))
            ig_best = max(scores[a].values())
            if w:
                others = [(int(decided[j]), (predicted[j].ix, predicted[j].iy)) for j in mates]
                g2 = self._g2(a, beliefs[a], poses[a], others, budget)
                scores[a] = {act: v + w * self.T.lam * g2[act] for act, v in scores[a].items()}
                ig = {act: v - w * self.T.lam * g2[act] for act, v in scores[a].items()}
            actions[a] = pick_best(scores[a], self.rngs[a], self.tie_eps)
            if w and ig[actions[a]] < ig_best - self.tie_eps:
                changed += 1  # not a move IG (IGd) alone would have taken
            predicted[a], decided[a] = lat.step(poses[a], actions[a]), True
        if w:
            self.g2_changed.append(changed / n)
        return actions

    def _g2(self, r: int, belief, pose: Pose, others: list[Robot], budget) -> dict[str, float]:
        """T[stay] - T[move] per admissible move of UAV r (steps)."""
        s, T, lat = self.stride, self.T, self.lat
        base = np.ascontiguousarray(belief[::s, ::s], dtype=float)
        open_ = T.open(base)
        if not open_:
            return {a: 0.0 for a in lat.admissible(pose)}
        E = T.reg.entropy(base)
        mine = self._order(r, open_, E, pose, others, budget)
        orders = [mine] + [None] * len(others)
        t_stay = T(E, open_, [(0, (pose.ix, pose.iy))] + others, orders, budget)
        label = T.reg.label.reshape(base.shape)
        out = {}
        for a in lat.admissible(pose):
            q = lat.step(pose, a)
            i0, i1, j0, j1 = (-(-v // s) for v in lat.footprint(q))
            s0, s1 = self.rates.at(q.k)
            cells = base[i0:i1, j0:j1]
            pz1 = s0 + (1.0 - s0 - s1) * cells
            ig = binary_entropy(pz1) - (1 - cells) * binary_entropy(s0) - cells * binary_entropy(s1)
            drop = np.bincount(label[i0:i1, j0:j1].ravel(), weights=ig.ravel(), minlength=T.reg.n) * s * s
            out[a] = t_stay - T(E - drop, open_, [(1, (q.ix, q.iy))] + others, orders, budget)
        return out

    def _order(self, r: int, open_, E, pose: Pose, others: list[Robot], budget) -> Order | None:
        """UAV r's region order: its HL tree (kept while regions only close), grown by hl_rollouts
        rollouts against the neighbours (nearest-first); None without HLP."""
        mh = self.mh
        if not mh.hl_rollouts:
            return None
        tree = self.hl_trees.get(r)
        if tree is None or not open_ <= tree.key or len(open_) < mh.hl_rebuild * len(tree.key):
            tree = self.hl_trees[r] = RegionTree(open_, mh.hl_gamma, mh.hl_cp)
        else:
            tree.close(open_)
        me = (0, (pose.ix, pose.iy))
        nones = [None] * len(others)
        t_null = self.T(E, open_, [me] + others, [None] + nones, budget)
        reg = self.T.reg if mh.hl_rollout == "nearest" else None
        for _ in range(mh.hl_rollouts):
            node = tree.select_expand(self.rng)
            order = tree.complete(node, self.rng, reg, me[1])
            if not node.seq:
                node.seq = order
            tree.backprop(node, mh.g2_weight * self.T.lam * (t_null - self.T(E, open_, [me] + others,
                                                                               [order] + nones, budget)))
        self.last_hl[r] = tree.exploit_sequence() or None
        return self.last_hl[r]


def make_mh_mcts(cfg: dict, sc) -> MHMCTS:
    """MH-MCTS for a scenario: low-level settings from `mcts`, the rest from `mh`; planning rng
    seeded from the run (and mcts.planner_seed), as Dec-MCTS in planners.make_planner."""
    c = DecMCTSConfig(**cfg.get("mcts", {}))
    pl = MHMCTS(sc.lattice, sc.rates, c, MHConfig(**cfg.get("mh", {})), planning_seed(sc.run_seed, c.planner_seed))
    pl.steps = int(cfg.get("run", {}).get("steps", 0)) or None  # TEMPORARY (strip study): for MHConfig.deadline
    return pl


def planning_seed(run_seed: int, planner_seed: int) -> list[int]:
    """Seed of a tree planner's own generator: [run_seed, 7] (planner_seed 0, as always), else
    [run_seed, 7, planner_seed]."""
    return [run_seed, 7] if not planner_seed else [run_seed, 7, planner_seed]


def split_overrides(over: dict) -> tuple[dict, dict]:
    """Overrides of a planner spec such as "mhmcts:horizon=4,tile=12.5" -> (mcts, mh): keys of
    MHConfig go to the config section `mh`, the rest (low-level Dec-MCTS settings) to `mcts`."""
    mh_keys = set(MHConfig.__dataclass_fields__)
    return ({k: v for k, v in over.items() if k not in mh_keys},
            {k: v for k, v in over.items() if k in mh_keys})
