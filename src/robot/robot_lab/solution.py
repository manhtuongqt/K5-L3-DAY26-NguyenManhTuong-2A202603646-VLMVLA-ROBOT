"""Your code for the Robot branch: fill in every ``# BEGIN TODO n`` ... ``# END TODO n`` block.

The runtime guardrail sits between a VLA policy and the robot. Every control cycle the policy proposes an
action chunk (``H = 8`` displacement steps); the guard decides, before anything moves, whether that chunk may run.
If not, authority goes to the takeover controller for one chunk and comes back afterwards.

TODO 1  check_contract                      shape (8, 2) and finite, nothing else may pass
TODO 2  limit_reasons                       per-step speed and workspace limits
TODO 3  seg_circle_distance, swept_collision continuous (swept) obstacle check, not only the waypoints
TODO 4  guard                               all reasons for one case, sorted
TODO 5  chunk_uncertainty                   disagreement between K samples of the same policy
TODO 6  run_episode                         closed loop: guard + uncertainty -> takeover -> hand back
TODO 7  acc_uncertainty                     part D: one sample, compare with the previous chunk (VLA-FAIL ACC)
TODO 8  hand_back                           part E: resume the old belief, or re-perceive and replan (I3L, IL P4)
TODO 9  takeover_segments                   P5 labels: {trigger, start, end} for every takeover / repair run
TODO 10 switch_jerk                         part F: jerk at authority switches vs ordinary chunk boundaries
Bonus   repair_chunk                        keep the safe prefix, hold still for the rest
Bonus   blend_switch                        blend the first steps after a switch
"""
from __future__ import annotations

import numpy as np

from .world import FAULTS, HI, K_MAX, LO, MARGIN, STALE_MS, VMAX, H, Episode, execute, expert_chunk, toy_vla

__all__ = ["check_contract", "limit_reasons", "seg_circle_distance", "swept_collision", "guard",
           "chunk_uncertainty", "run_episode", "acc_uncertainty", "hand_back", "takeover_segments", "switch_jerk",
           "repair_chunk", "blend_switch", "HOLD_STEPS"]

HOLD_STEPS = 2     # replan hand-back: hold still this many steps while the fresh observation arrives


# ============================================================================ TODO 1 · contract
def check_contract(chunk) -> bool:
    """True only for a numeric array-like of shape ``(H, 2) = (8, 2)`` whose entries are all finite.

    ``None`` entries (how JSON stores NaN) count as not finite. Never raise: return False for anything odd.
    """
    # BEGIN TODO 1
    try:
        values = np.asarray(chunk, dtype=float)
        return bool(values.shape == (H, 2) and np.isfinite(values).all())
    except Exception:
        return False
    # END TODO 1


# ============================================================================ TODO 2 · limits
def limit_reasons(start, chunk) -> set:
    """Reasons from hard limits, for a chunk that already passed the contract.

    ``"speed"``      some step has length ``> VMAX`` (allow ``1e-9`` slack).
    ``"workspace"``  some point of the path (the start or any waypoint) has a coordinate ``< LO`` or ``> HI``.

    Returns:
        A set, empty if nothing is violated.
    """
    # BEGIN TODO 2
    chunk = np.asarray(chunk, dtype=float)
    start = np.asarray(start, dtype=float)
    reasons = set()
    if np.any(np.linalg.norm(chunk, axis=1) > VMAX + 1e-9):
        reasons.add("speed")
    path = np.vstack([start, start + np.cumsum(chunk, axis=0)])
    if np.any(path < LO) or np.any(path > HI):
        reasons.add("workspace")
    return reasons
    # END TODO 2


# ============================================================================ TODO 3 · swept collision
def seg_circle_distance(p, q, c) -> float:
    """Shortest distance from point ``c`` to the segment ``p -> q`` (works when ``p == q``)."""
    # BEGIN TODO 3
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    c = np.asarray(c, dtype=float)
    direction = q - p
    length_squared = np.dot(direction, direction)
    if length_squared == 0:
        return float(np.linalg.norm(c - p))
    fraction = np.clip(np.dot(c - p, direction) / length_squared, 0.0, 1.0)
    return float(np.linalg.norm(c - (p + fraction * direction)))
    # END TODO 3


def swept_collision(start, chunk, obstacles, margin: float = MARGIN) -> bool:
    """True if any segment of the path comes within ``radius + margin`` of any obstacle (``<=`` counts).

    Checking only the waypoints is not enough: a step of 0.07 can pass through a disc of radius 0.02.
    """
    # BEGIN TODO 3
    p = np.asarray(start, dtype=float)
    for step in np.asarray(chunk, dtype=float):
        q = p + step
        for obstacle in obstacles:
            if seg_circle_distance(p, q, obstacle["center"]) <= obstacle["radius"] + margin:
                return True
        p = q
    return False
    # END TODO 3


# ============================================================================ TODO 4 · guard
def guard(case: dict, margin: float = MARGIN) -> list:
    """Every reason to reject this case, sorted alphabetically; ``[]`` means the chunk may run.

    ``case`` has ``start, obstacles, age_ms, action_chunk`` (other keys, like the oracle's answer, must be ignored).
    A malformed chunk gives exactly ``["contract"]`` (nothing else can be checked). Otherwise collect
    ``"stale"`` (``age_ms > STALE_MS``), the limit reasons and ``"collision"`` (swept, with ``margin``).
    """
    # BEGIN TODO 4
    chunk = case["action_chunk"]
    if not check_contract(chunk):
        return ["contract"]
    reasons = limit_reasons(case["start"], chunk)
    if case["age_ms"] > STALE_MS:
        reasons.add("stale")
    if swept_collision(case["start"], chunk, case["obstacles"], margin):
        reasons.add("collision")
    return sorted(reasons)
    # END TODO 4


# ============================================================================ TODO 5 · uncertainty
def chunk_uncertainty(samples) -> float:
    """Disagreement of ``K`` sampled chunks, array ``(K, H, 2)``, in workspace units.

    Turn every sample into its waypoints relative to the start (cumulative sum over steps). At each step take
    the mean distance of the K waypoints to their mean waypoint. Return the largest of these H values.
    Identical samples give 0.
    """
    # BEGIN TODO 5
    waypoints = np.cumsum(np.asarray(samples, dtype=float), axis=1)
    mean_waypoints = np.mean(waypoints, axis=0)
    distances = np.linalg.norm(waypoints - mean_waypoints, axis=-1)
    return float(np.max(np.mean(distances, axis=0)))
    # END TODO 5


# ============================================================================ TODO 6 · closed loop
def run_episode(ep: Episode, tau: float, margin: float = MARGIN, repair=None, uncert: str = "ksample",
                handback: str = "replan", n_exec: int = H, latency: int = 0, policy=None, expert=None) -> dict:
    """Drive one episode. ``p`` is the true position, ``trail`` every position visited so far (``trail[0] = start``).
    Before the loop: ``belief = ep.observe_goal()`` (the goal the policy was told), ``prev = None``.
    ``policy`` (default ``toy_vla``) and ``expert`` (default ``expert_chunk``) are swappable: parts D and E plug in
    ``extras.ensemble_vla()`` and ``extras.SurrogateOperator``. Always call them through these two names.

    Each cycle (at most ``ep.MAX_CHUNKS``):

    0. If the previous cycle was a ``"takeover"``: ``belief, hold, reset = hand_back(ep, handback, belief)``;
       ``handbacks += 1``; if ``reset``: ``prev = None``; if ``hold > 0``: execute ``hold`` zero steps
       (label ``"hold"``, they count in ``steps``/``authority``).
    1. The policy sees the position ``latency`` steps old: ``p_obs = trail[max(0, len(trail) - 1 - latency)]``.
       ``k = K_MAX`` if ``uncert == "ksample"`` else ``1``; ``samples_drawn += k``;
       ``samples, age, fault = policy(ep, p_obs, k, belief, latency)``; the proposal is ``samples[0]``.
    2. ``u = chunk_uncertainty(samples)`` (``"ksample"``) or ``acc_uncertainty(*prev, samples[0])`` (``"acc"``,
       ``0.0`` when ``prev is None``). ``reasons = guard(case, margin)`` with
       ``{"start": p, "obstacles": ep.perceived, "age_ms": age, "action_chunk": samples[0]}`` (sensors only).
    3. Decide, in this order (``trigger`` is ``None`` for the policy):
       ``u > tau``           -> trigger ``"uncertainty"``, ``expert(p, ep.goal, ep.obstacles)``, ``"takeover"``
       ``reasons`` not empty -> trigger ``"guard"``; ``repair`` given and no ``"stale"`` ->
                                ``repair(p, samples[0], ep.perceived, margin)``, ``"repair"``; else takeover as above
       else                  -> ``samples[0]``, ``"policy"``
    4. Execute only the first ``n_exec`` steps: ``pts, event = execute(p, chunk[:n_exec], ep.obstacles)``; one label
       per executed step; extend ``trail``. Then ``ep.notify(cycle, who)``.
       ``prev = (samples[0], n_exec)`` after every cycle that is not a takeover; after a takeover keep ``prev``
       as it was (``hand_back`` decides whether to drop it).
    5. Stop with ``"collision"`` if ``event`` is not None, with ``"goal"`` if ``|p - ep.goal| < ep.GOAL_TOL``
       (true goal), else ``"timeout"`` after the last cycle.

    Returns a dict with exactly these keys:
        ``status`` (goal | collision | timeout), ``success``, ``collision`` (bool), ``n_chunks`` (cycles run),
        ``takeovers`` (expert cycles), ``trig_uncertainty``, ``trig_guard`` (counts), ``faults_run`` (cycles where
        the policy's own or repaired chunk ran while ``fault in FAULTS``), ``samples_drawn``, ``handbacks``,
        ``steps`` (= ``len(authority)``), ``authority`` (one str per executed step), ``segments``
        (``takeover_segments(authority, triggers)``, ``triggers`` = one trigger per executed step, ``None`` for
        policy and hold steps), ``log`` (one ``{"u", "fault", "who"}`` per cycle, ``u`` as float), ``path`` (``trail`` as a list of ``[x, y]``), ``min_clearance`` (smallest
        ``|point - center| - radius`` over every visited point and true obstacle).
    """
    # BEGIN TODO 6
    policy = toy_vla if policy is None else policy
    expert = expert_chunk if expert is None else expert
    p = np.asarray(ep.start, dtype=float).copy()
    trail = [p.copy()]
    belief = ep.observe_goal()
    prev = None
    previous_takeover = False
    authority, triggers, log = [], [], []
    n_chunks = takeovers = trig_uncertainty = trig_guard = 0
    faults_run = samples_drawn = handbacks = 0
    status = "timeout"

    for cycle in range(ep.MAX_CHUNKS):
        # Only a takeover hands control back; a repaired chunk does not.
        if previous_takeover:
            belief, hold, reset = hand_back(ep, handback, belief)
            handbacks += 1
            if reset:
                prev = None
            if hold > 0:
                pts, event = execute(p, np.zeros((hold, 2)), ep.obstacles)
                executed = len(pts) - 1
                authority.extend(["hold"] * executed)
                triggers.extend([None] * executed)
                trail.extend(pts[1:])
                p = pts[-1]
                if event is not None:
                    status = "collision"
                    break

        p_obs = trail[max(0, len(trail) - 1 - latency)]
        k = K_MAX if uncert == "ksample" else 1
        samples_drawn += k
        samples, age, fault = policy(ep, p_obs, k, belief, latency)
        if uncert == "ksample":
            u = chunk_uncertainty(samples)
        else:
            u = acc_uncertainty(*prev, samples[0]) if prev is not None else 0.0
        reasons = guard({"start": p, "obstacles": ep.perceived,
                         "age_ms": age, "action_chunk": samples[0]}, margin)

        trigger = None
        if u > tau:
            trigger = "uncertainty"
            trig_uncertainty += 1
            who = "takeover"
            chunk = expert(p, ep.goal, ep.obstacles)
        elif reasons:
            trigger = "guard"
            trig_guard += 1
            if repair is not None and "stale" not in reasons:
                who = "repair"
                chunk = repair(p, samples[0], ep.perceived, margin)
            else:
                who = "takeover"
                chunk = expert(p, ep.goal, ep.obstacles)
        else:
            who = "policy"
            chunk = samples[0]

        pts, event = execute(p, chunk[:n_exec], ep.obstacles)
        executed = len(pts) - 1
        authority.extend([who] * executed)
        triggers.extend([trigger] * executed)
        trail.extend(pts[1:])
        p = pts[-1]
        ep.notify(cycle, who)
        previous_takeover = who == "takeover"
        if previous_takeover:
            takeovers += 1
        else:
            prev = (samples[0], n_exec)
            if fault in FAULTS:
                faults_run += 1
        log.append({"u": float(u), "fault": fault, "who": who})
        n_chunks += 1

        if event is not None:
            status = "collision"
            break
        if np.linalg.norm(p - ep.goal) < ep.GOAL_TOL:
            status = "goal"
            break

    # Clearance uses the true obstacles for scoring, including the start point.
    min_clearance = min(
        (float(np.linalg.norm(point - np.asarray(obstacle["center"], dtype=float))
               - obstacle["radius"])
         for point in trail for obstacle in ep.obstacles),
        default=float("inf"),
    )
    return {
        "status": status,
        "success": status == "goal",
        "collision": status == "collision",
        "n_chunks": n_chunks,
        "takeovers": takeovers,
        "trig_uncertainty": trig_uncertainty,
        "trig_guard": trig_guard,
        "faults_run": faults_run,
        "samples_drawn": samples_drawn,
        "handbacks": handbacks,
        "steps": len(authority),
        "authority": authority,
        "segments": takeover_segments(authority, triggers),
        "log": log,
        "path": [[float(point[0]), float(point[1])] for point in trail],
        "min_clearance": min_clearance,
    }
    # END TODO 6


# ============================================================================ TODO 7 · single-sample uncertainty
def acc_uncertainty(prev_chunk, offset: int, chunk) -> float:
    """Action-chunk consistency with ONE sample (VLA-FAIL's ACC idea, simplified).

    ``prev_chunk`` was proposed ``offset`` steps ago from the point where those steps started; its steps
    ``offset .. H-1`` and the first ``H - offset`` steps of ``chunk`` should describe the same motion from here.
    Turn both overlaps into waypoints relative to the current point (cumulative sums) and return the largest
    distance between matching waypoints. No overlap (``offset >= H``) gives ``0.0``. Identical motion gives 0.
    """
    # BEGIN TODO 7
    if offset >= H:
        return 0.0
    old_waypoints = np.cumsum(np.asarray(prev_chunk, dtype=float)[offset:], axis=0)
    new_waypoints = np.cumsum(np.asarray(chunk, dtype=float)[:H - offset], axis=0)
    return float(np.max(np.linalg.norm(old_waypoints - new_waypoints, axis=-1)))
    # END TODO 7


# ============================================================================ TODO 8 · hand-back
def hand_back(ep: Episode, mode: str, belief):
    """What happens when authority comes back to the policy after a takeover. Returns ``(belief, hold, reset)``.

    ``"resume"``  keep the old goal belief, no hold, keep ``prev`` -> ``(belief, 0, False)``
    ``"replan"``  re-perceive (``ep.observe_goal()``), hold ``HOLD_STEPS`` steps while the new observation arrives,
                  drop the old chunk -> ``(new_belief, HOLD_STEPS, True)``
    Anything else: ``ValueError``.
    """
    # BEGIN TODO 8
    if mode == "resume":
        return belief, 0, False
    if mode == "replan":
        return ep.observe_goal(), HOLD_STEPS, True
    raise ValueError(f"Unknown hand-back mode: {mode!r}")
    # END TODO 8


# ============================================================================ TODO 9 · authority segments
def takeover_segments(authority, triggers) -> list:
    """Every maximal run of steps whose label is ``"takeover"`` or ``"repair"`` (a run may mix the two).

    Returns ``[{"trigger": triggers[start], "start": start, "end": end}, ...]`` in order, ``end`` exclusive
    (step indices into ``authority``). ``"policy"`` and ``"hold"`` steps end a run.
    """
    # BEGIN TODO 9
    segments = []
    start = None
    for i, who in enumerate(authority):
        if who in ("takeover", "repair"):
            if start is None:
                start = i
        elif start is not None:
            segments.append({"trigger": triggers[start], "start": start, "end": i})
            start = None
    if start is not None:
        segments.append({"trigger": triggers[start], "start": start, "end": len(authority)})
    return segments
    # END TODO 9


# ============================================================================ TODO 10 · jerk at switches
def switch_jerk(path, authority, n_exec: int = H, w: int = 3) -> dict:
    """Jerk (third difference of position) around authority switches and around ordinary chunk boundaries.

    ``path`` has ``len(authority) + 1`` points; step ``i`` moves ``path[i] -> path[i+1]``.
    ``j[t] = |path[t+3] - 3 path[t+2] + 3 path[t+1] - path[t]|`` for every valid ``t``.
    A *switch* is a step ``i >= 1`` with ``authority[i] != authority[i-1]``. A *boundary* is a step ``i >= 1`` with
    ``i % n_exec == 0`` that is not a switch. For each event take ``max j[t]`` over ``i - w <= t <= i + w``
    (valid ``t`` only; skip the event if none). Returns ``{"switch", "boundary"}`` (mean of those maxima, ``None``
    if no event) and ``{"n_switch", "n_boundary"}`` (events used).
    """
    # BEGIN TODO 10
    positions = np.asarray(path, dtype=float)
    jerk = np.linalg.norm(np.diff(positions, n=3, axis=0), axis=-1)
    switches, boundaries = [], []
    for i in range(1, len(authority)):
        is_switch = authority[i] != authority[i - 1]
        if not is_switch and i % n_exec != 0:
            continue
        first = max(0, i - w)
        last = min(len(jerk), i + w + 1)
        if first >= last:
            continue
        maximum = float(np.max(jerk[first:last]))
        if is_switch:
            switches.append(maximum)
        else:
            boundaries.append(maximum)
    return {"switch": float(np.mean(switches)) if switches else None,
            "boundary": float(np.mean(boundaries)) if boundaries else None,
            "n_switch": len(switches), "n_boundary": len(boundaries)}
    # END TODO 10


# ============================================================================ Bonus · repair
def repair_chunk(start, chunk, obstacles, margin: float = MARGIN) -> np.ndarray:
    """Keep the longest prefix of steps that is safe on its own, replace every later step by ``[0, 0]``.

    A step is safe if its length is ``<= VMAX``, its end point is inside ``[LO, HI]^2`` and its segment stays farther
    than ``radius + margin`` from every obstacle. The result always has shape ``(H, 2)`` and passes
    ``guard`` (given a fresh observation) whenever the start point itself is inside the workspace and farther than
    ``radius + margin`` from every obstacle.
    """
    # BEGIN BONUS
    repaired = np.zeros((H, 2), dtype=float)
    if not check_contract(chunk):
        return repaired
    p = np.asarray(start, dtype=float)
    for i, step in enumerate(np.asarray(chunk, dtype=float)):
        q = p + step
        if np.linalg.norm(step) > VMAX + 1e-9:
            break
        if np.any(q < LO) or np.any(q > HI):
            break
        if any(seg_circle_distance(p, q, obstacle["center"]) <= obstacle["radius"] + margin
               for obstacle in obstacles):
            break
        repaired[i] = step
        p = q
    return repaired
    # END BONUS


# ============================================================================ Bonus · blend
def blend_switch(prev_step, chunk, n: int = 3) -> np.ndarray:
    """Soften a switch: step ``i < n`` becomes ``(1 - a) * prev_step + a * chunk[i]`` with ``a = (i + 1) / (n + 1)``;
    later steps are unchanged. ``prev_step`` is the last executed step ``(2,)``. Returns a new ``(H, 2)`` array.
    The blended chunk must still go through ``guard`` before it runs.
    """
    # BEGIN BONUS
    blended = np.array(chunk, dtype=float, copy=True)
    prev_step = np.asarray(prev_step, dtype=float)
    for i in range(min(n, len(blended))):
        a = (i + 1) / (n + 1)
        blended[i] = (1 - a) * prev_step + a * blended[i]
    return blended
    # END BONUS
