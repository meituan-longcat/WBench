"""Session scripts: closed motion blocks composed into long navigation sessions.

Every block except `roam` ends at the pose it started from, so the camera is
back at the anchor view at each `hold`, and revisit pairs follow from the
commanded trajectory alone (see trajectory.revisit_pairs). All durations are
whole multiples of STEP.

Blocks close only through inverse controls held for the same time (retrace a
path backwards, look away and back). Closure therefore does not depend on the
model's turn rate or walking speed, which key-conditioned models fix internally:
a model only has to be consistent with itself, and every model is asked to
revisit the same views at the same times.

Exploration is drawn from parameterized motion primitives (walks at varying
speed, arcs, orbits, turns, glances, tilts, strafes), so rates, radii and
durations are continuous rather than a fixed key vocabulary. Every component
stays within [-1, 1] of the canonical magnitude, which a key-conditioned model
can execute by holding a key for a fraction of the time, and above the rates
the control metric can resolve.

Walking stays inside the scene's free space (Room): within a radius set by how open the first frame is,
and short of the first obstacle seen in that frame. The room steers the drawn primitives rather than
replacing them, so the mix of motions stays that of exploration without walls. Of a primitive and its
mirror image, the one leaving more open space ahead is walked. One that fits neither way is walked
slower, down to the slowest drawn speed, or else after the smallest turn towards open space that lets it
fit, and such a turn stands in for the turns drawn next. Only a primitive that fits in none of these ways
is redrawn.
"""
from typing import Callable, Dict, List, Tuple

import numpy as np

from .trajectory import _advance
from .actions import ACTIONS, PITCH_RATE, SPEED, STEP, YAW_RATE, Action, parse

Path = List[Tuple[Action, float]]

TIERS = {"L1": 60, "L2": 180, "L3": 300, "L4": 600, "L5": 1200, "L6": 2400, "H": 3600}
# Seconds between consecutive anchor checkpoints of an excursion session; sums to duration - HOLD.
EXCURSION_GAPS = {
    "L1": [14, 14, 30],
    "L2": [14, 28, 46, 90],
    "L3": [28, 30, 60, 60, 120],
    "L4": [28, 30, 60, 120, 60, 300],
    "L5": [28, 30, 60, 120, 300, 660],
    "L6": [28, 30, 60, 120, 300, 600, 1260],
    "H": [28, 30, 60, 120, 300, 600, 1200, 1260],
}
HOLD = 2
SHUTTLE = (8, 15)  # seconds of the path a shuttle session walks out and back
SPEEDS = (0.4, 1.0)  # walking speed, multiples of SPEED
RATES = (0.4, 1.0)   # turn and tilt rate, multiples of YAW_RATE / PITCH_RATE
NOOP = ACTIONS["noop"]
MARGIN = 0.5           # metres kept between the camera and the first obstacle
RADIUS = (4.0, 25.0)   # metres: bounds of the walking radius around the anchor
TRIES = 20             # draws of a primitive before falling back to a turn in place
CHECK = 0.1            # seconds between room checks along a path
SLOWER = 3             # slower speeds tried for a primitive that leaves the room
HEADINGS = range(15, 181, 15)  # degrees of the turns tried before such a primitive, made at the full rate


class Room:
    """Where the camera may walk: within `radius` of the anchor, and short of the first obstacle seen
    in the first frame. `clearance` (metres) is the free horizontal range at each `bearing` (degrees,
    right positive) across the first frame (tools/scene_clearance.py)."""

    def __init__(self, bearing: np.ndarray, clearance: np.ndarray, hfov: float):
        self.bearing, self.clearance, self.half = bearing, clearance - MARGIN, hfov / 2
        self.radius = float(np.clip(1.5 * np.median(clearance), *RADIUS))

    def admits(self, pos: np.ndarray) -> bool:
        r = np.hypot(pos[0], pos[2])
        b = np.degrees(np.arctan2(pos[0], pos[2]))
        return r <= self.radius and (r < 1e-6 or abs(b) >= self.half or r <= np.interp(b, self.bearing, self.clearance))


def _ahead(state, room: Room) -> float:
    """Metres the camera could walk straight on from `state` before leaving the room, to within MARGIN."""
    pos, yaw, _ = state
    heading = np.array([np.sin(yaw), 0.0, np.cos(yaw)])
    reach = 0.0
    while room.admits(pos + (reach + MARGIN) * heading):
        reach += MARGIN
    return reach


def _follow(state, path: Path, room: Room):
    """State after `path`, or None if the camera leaves the room on the way."""
    pos, yaw, pitch = state
    for a, sec in path:
        for _ in range(round(sec / CHECK)):
            pos, yaw, pitch = _advance(pos, yaw, pitch, a, CHECK)
            if not room.admits(pos):
                return None
    return pos, yaw, pitch


def _grid(seconds: float) -> float:
    """Round to the control grid, at least one step."""
    return max(STEP, round(seconds / STEP) * STEP)


def _sign(rng) -> int:
    return 1 if rng.integers(2) else -1


def _walk(rng) -> Path:
    v = rng.uniform(*SPEEDS)
    seconds = rng.uniform(15, 30) if rng.random() < 0.15 else rng.uniform(2, 10)  # occasional long cruise
    return [(Action(fwd=v), _grid(seconds))]


def _back(rng) -> Path:
    return [(Action(fwd=-rng.uniform(*SPEEDS)), _grid(rng.uniform(2, 5)))]


def _strafe(rng) -> Path:
    return [(Action(right=_sign(rng) * rng.uniform(*SPEEDS)), _grid(rng.uniform(1.5, 4)))]


def _turn(rng) -> Path:
    r = rng.uniform(*RATES)
    return [(Action(yaw=_sign(rng) * r), _grid(rng.uniform(20, 120) / (YAW_RATE * r)))]


def _arc(rng) -> Path:
    return [(Action(fwd=rng.uniform(*SPEEDS), yaw=_sign(rng) * rng.uniform(*RATES)), _grid(rng.uniform(2, 8)))]


def _orbit(rng) -> Path:
    """Strafe around a point while turning to keep facing it."""
    v = rng.uniform(SPEEDS[0], 0.8)
    radius = rng.uniform(max(2.0, np.degrees(v * SPEED) / YAW_RATE / RATES[1]), 6.0)  # turn rate stays <= RATES[1]
    s = _sign(rng)
    return [(Action(right=s * v, yaw=-s * np.degrees(v * SPEED / radius) / YAW_RATE), _grid(rng.uniform(3, 10)))]


def _glance(rng) -> Path:
    """Walk while the view turns aside and back."""
    v, r, s = rng.uniform(*SPEEDS), rng.uniform(*RATES), _sign(rng)
    sec = _grid(rng.uniform(1, 3))
    return [(Action(fwd=v, yaw=s * r), sec), (Action(fwd=v), _grid(rng.uniform(0.5, 2))), (Action(fwd=v, yaw=-s * r), sec)]


def _tilt(rng) -> Path:
    """Look up or down by at most 30 degrees, walk or wait, and look back."""
    r, s = rng.uniform(*RATES), _sign(rng)
    sec = _grid(rng.uniform(10, 30) / (PITCH_RATE * r))
    middle = Action(fwd=rng.uniform(*SPEEDS)) if rng.integers(2) else NOOP
    return [(Action(pitch=s * r), sec), (middle, _grid(rng.uniform(1, 3))), (Action(pitch=-s * r), sec)]


def _vary(rng) -> Path:
    """Speed up or slow down in half-second steps."""
    a, b = rng.uniform(*SPEEDS, size=2)
    return [(Action(fwd=v), STEP) for v in np.linspace(a, b, int(rng.integers(4, 13)))]


def _pause(rng) -> Path:
    return [(NOOP, _grid(rng.uniform(0.5, 2)))]


# primitive, sampling weight
PRIMITIVES: List[Tuple[Callable, float]] = [
    (_walk, 3.0), (_arc, 2.0), (_turn, 1.5), (_orbit, 1.0), (_glance, 1.0), (_tilt, 1.0),
    (_vary, 1.0), (_strafe, 0.7), (_back, 0.5), (_pause, 0.3),
]


def _truncate(path: Path, seconds: float) -> Path:
    out: Path = []
    for a, sec in path:
        if seconds <= 0:
            break
        out.append((a, min(sec, seconds)))
        seconds -= out[-1][1]
    return out


def _mirror(path: Path) -> Path:
    """The same motion to the other side."""
    return [(Action(a.fwd, -a.right, a.up, -a.yaw, a.pitch), sec) for a, sec in path]


def _slow(path: Path, f: float) -> Path:
    """The same motion walked `f` times as fast; turns keep their rate."""
    return [(Action(f * a.fwd, f * a.right, f * a.up, a.yaw, a.pitch), sec) for a, sec in path]


def _fit(rng, state, piece: Path, seconds: float, room: Room):
    """The closest motion to `piece` that stays in the room from `state`, as (path, end state, seconds of
    turning added), or None. Of the piece and its mirror image, the one leaving more open space ahead;
    failing both, either walked slower down to SPEEDS[0]; failing that, any of these after the smallest
    turn, either way, that lets it fit, cut to `seconds`."""
    pair = [piece, _mirror(piece)]
    fits = [(p, end) for p in pair for end in [_follow(state, p, room)] if end is not None]
    if fits:
        return (*max(fits, key=lambda fit: _ahead(fit[1], room)), 0.0)
    speed = min(np.linalg.norm([a.fwd, a.right, a.up]) for a, _ in piece if (a.fwd, a.right, a.up) != (0, 0, 0))
    same = pair + [_slow(p, f) for f in np.linspace(1, SPEEDS[0] / speed, SLOWER + 1)[1:] for p in pair]
    for p in same[2:]:
        end = _follow(state, p, room)
        if end is not None:
            return p, end, 0.0
    s = _sign(rng)
    for deg in HEADINGS:
        for side in (s, -s):
            turn = (Action(yaw=side * RATES[1]), _grid(deg / (YAW_RATE * RATES[1])))
            for p in same:
                path = _truncate([turn] + p, seconds)
                end = _follow(state, path, room)
                if end is not None:
                    return path, end, path[0][1]
    return None


def _inside(state, paths, room: Room):
    """The first of `paths` that stays in the room from `state`, and the state it ends at; None if none does."""
    for path in paths:
        end = _follow(state, path, room)
        if end is not None:
            return path, end
    return None


def explore(rng, seconds: float, room: Room, start=None) -> Path:
    """Primitives of exactly `seconds` from the anchor (or from the state `start`, as _follow returns it), inside the
    room, rarely the same primitive twice in a row. A drawn turn is skipped while the room has already turned the camera
    for longer."""
    weights = np.array([w for _, w in PRIMITIVES])
    path: Path = []
    prev, state, forced = None, (np.zeros(3), 0.0, 0.0) if start is None else start, 0.0
    while seconds > 0:
        p = weights.copy()
        if prev is not None:
            p[prev] = 0
        for _ in range(TRIES):
            k = int(rng.choice(len(PRIMITIVES), p=p / p.sum()))
            piece = _truncate(PRIMITIVES[k][0](rng), seconds)
            if PRIMITIVES[k][0] is _turn and forced > 0:
                forced -= sum(sec for _, sec in piece)
                continue
            fit = _fit(rng, state, piece, seconds, room)
            if fit is not None:
                break
        else:  # a turn in place always stays in the room
            k, piece = None, _truncate(_turn(rng), seconds)
            fit = piece, _follow(state, piece, room), 0.0
        piece, state, turned = fit
        prev, forced = k, forced + turned
        path += piece
        seconds -= sum(sec for _, sec in piece)
    return path


def rewind(path: Path) -> Path:
    """Undo `path` step by step: the camera retraces every pose backwards."""
    return [(-a, sec) for a, sec in reversed(path)]


def look(rng, seconds: float) -> Path:
    """Look away by 60 to 180 degrees (or tilt by 20 to 30), wait, look back."""
    r = rng.uniform(*RATES)
    if rng.random() < 0.2:
        a, sweep = Action(pitch=_sign(rng) * r), _grid(rng.uniform(20, 30) / (PITCH_RATE * r))
    else:
        a, sweep = Action(yaw=_sign(rng) * r), _grid(rng.uniform(60, 180) / (YAW_RATE * r))
    sweep = min(sweep, np.floor((seconds - 1) / 2 / STEP) * STEP)  # wait at least one second
    return [(a, sweep), (NOOP, seconds - 2 * sweep), (-a, sweep)]


def _hold(seconds: float = HOLD) -> Dict:
    return {"kind": "hold", "path": [(NOOP, seconds)]}


def _excursion(rng, seconds: float, room: Room) -> Dict:
    """A closed block of exactly `seconds` (even)."""
    if rng.integers(2):
        out = explore(rng, seconds / 2, room)
        return {"kind": "rewind", "path": out + rewind(out)}
    return {"kind": "look", "path": look(rng, seconds)}


def roam(rng, tier: str, room: Room) -> List[Dict]:
    return [_hold(), {"kind": "roam", "path": explore(rng, TIERS[tier] - 2 * HOLD, room)}, _hold()]


def retrace(rng, tier: str, room: Room) -> List[Dict]:
    out = explore(rng, (TIERS[tier] - 3 * HOLD) / 2, room)
    return [_hold(), {"kind": "rewind", "path": out + rewind(out)}, _hold(2 * HOLD)]


def excursion(rng, tier: str, room: Room) -> List[Dict]:
    blocks = [_hold()]
    for gap in EXCURSION_GAPS[tier]:
        blocks += [_excursion(rng, gap - HOLD, room), _hold()]
    return blocks


def shuttle(rng, tier: str, room: Room) -> List[Dict]:
    """Walk the same short path out and back again and again."""
    out = explore(rng, int(rng.integers(SHUTTLE[0], SHUTTLE[1] + 1)), room)
    period = 2 * sum(sec for _, sec in out) + HOLD
    laps = int((TIERS[tier] - HOLD) // period)
    blocks = [_hold(TIERS[tier] - laps * period)]
    for _ in range(laps):
        blocks += [{"kind": "shuttle", "path": out + rewind(out)}, _hold()]
    return blocks


def _jolt(rng) -> Action:
    """A random control of one or two components at 0.5 to 1 of their canonical magnitude."""
    names = ["fwd", "right", "yaw", "pitch"]
    picked = rng.choice(len(names), size=int(rng.integers(1, 3)), replace=False)
    return Action(**{names[i]: _sign(rng) * rng.uniform(0.5, 1.0) for i in picked})


def stress(rng, tier: str, room: Room) -> List[Dict]:
    """Abrupt 0.5-1.5 s controls inside the room, each burst immediately undone. A control that would leave
    the room walks the other way instead, and is redrawn only if that leaves the room too."""
    burst = 14
    bursts = (TIERS[tier] - HOLD) // (burst + HOLD)
    blocks = [_hold(TIERS[tier] - bursts * (burst + HOLD))]
    for _ in range(bursts):
        out: Path = []
        state = (np.zeros(3), 0.0, 0.0)
        while sum(sec for _, sec in out) < burst / 2:
            for _ in range(TRIES):
                a, sec = _jolt(rng), _grid(rng.uniform(0.5, 1.5))
                fit = _inside(state, [[(a, sec)], [(Action(-a.fwd, -a.right, -a.up, a.yaw, a.pitch), sec)]], room)
                if fit is not None:
                    break
            else:
                piece = [(Action(yaw=_sign(rng) * rng.uniform(0.5, 1.0)), _grid(rng.uniform(0.5, 1.5)))]
                fit = piece, _follow(state, piece, room)
            piece, state = fit
            out += piece
        out = _truncate(out, burst / 2)
        blocks += [{"kind": "stress", "path": out + rewind(out)}, _hold()]
    return blocks


# primitives that carry a journey on, and how a journey splits its epochs
FORWARD: List[Tuple[Callable, float]] = [(_walk, 3.0), (_arc, 1.5), (_vary, 1.0), (_glance, 1.0), (_tilt, 0.7), (_pause, 0.2)]
LEG = (15, 30)         # seconds walked between consecutive anchors
LOOK_AT_ANCHOR = 0.5   # share of anchors where the view turns away and back
BACK = (0.3, 0.6)      # share of an epoch's walking that is walked back before the journey branches off
BRANCH = (45, 135)     # degrees of the turn onto a new branch


def _end(state, path: Path):
    pos, yaw, pitch = state
    for a, sec in path:
        pos, yaw, pitch = _advance(pos, yaw, pitch, a, sec)
    return pos, yaw, pitch


def _onward(rng, state, target: float, seconds: float) -> Path:
    """Forward primitives of exactly `seconds`, each walked to the side that keeps the heading nearer `target`."""
    weights = np.array([w for _, w in FORWARD])
    path: Path = []
    while seconds > 0:
        piece = _truncate(FORWARD[int(rng.choice(len(FORWARD), p=weights / weights.sum()))][0](rng), seconds)
        piece = max([piece, _mirror(piece)], key=lambda p: np.cos(_end(state, p)[1] - target))
        state = _end(state, piece)
        path += piece
        seconds -= sum(sec for _, sec in piece)
    return path


def journey(rng, tier: str, room: Room) -> List[Dict]:
    """Travel far from the first frame. The camera sets off towards the most open direction of the first frame and
    walks on from anchor to anchor, at some anchors looking away and back. Each epoch (EXCURSION_GAPS, so epochs grow
    over the session) ends by walking part of the way back, over gaps up to the epoch's length, and branching off
    from there by a turn away from the start. Only the first steps lie in the free space of the first frame; beyond
    it the camera walks through what the model generates."""
    state = (np.zeros(3), 0.0, 0.0)
    target = float(np.radians(room.bearing[np.argmax(room.clearance)]))
    blocks = [_hold()]
    turn = _grid(abs(np.degrees(target)) / YAW_RATE)  # at the full rate
    first = [(Action(yaw=float(np.sign(target))), turn)] if abs(np.degrees(target)) >= YAW_RATE * STEP else []
    walked: Path = []  # walking since the last branch point, which the way back retraces
    for k, gap in enumerate(EXCURSION_GAPS[tier]):
        left = float(gap) - (HOLD if k == len(EXCURSION_GAPS[tier]) - 1 else 0)  # the session ends with a hold
        if k == 0 and first:
            blocks.append({"kind": "turn", "path": first})
            state, left = _end(state, first), left - turn
            target = state[1]
        back_share = rng.uniform(*BACK)
        out = _grid(left / (1 + back_share))
        while out >= 1:
            leg = _onward(rng, state, target, min(out, _grid(rng.uniform(*LEG))))
            blocks.append({"kind": "walk", "path": leg})
            state, walked = _end(state, leg), walked + leg
            out, left = out - sum(sec for _, sec in leg), left - sum(sec for _, sec in leg)
            look_sec = _grid(rng.uniform(8, 16))
            if rng.random() < LOOK_AT_ANCHOR and look_sec <= out:
                blocks.append({"kind": "look", "path": look(rng, look_sec)})
                out, left = out - look_sec, left - look_sec
        span = sum(sec for _, sec in walked)
        back = _truncate(rewind(walked), min(_grid(back_share * span), left))
        blocks.append({"kind": "back", "path": back})
        state, left = _end(state, back), left - sum(sec for _, sec in back)
        walked = _truncate(walked, span - sum(sec for _, sec in back))
        r = rng.uniform(*RATES)
        branch = _truncate([(Action(yaw=r), _grid(rng.uniform(*BRANCH) / (YAW_RATE * r)))], left)
        if branch:
            away = np.arctan2(state[0][0], state[0][2])  # bearing of the current position from the start
            branch = max([branch, _mirror(branch)], key=lambda p: np.cos(_end(state, p)[1] - away))
            blocks.append({"kind": "branch", "path": branch})
            state, left = _end(state, branch), left - sum(sec for _, sec in branch)
            target, walked = state[1], []
        if left > 0:
            leg = _onward(rng, state, target, left)
            blocks.append({"kind": "walk", "path": leg})
            state, walked = _end(state, leg), walked + leg
    blocks.append(_hold())
    return blocks


SESSION_TYPES = {"roam": roam, "retrace": retrace, "excursion": excursion, "shuttle": shuttle, "stress": stress,
                 "journey": journey}


def build_session(session_type: str, tier: str, seed: int, room: Room) -> List[Dict]:
    """WBench-style interactions: one navigation turn per held control."""
    blocks = SESSION_TYPES[session_type](np.random.default_rng(seed), tier, room)
    return [
        {"turn": turn, "type": "navigation", "action": a.to_json(), "duration": float(sec), "block": b, "kind": block["kind"]}
        for turn, (b, block, a, sec) in enumerate(
            (b, block, a, sec) for b, block in enumerate(blocks) for a, sec in block["path"]
        )
    ]


def timeline(interactions: List[Dict]) -> Path:
    return [(parse(it["action"]), it["duration"]) for it in interactions]
