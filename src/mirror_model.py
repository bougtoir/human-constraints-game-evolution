"""Abstract formal game model G=(S,A,T,s0,U) and horizontal mirror bijection R.

Used in Gate 0C for exact small-board verification of mathematical equivalence
between G and its horizontally mirrored twin G^R, an intentional broken-mirror
negative control, and synthetic biomechanical sensitivity analysis.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Piece:
    owner: int  # +1 (South / first player) or -1 (North / second player)
    kind: str   # "K" (king), "B" (diagonal slider), "R" (orthogonal slider)


@dataclass(frozen=True)
class Move:
    src: tuple[int, int]  # (x, y) in board coordinates: x in [0, W-1], y in [0, H-1]
    dst: tuple[int, int]


@dataclass(frozen=True)
class GameState:
    board: tuple[tuple[Piece | None, ...], ...]  # board[y][x]
    turn: int  # +1 or -1
    ply: int


class MiniAsymBoardGame:
    """Small exact-enumerable 2-player perfect-information asymmetric board game.

    Default (3x3) South setup (y=0 bottom row):
      (0,0): B (diagonal), (1,0): K (king), (2,0): R (orthogonal)
    Default North setup (y=H-1 top row, 180-deg rotational player symmetry):
      (2,H-1): B, (1,H-1): K, (0,H-1): R

    Optional `asymmetric_east_bonus`: if True, only moving to x == W-1 grants
    an extra king-step privilege (an intentional board-frame asymmetric rule).
    In a proper mirror G^R, this rule must mirror to x == 0 (`bonus_x = W-1-x`).
    If `mirror_rule=False` while `mirrored_setup=True`, we obtain an intentional
    negative control where mathematical equivalence MUST fail.
    """

    def __init__(
        self,
        width: int = 3,
        height: int = 3,
        max_plies: int = 4,
        mirrored_setup: bool = False,
        east_bonus_x: int | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.max_plies = max_plies
        self.mirrored_setup = mirrored_setup
        self.east_bonus_x = east_bonus_x

    def mirror_coord(self, coord: tuple[int, int]) -> tuple[int, int]:
        x, y = coord
        return (self.width - 1 - x, y)

    def mirror_move(self, move: Move) -> Move:
        return Move(src=self.mirror_coord(move.src), dst=self.mirror_coord(move.dst))

    def mirror_state(self, state: GameState) -> GameState:
        new_rows = tuple(tuple(reversed(row)) for row in state.board)
        return GameState(board=new_rows, turn=state.turn, ply=state.ply)

    def initial_state(self) -> GameState:
        grid: list[list[Piece | None]] = [
            [None for _ in range(self.width)] for _ in range(self.height)
        ]
        # South (owner=+1) on y=0: B on left (x=0), K center, R on right (x=W-1)
        mid = self.width // 2
        south_b_x = self.width - 1 if self.mirrored_setup else 0
        south_r_x = 0 if self.mirrored_setup else self.width - 1
        grid[0][south_b_x] = Piece(+1, "B")
        grid[0][mid] = Piece(+1, "K")
        grid[0][south_r_x] = Piece(+1, "R")

        # North (owner=-1) on y=H-1: 180-degree rotated relative to South
        north_b_x = 0 if self.mirrored_setup else self.width - 1
        north_r_x = self.width - 1 if self.mirrored_setup else 0
        grid[self.height - 1][north_b_x] = Piece(-1, "B")
        grid[self.height - 1][mid] = Piece(-1, "K")
        grid[self.height - 1][north_r_x] = Piece(-1, "R")

        return GameState(board=tuple(tuple(r) for r in grid), turn=+1, ply=0)

    def is_terminal(self, state: GameState) -> bool:
        kings = {p.owner for row in state.board for p in row if p and p.kind == "K"}
        if len(kings) < 2:
            return True
        if state.ply >= self.max_plies:
            return True
        return len(self.legal_moves(state)) == 0

    def utility(self, state: GameState) -> int:
        """Payoff from South (+1) perspective: +1 win, -1 loss, 0 draw."""
        kings = {p.owner for row in state.board for p in row if p and p.kind == "K"}
        if +1 in kings and -1 not in kings:
            return +1
        if -1 in kings and +1 not in kings:
            return -1
        # Material tie-breaker at max_plies (symmetric across B and R? No: R=3, B=2)
        weights = {"K": 100, "R": 3, "B": 2}
        score = sum(
            p.owner * weights[p.kind]
            for row in state.board
            for p in row
            if p is not None
        )
        if score > 0:
            return +1
        if score < 0:
            return -1
        return 0

    def legal_moves(self, state: GameState) -> list[Move]:
        moves: list[Move] = []
        for y in range(self.height):
            for x in range(self.width):
                p = state.board[y][x]
                if p is None or p.owner != state.turn:
                    continue
                if p.kind == "K":
                    dirs = [
                        (dx, dy)
                        for dx in (-1, 0, 1)
                        for dy in (-1, 0, 1)
                        if not (dx == 0 and dy == 0)
                    ]
                    for dx, dy in dirs:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < self.width and 0 <= ny < self.height:
                            target = state.board[ny][nx]
                            if target is None or target.owner != p.owner:
                                moves.append(Move((x, y), (nx, ny)))
                elif p.kind == "B":
                    for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                        nx, ny = x + dx, y + dy
                        while 0 <= nx < self.width and 0 <= ny < self.height:
                            target = state.board[ny][nx]
                            if target is None:
                                moves.append(Move((x, y), (nx, ny)))
                            else:
                                if target.owner != p.owner:
                                    moves.append(Move((x, y), (nx, ny)))
                                break
                            nx += dx
                            ny += dy
                elif p.kind == "R":
                    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nx, ny = x + dx, y + dy
                        while 0 <= nx < self.width and 0 <= ny < self.height:
                            target = state.board[ny][nx]
                            if target is None:
                                moves.append(Move((x, y), (nx, ny)))
                            else:
                                if target.owner != p.owner:
                                    moves.append(Move((x, y), (nx, ny)))
                                break
                            nx += dx
                            ny += dy
                # Optional board-frame asymmetric rule: if piece stands on east_bonus_x,
                # it can jump 2 squares forward (y + 2*owner) if empty.
                if self.east_bonus_x is not None and x == self.east_bonus_x:
                    ny = y + 2 * p.owner
                    if 0 <= ny < self.height and state.board[ny][x] is None:
                        moves.append(Move((x, y), (x, ny)))
        return moves

    def transition(self, state: GameState, move: Move) -> GameState:
        grid = [list(row) for row in state.board]
        sx, sy = move.src
        dx, dy = move.dst
        piece = grid[sy][sx]
        assert piece is not None and piece.owner == state.turn
        grid[sy][sx] = None
        grid[dy][dx] = piece
        return GameState(
            board=tuple(tuple(r) for r in grid),
            turn=-state.turn,
            ply=state.ply + 1,
        )


def verify_mirror_equivalence(
    g: MiniAsymBoardGame, g_r: MiniAsymBoardGame
) -> dict[str, object]:
    """Exhaustively verify G <-> G^R isomorphism over all reachable states."""
    s0 = g.initial_state()
    s0_r = g_r.initial_state()
    if g.mirror_state(s0) != s0_r:
        return {"is_isomorphic": False, "reason": "initial_state_mismatch"}

    visited: set[GameState] = {s0}
    queue: deque[GameState] = deque([s0])
    checked_transitions = 0

    while queue:
        s = queue.popleft()
        sr = g.mirror_state(s)
        if g.is_terminal(s) != g_r.is_terminal(sr):
            return {"is_isomorphic": False, "reason": "terminal_mismatch", "ply": s.ply}
        if g.is_terminal(s):
            if g.utility(s) != g_r.utility(sr):
                return {"is_isomorphic": False, "reason": "utility_mismatch", "ply": s.ply}
            continue
        moves_g = set(g.legal_moves(s))
        moves_gr = set(g_r.legal_moves(sr))
        mapped_g = {g.mirror_move(m) for m in moves_g}
        if mapped_g != moves_gr:
            return {
                "is_isomorphic": False,
                "reason": "legal_move_bijection_failed",
                "ply": s.ply,
            }
        for m in moves_g:
            nxt = g.transition(s, m)
            nxt_r = g_r.transition(sr, g.mirror_move(m))
            if g.mirror_state(nxt) != nxt_r:
                return {
                    "is_isomorphic": False,
                    "reason": "transition_commutativity_failed",
                    "ply": s.ply,
                }
            checked_transitions += 1
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    return {
        "is_isomorphic": True,
        "reachable_states": len(visited),
        "checked_transitions": checked_transitions,
    }


def minimax_value(game: MiniAsymBoardGame, state: GameState | None = None) -> int:
    """Exact minimax value from South (+1) perspective."""
    memo: dict[GameState, int] = {}

    def solve(s: GameState) -> int:
        if s in memo:
            return memo[s]
        if game.is_terminal(s):
            v = game.utility(s)
            memo[s] = v
            return v
        moves = game.legal_moves(s)
        if s.turn == +1:
            v = max(solve(game.transition(s, m)) for m in moves)
        else:
            v = min(solve(game.transition(s, m)) for m in moves)
        memo[s] = v
        return v

    return solve(state or game.initial_state())


@dataclass(frozen=True)
class SyntheticMotorParams:
    """SYNTHETIC sensitivity parameters (NOT physiological measurements).

    Supports two transport directional models:
      - direction_model="axis_only": 1 - alpha * cos(2*(theta - theta_pref))
        Models orientation axis anisotropy (BL->TR and TR->BL receive equal cost).
      - direction_model="signed_direction": 1 - alpha * cos(theta - theta_pref)
        Models signed directional preference (BL->TR and TR->BL receive distinct costs).
    And two hand trajectory models:
      - hand_reset_mode="fixed_rest": hand returns to fixed resting posture between moves.
      - hand_reset_mode="previous_position": hand starts reach-to-grasp from previous destination.
    """

    kappa_contra: float       # >= 0: contralateral grasp penalty (Carey & Liddle 2013)
    alpha_aniso: float        # >= 0: directional transport anisotropy (Gordon et al. 1994)
    theta_pref_r_deg: float   # preferred (lowest-cost) transport angle for Right hand (deg, 0=+x, 45=BL->TR)
    direction_model: str = "axis_only"       # "axis_only" or "signed_direction"
    hand_reset_mode: str = "fixed_rest"      # "fixed_rest" or "previous_position"
    square_width_cm: float = 3.5
    hand_rest_offset_x_cm: float = 12.0      # lateral shoulder/hand offset from board midline
    hand_rest_offset_y_cm: float = -10.0     # in front of bottom row


def _ego_coords_cm(
    x: int, y: int, player: int, width: int, height: int, square_width_cm: float
) -> tuple[float, float]:
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    if player == +1:
        return (x - cx) * square_width_cm, (y - cy) * square_width_cm
    return (cx - x) * square_width_cm, (cy - y) * square_width_cm


def move_motor_cost_components_synthetic(
    move: Move,
    player: int,
    hand: str,
    width: int,
    height: int,
    params: SyntheticMotorParams,
    prev_hand_pos_cm: tuple[float, float] | None = None,
) -> tuple[float, float, tuple[float, float]]:
    """Return (grasp_cost, transport_cost, end_pos_ego_cm) in player-centric coordinates."""
    if params.direction_model not in ("axis_only", "signed_direction"):
        raise ValueError(f"Unknown direction_model: {params.direction_model}")
    if params.hand_reset_mode not in ("fixed_rest", "previous_position"):
        raise ValueError(f"Unknown hand_reset_mode: {params.hand_reset_mode}")

    cy = (height - 1) / 2.0
    x0, y0 = _ego_coords_cm(move.src[0], move.src[1], player, width, height, params.square_width_cm)
    x1, y1 = _ego_coords_cm(move.dst[0], move.dst[1], player, width, height, params.square_width_cm)

    hand_sign = +1.0 if hand == "R" else -1.0
    if params.hand_reset_mode == "previous_position" and prev_hand_pos_cm is not None:
        start_x, start_y = prev_hand_pos_cm
    else:
        start_x = hand_sign * params.hand_rest_offset_x_cm
        start_y = -cy * params.square_width_cm + params.hand_rest_offset_y_cm

    # 1. Reach-to-grasp (start -> src)
    d_grasp = math.hypot(x0 - start_x, y0 - start_y)
    is_contralateral = (x0 * hand_sign) < -1e-9
    c_grasp = d_grasp * (1.0 + (params.kappa_contra if is_contralateral else 0.0))

    # 2. Transport (src -> dst)
    vx, vy = x1 - x0, y1 - y0
    d_trans = math.hypot(vx, vy)
    fitts_id = math.log2(2.0 * d_trans / params.square_width_cm + 1.0)
    theta = math.atan2(vy, vx)
    # Mirror preferred angle for Left hand across vertical axis (pi - theta_pref_R)
    theta_pref_r = math.radians(params.theta_pref_r_deg)
    theta_pref = theta_pref_r if hand == "R" else (math.pi - theta_pref_r)
    if params.direction_model == "axis_only":
        aniso_factor = 1.0 - params.alpha_aniso * math.cos(2.0 * (theta - theta_pref))
    else:
        aniso_factor = 1.0 - params.alpha_aniso * math.cos(theta - theta_pref)
    c_trans = fitts_id * params.square_width_cm * aniso_factor

    return c_grasp, c_trans, (x1, y1)


def move_motor_cost_synthetic(
    move: Move,
    player: int,
    hand: str,
    width: int,
    height: int,
    params: SyntheticMotorParams,
    prev_hand_pos_cm: tuple[float, float] | None = None,
) -> float:
    """Compute synthetic total motor cost C_h(m) = grasp + transport."""
    c_grasp, c_trans, _ = move_motor_cost_components_synthetic(
        move, player, hand, width, height, params, prev_hand_pos_cm=prev_hand_pos_cm
    )
    return c_grasp + c_trans


def paired_mirror_cost_delta(
    g: MiniAsymBoardGame,
    g_r: MiniAsymBoardGame,
    params: SyntheticMotorParams,
    n_episodes: int = 200,
    seed: int = 42,
    hand: str = "R",
    south_only: bool = False,
) -> dict[str, float]:
    """Compute paired CRN Delta_h = E[C_h(G^R) - C_h(G)] over exact mirrored histories.

    Separately reports episode-total and per-move estimands, plus grasp vs transport
    decompositions. CRN reduces Monte Carlo variance, not all sampling variation.
    """
    rng = random.Random(seed)
    ep_deltas: list[float] = []
    ep_grasp_deltas: list[float] = []
    ep_trans_deltas: list[float] = []
    move_deltas: list[float] = []

    for _ in range(n_episodes):
        s = g.initial_state()
        ep_diff = 0.0
        ep_g_diff = 0.0
        ep_t_diff = 0.0
        prev_pos_g: dict[int, tuple[float, float] | None] = {+1: None, -1: None}
        prev_pos_gr: dict[int, tuple[float, float] | None] = {+1: None, -1: None}
        while not g.is_terminal(s):
            moves = g.legal_moves(s)
            m = rng.choice(moves)
            mr = g.mirror_move(m)
            cg_g, ct_g, end_g = move_motor_cost_components_synthetic(
                m, s.turn, hand, g.width, g.height, params, prev_hand_pos_cm=prev_pos_g[s.turn]
            )
            cg_gr, ct_gr, end_gr = move_motor_cost_components_synthetic(
                mr, s.turn, hand, g_r.width, g_r.height, params, prev_hand_pos_cm=prev_pos_gr[s.turn]
            )
            prev_pos_g[s.turn] = end_g
            prev_pos_gr[s.turn] = end_gr
            if (not south_only) or (s.turn == +1):
                dg = cg_gr - cg_g
                dt = ct_gr - ct_g
                dm = dg + dt
                ep_g_diff += dg
                ep_t_diff += dt
                ep_diff += dm
                move_deltas.append(dm)
            s = g.transition(s, m)
        ep_deltas.append(ep_diff)
        ep_grasp_deltas.append(ep_g_diff)
        ep_trans_deltas.append(ep_t_diff)

    def _mean_se(xs: list[float]) -> tuple[float, float]:
        if not xs:
            return 0.0, 0.0
        mu = sum(xs) / len(xs)
        var = sum((x - mu) ** 2 for x in xs) / max(1, len(xs) - 1)
        return mu, math.sqrt(var / len(xs))

    mean_ep, se_ep = _mean_se(ep_deltas)
    mean_mv, se_mv = _mean_se(move_deltas)
    mean_g, _ = _mean_se(ep_grasp_deltas)
    mean_t, _ = _mean_se(ep_trans_deltas)
    return {
        "mean_delta": mean_ep,
        "se_delta": se_ep,
        "per_move_mean_delta": mean_mv,
        "per_move_se_delta": se_mv,
        "grasp_ep_mean_delta": mean_g,
        "transport_ep_mean_delta": mean_t,
        "n_episodes": float(n_episodes),
        "n_moves": float(len(move_deltas)),
    }
