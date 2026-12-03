"""Fast bitboard Tetris engine, ASCII renderer, and 2-ply El-Tetris expert teacher.

Uses row bitmasks (1 integer per row) for microsecond-level placement simulation
and classic Dellacherie / El-Tetris board evaluation + 2-ply lookahead over
(current_piece, next_piece).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

PIECE_NAMES: tuple[str, ...] = ("I", "O", "T", "S", "Z", "J", "L")

# Canonical unique rotations for each tetromino, normalized to top-left (0, 0).
# Duplicate symmetric rotations (e.g., I rot 2/3, O rot 1/2/3, S/Z rot 2/3) are
# omitted and masked as invalid so every physical placement has a unique action ID.
PIECE_ROTATIONS: tuple[tuple[tuple[tuple[int, int], ...], ...], ...] = (
    # 0: I (2 unique rotations)
    (
        ((0, 0), (0, 1), (0, 2), (0, 3)),
        ((0, 0), (1, 0), (2, 0), (3, 0)),
    ),
    # 1: O (1 unique rotation)
    (
        ((0, 0), (0, 1), (1, 0), (1, 1)),
    ),
    # 2: T (4 unique rotations)
    (
        ((0, 1), (1, 0), (1, 1), (1, 2)),
        ((0, 0), (1, 0), (1, 1), (2, 0)),
        ((0, 0), (0, 1), (0, 2), (1, 1)),
        ((0, 1), (1, 0), (1, 1), (2, 1)),
    ),
    # 3: S (2 unique rotations)
    (
        ((0, 1), (0, 2), (1, 0), (1, 1)),
        ((0, 0), (1, 0), (1, 1), (2, 1)),
    ),
    # 4: Z (2 unique rotations)
    (
        ((0, 0), (0, 1), (1, 1), (1, 2)),
        ((0, 1), (1, 0), (1, 1), (2, 0)),
    ),
    # 5: J (4 unique rotations)
    (
        ((0, 0), (1, 0), (1, 1), (1, 2)),
        ((0, 0), (0, 1), (1, 0), (2, 0)),
        ((0, 0), (0, 1), (0, 2), (1, 2)),
        ((0, 1), (1, 1), (2, 0), (2, 1)),
    ),
    # 6: L (4 unique rotations)
    (
        ((0, 2), (1, 0), (1, 1), (1, 2)),
        ((0, 0), (1, 0), (2, 0), (2, 1)),
        ((0, 0), (0, 1), (0, 2), (1, 0)),
        ((0, 0), (0, 1), (1, 1), (2, 1)),
    ),
)

# Standard Tetris line-clear scoring
LINE_SCORES: tuple[int, ...] = (0, 100, 300, 500, 800)


@dataclass(frozen=True)
class PlacementSpec:
    action_id: int
    piece_id: int
    rotation: int
    col: int
    height: int
    width: int
    row_masks: tuple[int, ...]


class BitboardTables:
    """Precomputed bitmask lookup tables for fast Tetris simulation & heuristics."""

    def __init__(self, height: int = 20, width: int = 10) -> None:
        if width > 16:
            raise ValueError("BitboardTables supports width <= 16")
        self.height = height
        self.width = width
        self.full_mask = (1 << width) - 1
        self.num_actions = 4 * width

        # Precompute row transitions (walls treated as filled = 1)
        size = 1 << width
        row_trans = [0] * size
        for mask in range(size):
            # Left wall (1) -> bit 0, ..., bit (W-1) -> right wall (1)
            prev = 1
            t = 0
            for c in range(width):
                bit = (mask >> c) & 1
                if bit != prev:
                    t += 1
                    prev = bit
            if prev != 1:
                t += 1
            row_trans[mask] = t
        self.row_transitions: tuple[int, ...] = tuple(row_trans)

        # Precompute valid placements per piece
        placements_by_piece: list[tuple[PlacementSpec, ...]] = []
        valid_masks = np.zeros((len(PIECE_ROTATIONS), self.num_actions), dtype=bool)
        spec_by_piece_action: list[dict[int, PlacementSpec]] = []

        for pid, rotations in enumerate(PIECE_ROTATIONS):
            specs: list[PlacementSpec] = []
            action_map: dict[int, PlacementSpec] = {}
            for rot, cells in enumerate(rotations):
                ph = max(r for r, _ in cells) + 1
                pw = max(c for _, c in cells) + 1
                for col in range(width - pw + 1):
                    rmasks = [0] * ph
                    for r, c in cells:
                        rmasks[r] |= 1 << (col + c)
                    aid = rot * width + col
                    spec = PlacementSpec(
                        action_id=aid,
                        piece_id=pid,
                        rotation=rot,
                        col=col,
                        height=ph,
                        width=pw,
                        row_masks=tuple(rmasks),
                    )
                    specs.append(spec)
                    action_map[aid] = spec
                    valid_masks[pid, aid] = True
            placements_by_piece.append(tuple(specs))
            spec_by_piece_action.append(action_map)

        self.placements_by_piece = tuple(placements_by_piece)
        self.valid_masks = valid_masks
        self.spec_by_piece_action = tuple(spec_by_piece_action)


_TABLE_CACHE: dict[tuple[int, int], BitboardTables] = {}


def get_tables(height: int = 20, width: int = 10) -> BitboardTables:
    key = (height, width)
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = BitboardTables(height=height, width=width)
    return _TABLE_CACHE[key]


def simulate_placement(
    rows: list[int],
    spec: PlacementSpec,
    tables: BitboardTables,
) -> tuple[list[int], int, float, bool]:
    """Hard-drop a piece placement onto `rows`.

    Returns:
        (new_rows, lines_cleared, landing_height, game_over)
    """
    h = tables.height
    ph = spec.height
    rmasks = spec.row_masks

    # Check top-out collision at spawn (y = 0)
    for r in range(ph):
        if rows[r] & rmasks[r]:
            return list(rows), 0, float(h), True

    # Drop until collision
    y = 0
    max_y = h - ph
    while y < max_y:
        ny = y + 1
        collided = False
        for r in range(ph):
            if rows[ny + r] & rmasks[r]:
                collided = True
                break
        if collided:
            break
        y = ny

    # Stamp piece onto a copy of the board
    new_rows = list(rows)
    for r in range(ph):
        new_rows[y + r] |= rmasks[r]

    landing_height = float(h - y) - 0.5 * ph

    # Clear completed lines
    full_mask = tables.full_mask
    remaining = [row for row in new_rows if row != full_mask]
    lines_cleared = h - len(remaining)
    if lines_cleared > 0:
        new_rows = [0] * lines_cleared + remaining

    return new_rows, lines_cleared, landing_height, False


def evaluate_board_dellacherie(
    rows: list[int],
    lines_cleared: int,
    landing_height: float,
    tables: BitboardTables,
) -> float:
    """Classic Dellacherie / El-Tetris board evaluation heuristic."""
    h = tables.height
    w = tables.width
    full_mask = tables.full_mask
    rt_table = tables.row_transitions

    row_trans = 0
    col_trans = 0
    holes = 0
    seen_filled = 0
    prev_row = 0

    for r in range(h):
        row = rows[r]
        if row != 0:
            row_trans += rt_table[row]
        else:
            # Empty row has 2 transitions (left wall -> empty -> right wall)
            row_trans += 2

        if r > 0:
            col_trans += (row ^ prev_row).bit_count()

        # Any empty bit beneath a previously seen filled bit in the same column is a hole
        holes += (seen_filled & ~row).bit_count()
        seen_filled |= row
        prev_row = row

    # Bottom row to floor (floor is solid = full_mask)
    col_trans += (prev_row ^ full_mask).bit_count()

    # Well sums: cells empty while both left and right neighbors (or walls) are filled
    well_sums = 0
    for c in range(w):
        bit = 1 << c
        left_bit = 1 << (c - 1) if c > 0 else 0
        right_bit = 1 << (c + 1) if c < w - 1 else 0
        depth = 0
        for r in range(h):
            row = rows[r]
            if not (row & bit):
                left_filled = True if c == 0 else bool(row & left_bit)
                right_filled = True if c == w - 1 else bool(row & right_bit)
                if left_filled and right_filled:
                    depth += 1
                    well_sums += depth
                else:
                    depth = 0
            else:
                depth = 0

    return (
        -4.500158825082766 * landing_height
        + 3.4181268101392694 * lines_cleared
        - 3.2178882868487753 * row_trans
        - 9.348695305445199 * col_trans
        - 7.899265427351652 * holes
        - 3.3855972247263626 * well_sums
    )


def rows_to_numpy(rows: list[int], width: int) -> np.ndarray:
    """Convert bitboard rows to (H, W) float32 binary grid."""
    h = len(rows)
    grid = np.zeros((h, width), dtype=np.float32)
    for r, mask in enumerate(rows):
        if mask:
            for c in range(width):
                if (mask >> c) & 1:
                    grid[r, c] = 1.0
    return grid


class TetrisEnv:
    """Standard placement-level Tetris environment with 7-bag piece generator."""

    def __init__(self, height: int = 20, width: int = 10, seed: int = 0) -> None:
        self.height = height
        self.width = width
        self.tables = get_tables(height, width)
        self.rng = random.Random(seed)
        self.rows: list[int] = [0] * height
        self._bag: list[int] = []
        self.current_piece: int = 0
        self.next_piece: int = 0
        self.lines_cleared: int = 0
        self.pieces_placed: int = 0
        self.score: int = 0
        self.done: bool = False
        self.reset(seed=seed)

    def _draw_piece(self) -> int:
        if not self._bag:
            self._bag = list(range(len(PIECE_NAMES)))
            self.rng.shuffle(self._bag)
        return self._bag.pop()

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, int, int, np.ndarray]:
        if seed is not None:
            self.rng.seed(seed)
        self.rows = [0] * self.height
        self._bag = []
        self.current_piece = self._draw_piece()
        self.next_piece = self._draw_piece()
        self.lines_cleared = 0
        self.pieces_placed = 0
        self.score = 0
        self.done = False
        return self.observe()

    def observe(self) -> tuple[np.ndarray, int, int, np.ndarray]:
        board = rows_to_numpy(self.rows, self.width)
        valid_mask = self.tables.valid_masks[self.current_piece].copy()
        return board, self.current_piece, self.next_piece, valid_mask

    def step(self, action_id: int) -> tuple[tuple[np.ndarray, int, int, np.ndarray], int, bool]:
        """Apply placement `action_id = rot * width + col`."""
        if self.done:
            return self.observe(), 0, True

        spec = self.tables.spec_by_piece_action[self.current_piece].get(int(action_id))
        if spec is None:
            raise ValueError(
                f"Invalid action_id={action_id} for piece {PIECE_NAMES[self.current_piece]}"
            )

        new_rows, cleared, _, top_out = simulate_placement(self.rows, spec, self.tables)
        self.rows = new_rows

        if top_out:
            self.done = True
            return self.observe(), 0, True

        self.pieces_placed += 1
        self.lines_cleared += cleared
        self.score += LINE_SCORES[min(cleared, 4)]
        self.current_piece = self.next_piece
        self.next_piece = self._draw_piece()
        return self.observe(), cleared, False

    def render(self, highlight_action: int | None = None) -> str:
        """Render the board as crisp ASCII art, optionally showing a ghost placement."""
        ghost_cells: set[tuple[int, int]] = set()
        if highlight_action is not None:
            spec = self.tables.spec_by_piece_action[self.current_piece].get(highlight_action)
            if spec is not None:
                # Find drop y
                y = 0
                ph = spec.height
                rmasks = spec.row_masks
                can_spawn = all(not (self.rows[r] & rmasks[r]) for r in range(ph))
                if can_spawn:
                    while y < self.height - ph:
                        if any(self.rows[y + 1 + r] & rmasks[r] for r in range(ph)):
                            break
                        y += 1
                    for dr, dc in PIECE_ROTATIONS[spec.piece_id][spec.rotation]:
                        ghost_cells.add((y + dr, spec.col + dc))

        lines: list[str] = []
        header = (
            f"Piece: {PIECE_NAMES[self.current_piece]} | Next: {PIECE_NAMES[self.next_piece]} | "
            f"Lines: {self.lines_cleared} | Pieces: {self.pieces_placed} | Score: {self.score}"
        )
        lines.append(header)
        lines.append("+" + "--" * self.width + "+")
        for r in range(self.height):
            row_str = []
            mask = self.rows[r]
            for c in range(self.width):
                if (mask >> c) & 1:
                    row_str.append("[]")
                elif (r, c) in ghost_cells:
                    row_str.append("<>")
                else:
                    row_str.append(" .")
            lines.append("|" + "".join(row_str) + "|")
        lines.append("+" + "--" * self.width + "+")
        lines.append(" " + "".join(f"{c:2d}" for c in range(self.width)))
        return "\n".join(lines)


def evaluate_board_combo(
    rows: list[int],
    lines_cleared: int,
    landing_height: float,
    tables: BitboardTables,
) -> float:
    """Combo / Tetris-well board heuristic aligned with quadratic Tetris scoring.

    Key differences from flat El-Tetris:
      1. Rewards multi-line clears non-linearly (matching 100/300/500/800 scoring)
         and discourages premature 1-line skims when the stack is safely low.
      2. Permits a clean rightmost edge well (col W-1, up to depth 4) when low
         so the agent actively sets up 4-line Tetrises for I-pieces.
      3. Smoothly ramps up height penalties and single-clear rewards when the
         stack rises into the danger zone (max_height > 10) to avoid topping out.
    """
    h = tables.height
    w = tables.width
    full_mask = tables.full_mask
    rt_table = tables.row_transitions

    row_trans = 0
    col_trans = 0
    holes = 0
    seen_filled = 0
    prev_row = 0
    first_filled_row = h

    for r in range(h):
        row = rows[r]
        if row != 0:
            if first_filled_row == h:
                first_filled_row = r
            row_trans += rt_table[row]
        else:
            row_trans += 2

        if r > 0:
            col_trans += (row ^ prev_row).bit_count()

        holes += (seen_filled & ~row).bit_count()
        seen_filled |= row
        prev_row = row

    col_trans += (prev_row ^ full_mask).bit_count()
    max_height = h - first_filled_row
    danger = max_height > 10

    # Separate internal wells (bad) from a clean rightmost edge well (good for Tetrises when safe)
    internal_well_sums = 0
    edge_well_depth = 0
    for c in range(w):
        bit = 1 << c
        left_bit = 1 << (c - 1) if c > 0 else 0
        right_bit = 1 << (c + 1) if c < w - 1 else 0
        depth = 0
        for r in range(h):
            row = rows[r]
            if not (row & bit):
                left_filled = True if c == 0 else bool(row & left_bit)
                right_filled = True if c == w - 1 else bool(row & right_bit)
                if left_filled and right_filled:
                    depth += 1
                    if c == w - 1:
                        edge_well_depth += 1
                    else:
                        internal_well_sums += depth
                else:
                    depth = 0
            else:
                depth = 0

    # Count clean Tetris-ready rows (cols 0..W-2 completely full, right well col W-1 empty)
    well_bit = 1 << (w - 1)
    tetris_ready_mask = full_mask ^ well_bit
    ready_rows = sum(1 for row in rows if row == tetris_ready_mask)

    # Quadratic combo-aligned line-clear reward
    if lines_cleared == 0:
        line_reward = 0.0
    elif lines_cleared == 1:
        # Discourage wasteful singles when stack is low; welcome them in danger zone
        line_reward = 10.0 if danger else -14.0
    elif lines_cleared == 2:
        line_reward = 28.0
    elif lines_cleared == 3:
        line_reward = 62.0
    else:
        line_reward = 140.0

    # Allow stacking cleanly up to ~10 rows for Tetris setups; penalize height strongly if high
    lh_weight = -6.0 if danger else -1.2
    # Reward a clean right-edge well & ready-to-Tetris rows when safe
    if not danger:
        well_bonus = (
            4.5 * min(edge_well_depth, 4)
            + 6.5 * min(ready_rows, 4)
            - 3.0 * max(0, edge_well_depth - 6)
        )
    else:
        well_bonus = -3.0 * edge_well_depth

    return (
        lh_weight * landing_height
        + line_reward
        - 2.4 * row_trans
        - 7.5 * col_trans
        - 11.5 * holes
        - 4.0 * internal_well_sums
        + well_bonus
    )


class ExpertTeacher:
    """Fast 1-ply or 2-ply lookahead El-Tetris heuristic teacher.

    Supports two styles:
      - `combo` (default): rewards multi-line clears (2/3/4-line Tetrises) and
        maintains a clean right-edge well to maximize real Tetris score.
      - `flat`: classic linear El-Tetris / Dellacherie weights (minimizes height).
    """

    def __init__(
        self,
        height: int = 20,
        width: int = 10,
        lookahead: int = 2,
        style: str = "combo",
    ) -> None:
        if lookahead not in (1, 2):
            raise ValueError("lookahead must be 1 or 2")
        if style not in ("combo", "flat"):
            raise ValueError("style must be 'combo' or 'flat'")
        self.tables = get_tables(height, width)
        self.lookahead = lookahead
        self.style = style
        self._eval_fn = (
            evaluate_board_combo if style == "combo" else evaluate_board_dellacherie
        )

    def _immediate_line_bonus(self, cleared: int) -> float:
        if self.style == "flat":
            return 3.4181268101392694 * cleared
        return (0.0, 2.0, 18.0, 40.0, 80.0)[min(cleared, 4)]

    def score_actions(
        self,
        rows: list[int],
        current_piece: int,
        next_piece: int,
    ) -> tuple[np.ndarray, int]:
        """Compute heuristic Q-score for every valid placement of `current_piece`.

        Returns:
            (q_values of shape (4 * W,), best_action_id)
        """
        q = np.full(self.tables.num_actions, -1e6, dtype=np.float32)
        best_action = -1
        best_score = -1e9

        specs1 = self.tables.placements_by_piece[current_piece]
        specs2 = self.tables.placements_by_piece[next_piece]

        for s1 in specs1:
            rows1, cleared1, lh1, over1 = simulate_placement(rows, s1, self.tables)
            if over1:
                score = -1e4
            elif self.lookahead == 1:
                score = self._eval_fn(rows1, cleared1, lh1, self.tables)
            else:
                # 2-ply lookahead: immediate line bonus + best continuation with next_piece
                best_next = -1e4
                for s2 in specs2:
                    rows2, cleared2, lh2, over2 = simulate_placement(rows1, s2, self.tables)
                    if over2:
                        val2 = -1e4
                    else:
                        val2 = self._eval_fn(rows2, cleared2, lh2, self.tables)
                    if val2 > best_next:
                        best_next = val2
                score = self._immediate_line_bonus(cleared1) + best_next

            q[s1.action_id] = float(score)
            if score > best_score:
                best_score = score
                best_action = s1.action_id

        if best_action == -1:
            best_action = specs1[0].action_id
        return q, best_action
