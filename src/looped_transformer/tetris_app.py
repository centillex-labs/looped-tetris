"""Side-by-side Looped Transformer Tetris Arena Web App (loop=N vs loop=M).

Run:
    uv run python -m looped_transformer.tetris_app \
        --checkpoint checkpoints/tetris_varloop_4.pt \
        --left-loops 1 --right-loops 4 --port 8765

Then open http://127.0.0.1:8765 in your browser.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from looped_transformer.model import TetrisMiniInkling
from looped_transformer.tetris_env import (
    LINE_SCORES,
    PIECE_NAMES,
    PIECE_ROTATIONS,
    ExpertTeacher,
    get_tables,
)
from looped_transformer.tetris_train import load_tetris_checkpoint

STATIC_DIR = Path(__file__).parent / "static"


class VisualTetrisEnv:
    """Tetris environment with per-cell piece colors (1..7) and garbage-row support.

    Uses the exact same bitboard collision and clearing rules as `TetrisEnv`
    while keeping color IDs for rich UI rendering.
    """

    def __init__(
        self,
        height: int = 20,
        width: int = 10,
        seed: int = 42,
        garbage_rows: int = 0,
    ) -> None:
        self.height = height
        self.width = width
        self.tables = get_tables(height, width)
        self.rng = random.Random(seed)
        self.rows: list[int] = [0] * height
        # color_grid[r][c]: 0 = empty, 1..7 = piece color, 8 = garbage block
        self.color_grid: list[list[int]] = [[0] * width for _ in range(height)]
        self._bag: list[int] = []
        self.current_piece: int = 0
        self.next_piece: int = 0
        self.lines_cleared: int = 0
        self.pieces_placed: int = 0
        self.score: int = 0
        self.done: bool = False
        self.reset(seed=seed, garbage_rows=garbage_rows)

    def _draw_piece(self) -> int:
        if not self._bag:
            self._bag = list(range(len(PIECE_NAMES)))
            self.rng.shuffle(self._bag)
        return self._bag.pop()

    def reset(self, seed: int | None = None, garbage_rows: int = 0) -> None:
        if seed is not None:
            self.rng.seed(seed)
        self.rows = [0] * self.height
        self.color_grid = [[0] * self.width for _ in range(self.height)]
        self._bag = []

        # Optional deterministic garbage rows at the bottom (identical for both players!)
        g = max(0, min(garbage_rows, self.height - 6))
        for offset in range(g):
            r = self.height - 1 - offset
            # Leave 1 to 2 random holes per garbage row
            holes = self.rng.sample(range(self.width), k=self.rng.choice([1, 2]))
            mask = 0
            for c in range(self.width):
                if c not in holes:
                    mask |= 1 << c
                    self.color_grid[r][c] = 8
            self.rows[r] = mask

        self.current_piece = self._draw_piece()
        self.next_piece = self._draw_piece()
        self.lines_cleared = 0
        self.pieces_placed = 0
        self.score = 0
        self.done = False

    def observe(self) -> tuple[np.ndarray, int, int, np.ndarray]:
        board = (np.asarray(self.color_grid, dtype=np.float32) > 0).astype(np.float32)
        vmask = self.tables.valid_masks[self.current_piece].copy()
        return board, self.current_piece, self.next_piece, vmask

    def placement_cells(self, piece_id: int, action_id: int) -> tuple[list[list[int]], bool]:
        """Compute landed [row, col] cells for `action_id` without mutating state."""
        spec = self.tables.spec_by_piece_action[piece_id].get(int(action_id))
        if spec is None:
            return [], True
        ph = spec.height
        rmasks = spec.row_masks
        for r in range(ph):
            if self.rows[r] & rmasks[r]:
                return [], True
        y = 0
        max_y = self.height - ph
        while y < max_y:
            if any(self.rows[y + 1 + r] & rmasks[r] for r in range(ph)):
                break
            y += 1
        cells = [[y + dr, spec.col + dc] for dr, dc in PIECE_ROTATIONS[piece_id][spec.rotation]]
        return cells, False

    def step(self, action_id: int) -> dict[str, Any]:
        """Execute placement and return animation metadata (landed cells, cleared rows)."""
        if self.done:
            return {"landed_cells": [], "cleared_rows": [], "cleared": 0, "done": True}

        piece_id = self.current_piece
        spec = self.tables.spec_by_piece_action[piece_id].get(int(action_id))
        if spec is None:
            raise ValueError(f"Invalid action_id={action_id} for piece {piece_id}")

        cells, top_out = self.placement_cells(piece_id, action_id)
        if top_out:
            self.done = True
            return {"landed_cells": [], "cleared_rows": [], "cleared": 0, "done": True}

        color_id = piece_id + 1
        for r, c in cells:
            self.rows[r] |= 1 << c
            self.color_grid[r][c] = color_id

        full_mask = self.tables.full_mask
        cleared_rows = [r for r, mask in enumerate(self.rows) if mask == full_mask]
        cleared = len(cleared_rows)
        if cleared > 0:
            kept_rows = [mask for mask in self.rows if mask != full_mask]
            kept_colors = [
                row_colors
                for mask, row_colors in zip(self.rows, self.color_grid)
                if mask != full_mask
            ]
            self.rows = [0] * cleared + kept_rows
            self.color_grid = [[0] * self.width for _ in range(cleared)] + kept_colors

        self.pieces_placed += 1
        self.lines_cleared += cleared
        self.score += LINE_SCORES[min(cleared, 4)]
        self.current_piece = self.next_piece
        self.next_piece = self._draw_piece()

        return {
            "landed_cells": cells,
            "cleared_rows": cleared_rows,
            "cleared": cleared,
            "done": False,
        }


class PlayerState:
    def __init__(
        self,
        name: str,
        num_loops: int,
        height: int,
        width: int,
        seed: int,
        garbage_rows: int,
    ) -> None:
        self.name = name
        self.num_loops = num_loops
        self.env = VisualTetrisEnv(
            height=height, width=width, seed=seed, garbage_rows=garbage_rows
        )
        self.total_infer_ms: float = 0.0
        self.total_moves: int = 0
        self.expert_hits: int = 0
        self.regret_sum: float = 0.0
        self.mind_changes: int = 0
        self.last_move: dict[str, Any] | None = None
        self.history_lines: list[int] = [0]
        self.history_regret: list[float] = [0.0]

    def snapshot(self, model: TetrisMiniInkling) -> dict[str, Any]:
        avg_ms = self.total_infer_ms / max(1, self.total_moves)
        avg_regret = self.regret_sum / max(1, self.total_moves)
        exp_top1 = (self.expert_hits / max(1, self.total_moves)) if self.total_moves else 0.0
        return {
            "name": self.name,
            "num_loops": self.num_loops,
            "effective_layers": model.config.effective_layers(self.num_loops),
            "board": [row[:] for row in self.env.color_grid],
            "current_piece": self.env.current_piece,
            "current_piece_name": PIECE_NAMES[self.env.current_piece],
            "next_piece": self.env.next_piece,
            "next_piece_name": PIECE_NAMES[self.env.next_piece],
            "lines": self.env.lines_cleared,
            "pieces": self.env.pieces_placed,
            "score": self.env.score,
            "done": self.env.done,
            "avg_ms": round(avg_ms, 2),
            "expert_top1": round(exp_top1 * 100.0, 1),
            "mean_regret": round(avg_regret, 2),
            "mind_changes": self.mind_changes,
            "last_move": self.last_move,
            "history_lines": self.history_lines[-120:],
            "history_regret": self.history_regret[-120:],
        }


class ArenaMatch:
    """Thread-safe side-by-side Tetris match comparing loop=N vs loop=M.

    Supports either one shared checkpoint (`right_model=None`) or two separate
    fixed-loop checkpoints (`left_model` vs `right_model`).
    """

    def __init__(
        self,
        model: TetrisMiniInkling,
        checkpoint_name: str,
        left_loops: int = 1,
        right_loops: int = 4,
        seed: int = 42,
        garbage_rows: int = 0,
        right_model: TetrisMiniInkling | None = None,
        teacher_style: str = "combo",
    ) -> None:
        self.left_model = model
        self.left_model.eval()
        self.right_model = right_model if right_model is not None else model
        self.right_model.eval()
        self.checkpoint_name = checkpoint_name
        self.cfg = model.config
        self.total_params = model.parameter_summary()["total"]
        self.teacher = ExpertTeacher(
            height=self.cfg.board_height,
            width=self.cfg.board_width,
            lookahead=1,
            style=teacher_style,
        )
        self.lock = threading.Lock()
        self.seed = seed
        self.garbage_rows = garbage_rows
        self.left_loops = left_loops
        self.right_loops = right_loops
        self.step_count = 0
        self._init_players()

    def _init_players(self) -> None:
        self.left = PlayerState(
            name=f"loop={self.left_loops}",
            num_loops=self.left_loops,
            height=self.cfg.board_height,
            width=self.cfg.board_width,
            seed=self.seed,
            garbage_rows=self.garbage_rows,
        )
        self.right = PlayerState(
            name=f"loop={self.right_loops}",
            num_loops=self.right_loops,
            height=self.cfg.board_height,
            width=self.cfg.board_width,
            seed=self.seed,
            garbage_rows=self.garbage_rows,
        )
        self.step_count = 0

    def reset(
        self,
        seed: int | None = None,
        left_loops: int | None = None,
        right_loops: int | None = None,
        garbage_rows: int | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if seed is not None:
                self.seed = int(seed)
            if left_loops is not None:
                self.left_loops = max(1, min(12, int(left_loops)))
            if right_loops is not None:
                self.right_loops = max(1, min(12, int(right_loops)))
            if garbage_rows is not None:
                self.garbage_rows = max(0, min(12, int(garbage_rows)))
            self._init_players()
            return self._snapshot_unlocked()

    def _step_player(self, player: PlayerState, model: TetrisMiniInkling) -> None:
        if player.env.done:
            return

        board, cur_p, nxt_p, vmask = player.env.observe()
        q_vals, best_act = self.teacher.score_actions(player.env.rows, cur_p, nxt_p)
        expert_cells, _ = player.env.placement_cells(cur_p, best_act)

        b_t = torch.from_numpy(board).unsqueeze(0)
        c_t = torch.tensor([cur_p], dtype=torch.long)
        n_t = torch.tensor([nxt_p], dtype=torch.long)
        m_t = torch.from_numpy(vmask).unsqueeze(0)

        with torch.no_grad():
            t0 = time.perf_counter()
            out = model(
                b_t,
                c_t,
                n_t,
                valid_mask=m_t,
                num_loops=player.num_loops,
                return_loop_logits=True,
                return_loop_stats=True,
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0

        loop_logits = out["loop_logits"]
        rel_deltas = out["rel_deltas"]
        w = self.cfg.board_width

        trace: list[dict[str, Any]] = []
        for idx, lg in enumerate(loop_logits):
            probs = F.softmax(lg, dim=-1)[0]
            act_k = int(probs.argmax().item())
            conf_k = float(probs[act_k].item())
            regret_k = max(0.0, float(q_vals[best_act] - q_vals[act_k]))
            trace.append(
                {
                    "loop": idx + 1,
                    "action": act_k,
                    "rot": act_k // w,
                    "col": act_k % w,
                    "conf": round(conf_k * 100.0, 1),
                    "regret": round(regret_k, 2),
                    "delta": round(float(rel_deltas[idx]), 3),
                    "is_optimal": act_k == best_act,
                }
            )

        chosen = trace[-1]["action"]
        regret = max(0.0, float(q_vals[best_act] - q_vals[chosen]))
        flipped = len({t["action"] for t in trace}) > 1

        step_info = player.env.step(chosen)

        player.total_moves += 1
        player.total_infer_ms += infer_ms
        if chosen == best_act:
            player.expert_hits += 1
        player.regret_sum += regret
        if flipped:
            player.mind_changes += 1

        player.history_lines.append(player.env.lines_cleared)
        player.history_regret.append(round(player.regret_sum / player.total_moves, 2))
        player.last_move = {
            "piece": PIECE_NAMES[cur_p],
            "piece_id": cur_p,
            "action": chosen,
            "rot": chosen // w,
            "col": chosen % w,
            "expert_rot": best_act // w,
            "expert_col": best_act % w,
            "expert_cells": expert_cells,
            "is_optimal": chosen == best_act,
            "regret": round(regret, 2),
            "infer_ms": round(infer_ms, 2),
            "flipped": flipped,
            "trace": trace,
            "landed_cells": step_info["landed_cells"],
            "cleared_rows": step_info["cleared_rows"],
            "cleared": step_info["cleared"],
        }

    def step(self) -> dict[str, Any]:
        with self.lock:
            if not (self.left.env.done and self.right.env.done):
                self._step_player(self.left, self.left_model)
                self._step_player(self.right, self.right_model)
                self.step_count += 1
            return self._snapshot_unlocked()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        return {
            "meta": {
                "checkpoint": self.checkpoint_name,
                "height": self.cfg.board_height,
                "width": self.cfg.board_width,
                "total_params": self.total_params,
                "physical_layers": self.cfg.physical_layers,
                "n_prelude": self.cfg.n_prelude,
                "n_core": self.cfg.n_core,
                "n_coda": self.cfg.n_coda,
                "seed": self.seed,
                "garbage_rows": self.garbage_rows,
                "step": self.step_count,
                "piece_shapes": {
                    PIECE_NAMES[i]: [list(cell) for cell in PIECE_ROTATIONS[i][0]]
                    for i in range(len(PIECE_NAMES))
                },
            },
            "left": self.left.snapshot(self.left_model),
            "right": self.right.snapshot(self.right_model),
        }


def make_handler(match: ArenaMatch) -> type[BaseHTTPRequestHandler]:
    index_html = (STATIC_DIR / "index.html").read_bytes()

    class ArenaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy per-step request logs
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(index_html)))
                self.end_headers()
                self.wfile.write(index_html)
                return
            if self.path == "/api/state":
                self._send_json(match.snapshot())
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if self.path == "/api/step":
                self._send_json(match.step())
                return
            if self.path == "/api/reset":
                body = self._read_json()
                state = match.reset(
                    seed=body.get("seed"),
                    left_loops=body.get("left_loops"),
                    right_loops=body.get("right_loops"),
                    garbage_rows=body.get("garbage_rows"),
                )
                self._send_json(state)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return ArenaHandler


def create_server(
    checkpoint: Path | str,
    left_loops: int = 1,
    right_loops: int = 4,
    seed: int = 42,
    garbage_rows: int = 0,
    host: str = "127.0.0.1",
    port: int = 8765,
    right_checkpoint: Path | str | None = None,
    teacher_style: str = "combo",
) -> tuple[ThreadingHTTPServer, ArenaMatch]:
    left_model, _ = load_tetris_checkpoint(checkpoint)
    if right_checkpoint is not None:
        right_model, _ = load_tetris_checkpoint(right_checkpoint)
        ckpt_label = f"{Path(checkpoint).name} vs {Path(right_checkpoint).name}"
    else:
        right_model = None
        ckpt_label = Path(checkpoint).name

    match = ArenaMatch(
        model=left_model,
        checkpoint_name=ckpt_label,
        left_loops=left_loops,
        right_loops=right_loops,
        seed=seed,
        garbage_rows=garbage_rows,
        right_model=right_model,
        teacher_style=teacher_style,
    )
    server = ThreadingHTTPServer((host, port), make_handler(match))
    return server, match


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch side-by-side Looped Transformer Tetris UI (loop=N vs loop=M)."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/tetris_varloop_4.pt"),
        help="Shared checkpoint (or Left checkpoint if --right-checkpoint is set).",
    )
    parser.add_argument(
        "--right-checkpoint",
        type=Path,
        default=None,
        help="Optional separate checkpoint for the Right player.",
    )
    parser.add_argument(
        "--teacher-style",
        type=str,
        default="combo",
        choices=["combo", "flat"],
    )
    parser.add_argument("--left-loops", type=int, default=1, help="Initial loop count for Left.")
    parser.add_argument("--right-loops", type=int, default=4, help="Initial loop count for Right.")
    parser.add_argument("--seed", type=int, default=42, help="Initial matched 7-bag seed.")
    parser.add_argument(
        "--garbage-rows", type=int, default=0, help="Initial garbage rows on both boards."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server, match = create_server(
        checkpoint=args.checkpoint,
        right_checkpoint=args.right_checkpoint,
        teacher_style=args.teacher_style,
        left_loops=args.left_loops,
        right_loops=args.right_loops,
        seed=args.seed,
        garbage_rows=args.garbage_rows,
        host=args.host,
        port=args.port,
    )
    url = f"http://{args.host}:{args.port}"
    print(
        f"MiniInkling Tetris Arena running at {url}\n"
        f"  Checkpoint : {args.checkpoint} ({match.total_params:,} shared params)\n"
        f"  Matchup    : loop={args.left_loops} (depth={match.cfg.effective_layers(args.left_loops)}) "
        f"vs loop={args.right_loops} (depth={match.cfg.effective_layers(args.right_loops)})\n"
        f"  Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Tetris Arena.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
