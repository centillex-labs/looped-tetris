"""Head-to-head Tetris Arena for comparing loop=N vs loop=M.

Usage examples:
  # Compare one variable-loop checkpoint across loop=1,2,3,4,6,8 on matched seeds:
  uv run python -m looped_transformer.tetris_compare \
      --checkpoint checkpoints/tetris_varloop.pt --loops 1 2 3 4 6 --games 20

  # Compare two fixed-loop checkpoints (e.g., trained with loop=1 vs loop=4):
  uv run python -m looped_transformer.tetris_compare \
      --checkpoints checkpoints/tetris_loop1.pt checkpoints/tetris_loop4.pt --games 20

  # Watch a live ASCII game played at loop=4:
  uv run python -m looped_transformer.tetris_compare \
      --checkpoint checkpoints/tetris_varloop.pt --watch --num-loops 4 --seed 7
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from looped_transformer.model import TetrisMiniInkling
from looped_transformer.tetris_env import PIECE_NAMES, ExpertTeacher, TetrisEnv
from looped_transformer.tetris_train import load_tetris_checkpoint


@dataclass
class ArenaResult:
    label: str
    num_loops: int
    effective_layers: int
    total_params: int
    lines_per_game: list[int]
    pieces_per_game: list[int]
    scores_per_game: list[int]
    expert_top1: float
    mean_regret: float
    ms_per_move: float

    @property
    def mean_lines(self) -> float:
        return statistics.mean(self.lines_per_game)

    @property
    def median_lines(self) -> float:
        return statistics.median(self.lines_per_game)

    @property
    def max_lines(self) -> int:
        return max(self.lines_per_game)

    @property
    def mean_pieces(self) -> float:
        return statistics.mean(self.pieces_per_game)

    @property
    def mean_score(self) -> float:
        return statistics.mean(self.scores_per_game)


def play_games(
    model: TetrisMiniInkling,
    num_loops: int,
    seeds: list[int],
    max_pieces: int = 250,
    label: str | None = None,
    device: str = "cpu",
    eval_teacher: ExpertTeacher | None = None,
    verbose: bool = False,
) -> ArenaResult:
    """Play `len(seeds)` Tetris games with `model` using exactly `num_loops` core passes."""
    model.eval()
    cfg = model.config
    dev = torch.device(device)
    teacher = eval_teacher or ExpertTeacher(
        height=cfg.board_height, width=cfg.board_width, lookahead=1, style="combo"
    )

    lines_list: list[int] = []
    pieces_list: list[int] = []
    scores_list: list[int] = []

    total_moves = 0
    total_infer_sec = 0.0
    expert_hits = 0
    regret_sum = 0.0
    regret_count = 0

    with torch.no_grad():
        for seed in seeds:
            env = TetrisEnv(height=cfg.board_height, width=cfg.board_width, seed=seed)
            while not env.done and env.pieces_placed < max_pieces:
                board, cur_p, nxt_p, vmask = env.observe()

                b_t = torch.from_numpy(board).unsqueeze(0).to(dev)
                c_t = torch.tensor([cur_p], dtype=torch.long, device=dev)
                n_t = torch.tensor([nxt_p], dtype=torch.long, device=dev)
                m_t = torch.from_numpy(vmask).unsqueeze(0).to(dev)

                t0 = time.perf_counter()
                logits = model(b_t, c_t, n_t, valid_mask=m_t, num_loops=num_loops)
                total_infer_sec += time.perf_counter() - t0

                action = int(logits.argmax(dim=-1).item())
                total_moves += 1

                # Measure agreement & regret vs heuristic expert on every 2nd move for speed
                if total_moves % 2 == 1:
                    q, best_act = teacher.score_actions(env.rows, cur_p, nxt_p)
                    if action == best_act:
                        expert_hits += 1
                    regret_sum += max(0.0, float(q[best_act] - q[action]))
                    regret_count += 1

                env.step(action)

            lines_list.append(env.lines_cleared)
            pieces_list.append(env.pieces_placed)
            scores_list.append(env.score)

    res = ArenaResult(
        label=label or f"loop={num_loops}",
        num_loops=num_loops,
        effective_layers=cfg.effective_layers(num_loops),
        total_params=model.parameter_summary()["total"],
        lines_per_game=lines_list,
        pieces_per_game=pieces_list,
        scores_per_game=scores_list,
        expert_top1=expert_hits / max(1, regret_count),
        mean_regret=regret_sum / max(1, regret_count),
        ms_per_move=(total_infer_sec * 1000.0) / max(1, total_moves),
    )
    if verbose:
        print(
            f"[arena] {res.label:<14} | depth={res.effective_layers:2d} | "
            f"lines={res.mean_lines:6.2f} | pieces={res.mean_pieces:5.1f} | "
            f"ExpTop1={res.expert_top1*100:5.1f}% | regret={res.mean_regret:5.2f} | "
            f"{res.ms_per_move:5.2f} ms/mv",
            flush=True,
        )
    return res


def format_action(action_id: int, width: int) -> str:
    rot = action_id // width
    col = action_id % width
    return f"(rot={rot}, col={col})"


def print_comparison_table(results: list[ArenaResult], title: str) -> None:
    print()
    print("=" * 104)
    print(f" {title}")
    print("=" * 104)
    header = (
        f"{'Variant':<18} | {'Loops':>5} | {'Depth':>5} | {'Params':>9} | "
        f"{'Lines (mean/max)':>16} | {'Pieces':>7} | {'Score':>7} | "
        f"{'ExpTop1':>7} | {'Regret':>6} | {'ms/mv':>6}"
    )
    print(header)
    print("-" * 104)
    for r in results:
        lines_str = f"{r.mean_lines:6.2f} / {r.max_lines:<4d}"
        print(
            f"{r.label:<18} | {r.num_loops:>5d} | {r.effective_layers:>5d} | "
            f"{r.total_params:>9,d} | {lines_str:>16} | {r.mean_pieces:>7.1f} | "
            f"{r.mean_score:>7.0f} | {r.expert_top1*100:>6.1f}% | "
            f"{r.mean_regret:>6.2f} | {r.ms_per_move:>6.2f}"
        )
    print("=" * 104)


def print_head_to_head(a: ArenaResult, b: ArenaResult) -> None:
    wins_a = sum(1 for la, lb in zip(a.lines_per_game, b.lines_per_game) if la > lb)
    wins_b = sum(1 for la, lb in zip(a.lines_per_game, b.lines_per_game) if lb > la)
    ties = len(a.lines_per_game) - wins_a - wins_b

    p_wins_a = sum(1 for pa, pb in zip(a.pieces_per_game, b.pieces_per_game) if pa > pb)
    p_wins_b = sum(1 for pa, pb in zip(a.pieces_per_game, b.pieces_per_game) if pb > pa)
    p_ties = len(a.pieces_per_game) - p_wins_a - p_wins_b

    print(
        f"\nHead-to-Head ({len(a.lines_per_game)} matched-seed games): "
        f"[{a.label}] vs [{b.label}]"
    )
    print(
        f"  Lines cleared : {b.label} wins {wins_b}, {a.label} wins {wins_a}, ties {ties} "
        f"(delta: {b.mean_lines - a.mean_lines:+.2f} lines/game)"
    )
    print(
        f"  Pieces survived: {b.label} wins {p_wins_b}, {a.label} wins {p_wins_a}, ties {p_ties} "
        f"(delta: {b.mean_pieces - a.mean_pieces:+.1f} pieces/game)"
    )


def inspect_mind_changes(
    model: TetrisMiniInkling,
    loop_n: int,
    loop_m: int,
    seed: int = 100,
    max_examples: int = 2,
    search_steps: int = 80,
) -> None:
    """Find live board states where loop=N and loop=M disagree, and show latent evolution."""
    cfg = model.config
    env = TetrisEnv(height=cfg.board_height, width=cfg.board_width, seed=seed)
    teacher = ExpertTeacher(height=cfg.board_height, width=cfg.board_width, lookahead=1)

    max_k = max(loop_n, loop_m)
    shown = 0
    print(f"\n--- Move-Evolution Trace: Where loop={loop_n} vs loop={loop_m} disagree ---")

    with torch.no_grad():
        for step in range(search_steps):
            if env.done or shown >= max_examples:
                break
            board, cur_p, nxt_p, vmask = env.observe()
            b_t = torch.from_numpy(board).unsqueeze(0)
            c_t = torch.tensor([cur_p], dtype=torch.long)
            n_t = torch.tensor([nxt_p], dtype=torch.long)
            m_t = torch.from_numpy(vmask).unsqueeze(0)

            out = model(
                b_t,
                c_t,
                n_t,
                valid_mask=m_t,
                num_loops=max_k,
                return_loop_logits=True,
                return_loop_stats=True,
            )
            loop_logits = out["loop_logits"]
            deltas = out["rel_deltas"]

            act_n = int(loop_logits[loop_n - 1].argmax(dim=-1).item())
            act_m = int(loop_logits[loop_m - 1].argmax(dim=-1).item())

            if act_n != act_m and env.pieces_placed >= 8:
                q, best_act = teacher.score_actions(env.rows, cur_p, nxt_p)
                if q[act_m] > q[act_n] + 1.5:
                    shown += 1
                    print(
                        f"\n[Board #{shown} | step={step}, piece={PIECE_NAMES[cur_p]}, "
                        f"next={PIECE_NAMES[nxt_p]}]"
                    )
                    print(
                        f"  Expert best : {format_action(best_act, cfg.board_width)} "
                        f"(Q={q[best_act]:.2f})"
                    )
                    for k in range(1, max_k + 1):
                        probs = F.softmax(loop_logits[k - 1], dim=-1)[0]
                        ak = int(probs.argmax().item())
                        conf = float(probs[ak].item())
                        regret = float(q[best_act] - q[ak])
                        mark = " <-- loop=N" if k == loop_n else (" <-- loop=M" if k == loop_m else "")
                        print(
                            f"  loop={k:2d}     : {format_action(ak, cfg.board_width)} "
                            f"conf={conf*100:5.1f}%  Q={q[ak]:7.2f}  regret={regret:5.2f}  "
                            f"latent_delta={deltas[k-1]:.3f}{mark}"
                        )
                    # Show bottom 10 rows of the board with loop=M's chosen placement
                    rendered = env.render(highlight_action=act_m).splitlines()
                    # Print header + border + bottom 10 rows + footer
                    trimmed = [rendered[0], rendered[1]] + rendered[-12:]
                    print("\n".join("  " + line for line in trimmed))

            # Advance game using loop=M
            env.step(act_m)

    if shown == 0:
        print(f"  (No strong disagreements found in first {search_steps} steps on seed={seed}.)")


def watch_game(
    model: TetrisMiniInkling,
    num_loops: int,
    seed: int = 7,
    max_pieces: int = 80,
    delay: float = 0.12,
) -> None:
    """Render a live ASCII Tetris game played by TetrisMiniInkling at `num_loops`."""
    cfg = model.config
    env = TetrisEnv(height=cfg.board_height, width=cfg.board_width, seed=seed)

    print(
        f"Watching TetrisMiniInkling (loop={num_loops}, effective_depth="
        f"{cfg.effective_layers(num_loops)}, seed={seed})"
    )
    with torch.no_grad():
        while not env.done and env.pieces_placed < max_pieces:
            board, cur_p, nxt_p, vmask = env.observe()
            out = model(
                torch.from_numpy(board).unsqueeze(0),
                torch.tensor([cur_p], dtype=torch.long),
                torch.tensor([nxt_p], dtype=torch.long),
                valid_mask=torch.from_numpy(vmask).unsqueeze(0),
                num_loops=num_loops,
                return_loop_logits=True,
            )
            action = int(out["logits"].argmax(dim=-1).item())
            loop_preds = [
                format_action(int(lg.argmax(dim=-1).item()), cfg.board_width)
                for lg in out["loop_logits"]
            ]
            print("\033[H\033[J", end="")
            print(f"TetrisMiniInkling | num_loops={num_loops} (depth={cfg.effective_layers(num_loops)})")
            print(f"Per-loop plan: {' -> '.join(loop_preds)}")
            print(env.render(highlight_action=action))
            if delay > 0:
                time.sleep(delay)
            env.step(action)

    print(
        f"\nGame finished! Lines={env.lines_cleared}, "
        f"Pieces={env.pieces_placed}, Score={env.score}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare loop=N vs loop=M playing Tetris.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Single checkpoint to evaluate across multiple --loops values.",
    )
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="+",
        default=None,
        help="Multiple checkpoints (e.g. trained at fixed loop=N vs loop=M) to compare.",
    )
    parser.add_argument(
        "--loops",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 6],
        help="Loop counts to compare when using --checkpoint.",
    )
    parser.add_argument("--games", type=int, default=20, help="Matched-seed games per variant.")
    parser.add_argument("--max-pieces", type=int, default=200, help="Piece cap per game.")
    parser.add_argument("--seed", type=int, default=100, help="Starting seed for matched games.")
    parser.add_argument("--watch", action="store_true", help="Watch a live ASCII Tetris game.")
    parser.add_argument("--num-loops", type=int, default=4, help="Loop count for --watch mode.")
    parser.add_argument("--delay", type=float, default=0.12, help="Frame delay in --watch mode.")
    parser.add_argument(
        "--no-trace",
        action="store_true",
        help="Skip printing board-level move-evolution traces.",
    )
    args = parser.parse_args()

    seeds = [args.seed + i for i in range(args.games)]

    if args.watch:
        ckpt = args.checkpoint or (args.checkpoints[0] if args.checkpoints else None)
        if ckpt is None:
            raise SystemExit("Provide --checkpoint for --watch mode.")
        model, _ = load_tetris_checkpoint(ckpt)
        watch_game(
            model,
            num_loops=args.num_loops,
            seed=args.seed,
            max_pieces=args.max_pieces,
            delay=args.delay,
        )
        return

    if args.checkpoints:
        results: list[ArenaResult] = []
        for idx, ckpt in enumerate(args.checkpoints):
            model, meta = load_tetris_checkpoint(ckpt)
            k = (
                args.loops[idx]
                if len(args.loops) == len(args.checkpoints)
                else model.config.num_loops
            )
            label = f"{ckpt.stem}(L={k})"
            res = play_games(
                model,
                num_loops=k,
                seeds=seeds,
                max_pieces=args.max_pieces,
                label=label,
                verbose=True,
            )
            results.append(res)
        print_comparison_table(results, title="Tetris Arena: Fixed-Loop Checkpoints Comparison")
        if len(results) >= 2:
            print_head_to_head(results[0], results[-1])
        return

    if args.checkpoint is None:
        raise SystemExit("Provide either --checkpoint or --checkpoints.")

    model, _ = load_tetris_checkpoint(args.checkpoint)
    results = []
    for k in args.loops:
        res = play_games(
            model,
            num_loops=k,
            seeds=seeds,
            max_pieces=args.max_pieces,
            label=f"loop={k}",
            verbose=True,
        )
        results.append(res)

    print_comparison_table(
        results,
        title=f"Tetris Arena: Same Weights ({args.checkpoint.name}) at Different Loop Counts",
    )
    if len(results) >= 2:
        print_head_to_head(results[0], results[-1])
        if not args.no_trace:
            inspect_mind_changes(
                model, loop_n=args.loops[0], loop_m=args.loops[-1], seed=args.seed
            )


if __name__ == "__main__":
    main()
