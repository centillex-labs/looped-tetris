# MiniInkling Looped Transformer — Tetris Edition

A tiny (~500K parameter), CPU-friendly **Looped Transformer** modeled after Thinking Machines Lab's **Inkling-2-Mini** / **TML-d24-varloop-research** architecture, trained to play **standard 10×20 Tetris** so you can directly compare **`loop=N` vs `loop=M`** on live gameplay.

## Architecture (`TetrisMiniInkling`)

Preserves Inkling-2-Mini's **1:2:1 physical layer ratio** (`Prelude : Core : Coda`) at a tiny scale:

```text
Board (20x10) + Current Piece + Next Piece
   │  (10 column tokens + 20 row tokens + 2 piece tokens = 32 tokens)
   ▼
[ Prelude ]           1 Transformer block (runs 1×)
   │
   ▼  ◄───────────────────────────────┐
[ Looped Core ]       2 Transformer   │ × K loops (shared weights)
   │                  blocks          │ + Low-Rank Inter-Loop Gate
   └──────────────────────────────────┘   (re-anchors to prelude output)
   │
   ▼
[ Coda ]              1 Transformer block (runs 1×)
   │
   ▼
Per-Column Action Head -> 40 placement logits (4 rotations × 10 columns)
```

- **Modern blocks**: RMSNorm, RoPE (Rotary Positional Embeddings), bidirectional SDPA attention, SwiGLU MLP.
- **Zero parameter growth with loops**: Changing `loop=1` to `loop=4` or `loop=8` uses the **exact same 501K physical weights** while scaling effective depth from `4` → `10` → `18` layers (`1 + 2*K + 1`).
- **Low-Rank Inter-Loop Gate**: Re-injects prelude features into the recurrent latent state between passes without fixed loop-index embeddings, enabling test-time extrapolation to `loop=M > N_train`.

## Quickstart

### 1. Train a variable-loop Tetris model (one checkpoint works at any `loop=K`)

```bash
uv run python -m looped_transformer.tetris_train \
  --samples 20000 --loop-mode deep_sup --num-loops 4 \
  --epochs 14 --save checkpoints/tetris_varloop_4.pt
```

### 2. Compare `loop=N` vs `loop=M` on matched-seed Tetris games

```bash
uv run python -m looped_transformer.tetris_compare \
  --checkpoint checkpoints/tetris_varloop_4.pt \
  --loops 1 2 3 4 6 --games 20
```

This runs every loop count on the **exact same 7-bag piece sequences**, reporting lines cleared, survival pieces, score, agreement with the heuristic expert, regret, latency (`ms/move`), head-to-head win rate, and live board snapshots showing how the model changes its chosen placement across loops.

### 3. Compare two fixed-loop models (trained at `loop=N` vs `loop=M`, identical parameter count)

```bash
uv run python -m looped_transformer.tetris_train \
  --samples 20000 --loop-mode fixed --num-loops 1 \
  --epochs 14 --save checkpoints/tetris_fixed_loop1.pt

uv run python -m looped_transformer.tetris_train \
  --samples 20000 --loop-mode fixed --num-loops 4 \
  --epochs 14 --save checkpoints/tetris_fixed_loop4.pt

uv run python -m looped_transformer.tetris_compare \
  --checkpoints checkpoints/tetris_fixed_loop1.pt checkpoints/tetris_fixed_loop4.pt \
  --games 20
```

### 4. Launch the Side-by-Side Web UI (`loop=1` vs `loop=4`)

```bash
uv run python -m looped_transformer.tetris_app \
  --checkpoint checkpoints/tetris_varloop_4.pt \
  --left-loops 1 --right-loops 4 --port 8765
```

Then open **http://127.0.0.1:8765** in your browser to watch `loop=1` play live against `loop=4` (with interactive loop selectors `1..8`, speed slider, garbage-row stress mode, expert ghost preview, and live per-loop thought traces).

### 5. Watch a live ASCII Tetris game in the terminal

```bash
uv run python -m looped_transformer.tetris_compare \
  --checkpoint checkpoints/tetris_varloop_4.pt \
  --watch --num-loops 4 --seed 7 --delay 0.12
```

## Project Layout

- `src/looped_transformer/model.py` — `MiniInkling` (causal LM) and `TetrisMiniInkling` (bidirectional Tetris policy) with `LowRankInterLoopGate`
- `src/looped_transformer/tetris_env.py` — Fast bitboard Tetris engine (7-bag randomizer, ASCII renderer) and El-Tetris/Dellacherie 1-ply / 2-ply expert teacher
- `src/looped_transformer/tetris_train.py` — Expert dataset collector (with recovery perturbations) and deep-supervision / fixed-loop trainer
- `src/looped_transformer/tetris_compare.py` — Matched-seed `loop=N` vs `loop=M` Tetris Arena, move-evolution tracer, and live ASCII watcher
- `src/looped_transformer/tasks.py` — Bonus multi-step algorithmic reasoning tasks (`var_chase`, `mod_chain`) for `MiniInkling`
- `tests/test_tetris_looped.py` — Unit tests (`uv run pytest -v`)
