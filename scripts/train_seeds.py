"""Train 10 alternative random seeds on the paper's plus_last_even config (vocab=12).

Usage (from repo root):
    python scripts/train_seeds.py
    python scripts/train_seeds.py 1 2 3
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checkpoint import save_checkpoint  # noqa: E402
from config_loader import get_generator_from_config, load_config  # noqa: E402
from data import (  # noqa: E402
    build_encoder_with_operators,
    generate_integer_string_data,
    get_batch_from_sequences,
    split_train_val_sequences,
)
from model import BigramLanguageModel  # noqa: E402
from training import estimate_loss  # noqa: E402


@torch.no_grad()
def compute_rule_accuracy(model, itos, val_sequences, block_size: int = 8) -> float:
    """Fraction of '+' positions whose argmax prediction is the most recent even number."""
    model.eval()
    plus_id = next(i for i, s in itos.items() if s == "+")
    even_ids = {i for i, s in itos.items() if s != "+" and int(s) % 2 == 0}
    correct = total = 0
    for seq in val_sequences:
        for s in range(0, len(seq) - block_size):
            x = seq[s : s + block_size]
            pred = model(torch.tensor([x]))[0][0].argmax(-1).tolist()
            for t in range(block_size):
                if x[t] == plus_id:
                    evens = [v for v in x[:t] if v in even_ids]
                    if evens:
                        total += 1
                        correct += int(pred[t] == evens[-1])
    model.train()
    return correct / max(total, 1)


def train_one_seed(seed: int) -> tuple[int, float, float, float, float]:
    """Train one plus_last_even model (vocab=12) for the given seed and save final checkpoint."""
    t0 = time.time()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    config = load_config("plus_last_even")
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    generator = get_generator_from_config(config)
    sequences = generate_integer_string_data(
        generator,
        num_sequences=data_cfg["num_sequences"],
        min_length=data_cfg["min_length"],
        max_length=data_cfg["max_length"],
    )
    encode, _decode, vocab_size, itos, stoi = build_encoder_with_operators(
        min_value=data_cfg["min_value"],
        max_value=data_cfg["max_value"],
        operators=generator.operators,
    )
    encoded_sequences = [encode(seq) for seq in sequences]
    train_sequences, val_sequences = split_train_val_sequences(encoded_sequences, train_ratio=0.9)

    block_size = model_cfg["block_size"]
    model = BigramLanguageModel(
        vocab_size=vocab_size,
        n_embd=model_cfg["n_embd"],
        block_size=block_size,
        num_heads=model_cfg["num_heads"],
        head_size=model_cfg["head_size"],
        use_residual=model_cfg.get("use_residual", True),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"])

    max_steps = train_cfg["max_steps"]
    batch_size = train_cfg["batch_size"]
    eval_iterations = train_cfg["eval_iterations"]
    eval_interval = 5000

    steps_for_plot = []
    train_loss_history = []
    val_loss_history = []
    rule_error_history = []

    for step in range(max_steps):
        if step % eval_interval == 0:
            losses = estimate_loss(model, train_sequences, val_sequences, block_size, batch_size, eval_iterations)
            rule_acc = compute_rule_accuracy(model, itos, val_sequences, block_size=block_size)
            steps_for_plot.append(step)
            train_loss_history.append(float(losses["train"]))
            val_loss_history.append(float(losses["validation"]))
            rule_error_history.append(1.0 - rule_acc)

        x, y = get_batch_from_sequences(train_sequences, block_size, batch_size)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    losses = estimate_loss(model, train_sequences, val_sequences, block_size, batch_size, eval_iterations)
    final_train_loss = float(losses["train"])
    final_val_loss = float(losses["validation"])
    rule_acc = compute_rule_accuracy(model, itos, val_sequences, block_size=block_size)
    steps_for_plot.append(max_steps)
    train_loss_history.append(final_train_loss)
    val_loss_history.append(final_val_loss)
    rule_error_history.append(1.0 - rule_acc)

    save_checkpoint(
        f"plus_last_even_seed_{seed}",
        model,
        train_sequences,
        val_sequences,
        itos,
        stoi,
        vocab_size,
        steps_for_plot,
        train_loss_history,
        val_loss_history,
        rule_error_history,
        model_cfg,
        eval_interval=eval_interval,
        step=None,
    )

    elapsed = time.time() - t0
    print(
        f"seed {seed:2d}: train_loss={final_train_loss:.4f}, "
        f"val_loss={final_val_loss:.4f}, rule_acc={rule_acc:.1%}, elapsed={elapsed:.1f}s",
        flush=True,
    )
    return seed, final_train_loss, final_val_loss, rule_acc, elapsed


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or list(range(1, 11))
    print(f"Training {len(seeds)} seeds with configs/plus_last_even.yaml (vocab=12): {seeds}", flush=True)
    with ProcessPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(train_one_seed, seeds))

    print("\nSummary:")
    print(f"{'Seed':>4}  {'Train Loss':>10}  {'Val Loss':>8}  {'Rule Acc':>8}  {'Time (s)':>8}")
    print("-" * 46)
    for seed, tr_loss, va_loss, acc, sec in sorted(results):
        print(f"{seed:4d}  {tr_loss:10.4f}  {va_loss:8.4f}  {acc:8.1%}  {sec:8.1f}")
