"""Toy training script for the mini GPT model."""

import argparse
from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


def build_tokenizer(text: str) -> Tuple[Callable[[str], torch.Tensor], Callable[[torch.Tensor], str], int]:
    """Create simple character-level encode/decode functions.

    Args:
        text: Corpus used to derive the character vocabulary.

    Returns:
        A tuple of (encode, decode, vocab_size) where encode maps strings to token
        tensors, decode maps tensors back to strings, and vocab_size is the
        number of unique characters.
    """
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}

    def encode(s: str) -> torch.Tensor:
        return torch.tensor([stoi[c] for c in s], dtype=torch.long)

    def decode(tokens: torch.Tensor) -> str:
        return "".join([itos[int(i)] for i in tokens])

    return encode, decode, len(chars)


def prepare_data(text: str, block_size: int) -> Tuple[torch.Tensor, torch.Tensor, Callable[[torch.Tensor], str], int]:
    """Tokenize text and return train/validation splits.

    Args:
        text: Raw training text.
        block_size: Context length; text must exceed this length.

    Returns:
        train_data: Tokenized training split.
        val_data: Tokenized validation split.
        decode: Function that maps token tensors to strings.
        vocab_size: Number of unique tokens discovered.

    Raises:
        ValueError: If the text is shorter than block_size + 1.
    """
    encode, decode, vocab_size = build_tokenizer(text)
    data = encode(text)
    if len(data) <= block_size + 1:
        raise ValueError("Text is too short for the configured block size; provide more text or lower block size.")
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]
    return train_data, val_data, decode, vocab_size


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample random chunks of text for training.

    Args:
        data: Tokenized sequence to sample from.
        block_size: Context length for each sample.
        batch_size: Number of sequences per batch.
        device: Target device.

    Returns:
        x: Input tokens shaped (batch_size, block_size).
        y: Next-token targets shifted by one position.
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def estimate_loss(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device,
    eval_iters: int = 20,
) -> Dict[str, float]:
    """Compute average train and validation losses.

    Args:
        model: GPT model under evaluation.
        train_data: Tokenized training split.
        val_data: Tokenized validation split.
        block_size: Context length for batches.
        batch_size: Number of sequences per batch.
        device: Target device.
        eval_iters: Iterations per split for averaging.

    Returns:
        Mapping with keys `train` and `val` containing mean losses.
    """
    out = {}
    model.eval()
    with torch.no_grad():
        for split, data in [("train", train_data), ("val", val_data)]:
            losses = []
            for _ in range(eval_iters):
                x, y = get_batch(data, block_size, batch_size, device)
                _, loss = model(x, y)
                losses.append(loss.item())
            out[split] = sum(losses) / len(losses)
    model.train()
    return out


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for training.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="Train a tiny GPT model on toy data.")
    parser.add_argument("--text-file", type=str, default=None, help="Optional path to a training text file.")
    parser.add_argument("--block-size", type=int, default=64, help="Context length for the model.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--n-layer", type=int, default=4, help="Number of transformer blocks.")
    parser.add_argument("--n-head", type=int, default=4, help="Number of attention heads.")
    parser.add_argument("--n-embd", type=int, default=128, help="Embedding dimension.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability.")
    parser.add_argument("--max-iters", type=int, default=200, help="Number of training iterations.")
    parser.add_argument("--eval-interval", type=int, default=50, help="How often to report eval losses.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate for AdamW.")
    return parser.parse_args()


def main() -> None:
    """Entry point to train and sample from the mini GPT model."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.text_file:
        with open(args.text_file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = (
            "mini gpt demonstrates a tiny decoder-only transformer for teaching. "
            "it is small enough to train quickly but shows how attention, residual connections, "
            "and token/positional embeddings fit together. "
        ) * 50

    train_data, val_data, decode, vocab_size = prepare_data(text, args.block_size)

    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for step in range(args.max_iters):
        x, y = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % args.eval_interval == 0 or step == args.max_iters - 1:
            losses = estimate_loss(
                model, train_data, val_data, args.block_size, args.batch_size, device, eval_iters=20
            )
            print(f"step {step:04d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")

    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=128)[0].tolist()
    print("Sampled text:")
    print(decode(torch.tensor(generated)))


if __name__ == "__main__":
    torch.manual_seed(42)
    main()
