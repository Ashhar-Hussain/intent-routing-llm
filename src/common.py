"""Shared data, noise and metrics, used by the CPU baselines and the Colab GPU notebook."""

from __future__ import annotations

import random
import re

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SEED = 42

# Neighbouring keys on a QWERTY keyboard, for realistic typos.
KEYBOARD = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok",
    "o": "ipl", "p": "o", "a": "qsz", "s": "awdz", "d": "sefx", "f": "drgc", "g": "fthv", "h": "gyjb",
    "j": "hukn", "k": "jilm", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb",
    "b": "vghn", "n": "bhjm", "m": "njk",
}


def load_banking77():
    """Train/validation/test splits and label names. Validation is 10% of train, stratified."""
    ds = load_dataset("PolyAI/banking77")
    names = ds["train"].features["label"].names
    tr_text, va_text, tr_y, va_y = train_test_split(
        ds["train"]["text"], ds["train"]["label"], test_size=0.1, stratify=ds["train"]["label"], random_state=SEED
    )
    return {
        "train": (list(tr_text), list(tr_y)),
        "val": (list(va_text), list(va_y)),
        "test": (list(ds["test"]["text"]), list(ds["test"]["label"])),
        "names": names,
    }


def add_typos(text: str, rate: float = 0.15, seed: int = SEED) -> str:
    """Give each word longer than 3 letters one random typo with probability `rate`."""
    rng = random.Random(f"{seed}:{text}")
    out = []
    for word in text.split(" "):
        letters = re.sub(r"[^A-Za-z]", "", word)
        if len(letters) > 3 and rng.random() < rate:
            i = rng.randrange(1, len(word) - 1) if len(word) > 2 else 0
            op = rng.choice(["swap", "drop", "double", "neighbour"])
            ch = word[i]
            if op == "swap" and i + 1 < len(word):
                word = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
            elif op == "drop":
                word = word[:i] + word[i + 1 :]
            elif op == "double":
                word = word[:i] + ch + word[i:]
            elif ch.lower() in KEYBOARD:
                word = word[:i] + rng.choice(KEYBOARD[ch.lower()]) + word[i + 1 :]
        out.append(word)
    return " ".join(out)


def scores(y_true, y_pred, n_boot: int = 1000, seed: int = SEED) -> dict:
    """Accuracy and macro-F1 with 95% bootstrap intervals over test messages."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    acc, f1 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        acc.append(accuracy_score(y_true[idx], y_pred[idx]))
        f1.append(f1_score(y_true[idx], y_pred[idx], average="macro"))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_ci": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "macro_f1_ci": [float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))],
    }


def label_from_text(output: str, names: list[str]) -> int:
    """Map an LLM's text answer to a label id: exact name first (any case), then the name with most shared words."""
    lowered = [n.lower() for n in names]
    clean = output.strip().split("\n")[0].strip().strip(".\"'`").lower().replace(" ", "_")
    if clean in lowered:
        return lowered.index(clean)
    toks = set(re.findall(r"[a-z]+", clean))
    return max(range(len(names)), key=lambda i: len(toks & set(lowered[i].split("_"))))


def is_exact_label(output: str, names: list[str]) -> bool:
    """True when the answer is exactly one of the label names (ignoring case, quotes and a trailing full stop)."""
    clean = output.strip().split("\n")[0].strip().strip(".\"'`").lower().replace(" ", "_")
    return clean in {n.lower() for n in names}
