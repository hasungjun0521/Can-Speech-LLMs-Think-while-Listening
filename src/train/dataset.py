"""Training samples read from the stage-3 chunks via mmap (low host RAM)."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from data import layout as L


class ChunkIndex:
    def __init__(self, data_dir, holdout=1000):
        self.files, items = [], []
        for js in sorted(Path(data_dir).glob("s*_c*.json")):
            meta = json.load(open(js))
            self.files.append(str(js.with_suffix(".npy")))
            items += [(len(self.files) - 1, off, s["T"]) for s, off in zip(meta["samples"], meta["offsets"])]
        random.Random(1234).shuffle(items)
        self.items = items[holdout:]  # the first `holdout` shuffled samples are never trained on
        self._mm = {}

    def __len__(self):
        return len(self.items)

    def get(self, i, no_asr=False):
        fi, off, T = self.items[i]
        if fi not in self._mm:
            self._mm[fi] = np.load(self.files[fi], mmap_mode="r")
        x = np.array(self._mm[fi][:, off : off + T], dtype=np.int64)
        codes, role = x[:17], x[17]
        if no_asr:
            # "w/o Streaming User ASR": same sequence with ASR words and their EPAD markers set to PAD
            text = codes[0]
            asr = role == L.R_ASR
            epad_before_asr = np.zeros_like(asr)
            epad_before_asr[:-1] = (text[:-1] == L.EPAD) & asr[1:]
            text[asr | epad_before_asr] = L.PAD
        return codes


def batches(index, rank, world, mb, seed, window=2048):
    """Infinite, deterministic stream of length-bucketed micro-batches for this rank."""
    epoch = 0
    while True:
        order = list(range(len(index)))
        random.Random(seed + epoch).shuffle(order)
        order = order[rank::world]
        for w in range(0, len(order) - mb + 1, window):
            win = sorted(order[w : w + window], key=lambda i: index.items[i][2])
            mbs = [win[j : j + mb] for j in range(0, len(win) - mb + 1, mb)]
            random.Random(seed + epoch * 7919 + w).shuffle(mbs)
            yield from mbs
        epoch += 1


def collate(seqs):
    out = torch.full((len(seqs), 17, max(s.shape[1] for s in seqs)), -1, dtype=torch.long)  # -1: Moshi zero token, no input/loss
    for i, s in enumerate(seqs):
        out[i, :, : s.shape[1]] = torch.from_numpy(s)
    return out
