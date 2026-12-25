"""RoBERTa detector with optional stylometric features and Group DRO.

The lowest (12 - TRAIN_LAYERS) layers are frozen, so their output is computed
once and cached; only the top layers and the head are trained in each run.
With TRAIN_LAYERS=12 the embedding layer's output is cached and every encoder
layer is fine-tuned.

    python src/transformer.py          # build the cache
"""
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import config as C

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def autocast():
    """Half precision on a GPU (faster, less memory); no effect on a CPU."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda")


def cache_paths():
    tag = f"{C.ENCODER.split('/')[-1]}_top{C.TRAIN_LAYERS}_len{C.MAX_LEN}"
    return C.CACHE / f"{tag}.npy", C.CACHE / f"{tag}_lengths.npy"


def additive_mask(lengths, width):
    keep = torch.arange(width)[None, :] < lengths[:, None]
    mask = torch.zeros(len(lengths), 1, 1, width)
    return mask.masked_fill(~keep[:, None, None, :], -1e4)


def layer_out(layer, h, mask):
    out = layer(h, attention_mask=mask)
    return out[0] if isinstance(out, tuple) else out


@torch.inference_mode()
def build_cache(texts, batch_size=16):
    if cache_paths()[0].exists():
        print("cache already built")
        return
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.ENCODER)
    model = AutoModel.from_pretrained(C.ENCODER, add_pooling_layer=False).to(DEVICE).eval()
    frozen = model.encoder.layer[:len(model.encoder.layer) - C.TRAIN_LAYERS]
    path, len_path = cache_paths()
    C.CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npy")
    store = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(
        len(texts), C.MAX_LEN, model.config.hidden_size))
    lengths = np.zeros(len(texts), dtype=np.int64)
    order, start = np.argsort([len(t) for t in texts]), time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=C.MAX_LEN)
        n = enc["attention_mask"].sum(1)
        h = model.embeddings(input_ids=enc["input_ids"].to(DEVICE))
        mask = additive_mask(n, h.shape[1]).to(DEVICE)
        for layer in frozen:
            h = layer_out(layer, h, mask)
        store[idx, :h.shape[1]] = h.cpu().numpy().astype(np.float16)
        lengths[idx] = n.numpy()
        if (b // batch_size) % 50 == 0:
            print(f"encoder {b + len(idx)}/{len(texts)}  {time.time() - start:.0f}s", flush=True)
    store.flush()
    del store
    np.save(len_path, lengths)
    tmp.replace(path)


class Detector(nn.Module):
    def __init__(self, layers, hidden, n_style):
        super().__init__()
        self.layers = layers
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden + n_style, 128),
                                  nn.Tanh(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, h, mask, style):
        for layer in self.layers:
            h = layer_out(layer, h, mask)
        keep = (mask[:, 0, 0, :, None] == 0).float()
        pooled = (h * keep).sum(1) / keep.sum(1)
        return self.head(torch.cat([pooled, style], 1)).squeeze(1)


_TOP = None


def top_layers():
    global _TOP
    if _TOP is None:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(C.ENCODER, add_pooling_layer=False)
        _TOP = (model.encoder.layer[-C.TRAIN_LAYERS:], model.config.hidden_size)
    return copy.deepcopy(_TOP[0]), _TOP[1]


class GroupDRO:
    """Online Group DRO (Sagawa et al., 2020): exponentiated-gradient weights q
    that move towards the groups with the highest current loss."""

    def __init__(self, n_groups, eta):
        self.q, self.eta = torch.ones(n_groups) / n_groups, eta

    def __call__(self, losses, groups):
        present = groups.unique()
        means = {int(g): losses[groups == g].mean() for g in present}
        for g, m in means.items():
            self.q[g] *= float(torch.exp(self.eta * m.detach().cpu()))
        self.q /= self.q.sum()
        weight = sum(self.q[g] for g in means)          # groups absent from the batch
        return sum(self.q[g] / weight * m for g, m in means.items())


def batches(rows, groups, rng, balanced):
    """Shuffled batches. balanced=True samples groups equally, as in Group DRO."""
    if balanced:
        names, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        p = (1 / counts)[inverse] / len(names)
        pick = rng.choice(len(rows), len(rows), p=p / p.sum())
    else:
        pick = rng.permutation(len(rows))
    return [pick[i:i + C.BATCH] for i in range(0, len(pick), C.BATCH)]


class Runner:
    def __init__(self, style):
        path, len_path = cache_paths()
        self.hidden = np.load(path, mmap_mode="r")
        self.lengths = np.load(len_path)
        self.style = np.asarray(style, dtype=np.float32)
        if len(self.hidden) != len(self.style):
            raise ValueError("Encoder cache does not match dataset.csv: delete data/cache and rebuild")

    def _batch(self, rows, style):
        n = self.lengths[rows]
        width = int(n.max())
        h = torch.from_numpy(np.stack([self.hidden[r, :width] for r in rows]).astype(np.float32))
        return (h.to(DEVICE), additive_mask(torch.from_numpy(n), width).to(DEVICE),
                torch.from_numpy(style[rows]).to(DEVICE))

    def fit_predict(self, train, labels, groups, predict, seed, use_style, dro, max_steps=None):
        """train/predict: row numbers; labels/groups: arrays aligned with train."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if use_style:
            mu, sd = self.style[train].mean(0), self.style[train].std(0) + 1e-6
            style = np.clip((self.style - mu) / sd, -5, 5)
        else:
            style = np.zeros((len(self.style), 0), dtype=np.float32)
        layers, hidden = top_layers()
        model = Detector(layers, hidden, style.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW([dict(params=model.layers.parameters(), lr=C.LR),
                                 dict(params=model.head.parameters(), lr=C.HEAD_LR)],
                                weight_decay=0.01)
        steps = C.EPOCHS * int(np.ceil(len(train) / C.BATCH))
        warm = max(1, steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
        y = torch.tensor(labels, dtype=torch.float32)
        g = torch.tensor(groups)
        robust = GroupDRO(int(g.max()) + 1, C.DRO_ETA) if dro else None
        bce = nn.BCEWithLogitsLoss(reduction="none")
        scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
        model.train()
        done = 0
        for _ in range(C.EPOCHS):
            for pick in batches(train, groups, rng, balanced=dro):
                with autocast():
                    logits = model(*self._batch(train[pick], style))
                loss = bce(logits.float(), y[pick].to(DEVICE))
                loss = robust(loss, g[pick]) if dro else loss.mean()
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                done += 1
                if max_steps and done >= max_steps:
                    return None
        model.eval()
        scores = np.zeros(len(predict))
        order = np.argsort(self.lengths[predict])
        with torch.inference_mode(), autocast():
            for i in range(0, len(order), 32):
                j = order[i:i + 32]
                scores[j] = model(*self._batch(predict[j], style)).double().cpu().numpy()
        return scores       # logits: 0 is probability 0.5


if __name__ == "__main__":
    build_cache(pd.read_csv(C.PROCESSED / "dataset.csv").text.tolist())
    print("saved", cache_paths()[0])
