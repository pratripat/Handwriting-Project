"""
Step 1: handwriting image -> text (CRNN + CTC).

Manifest: a TSV file with a header row and these columns
    path    text    writer    split
- path:   image path, relative to --root
- text:   ground-truth transcription
- writer: writer id (unused here, needed later for the style encoder)
- split:  train | val | test

Usage
    python htr_crnn.py train   --manifest data/manifest.tsv --root data/ --epochs 60
    python htr_crnn.py train   --manifest data/manifest.tsv --root data/ --limit 64 --epochs 150   # overfit sanity check
    python htr_crnn.py predict --ckpt htr_best.pt img1.png img2.png
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

H = 64          # every image is resized to this height
MAX_W = 1600    # width cap (keep it above your longest line, or labels get cut off)
DOWNSAMPLE = 4  # CNN shrinks width by 4 -> one CTC time step per 4 pixels


# ----------------------------------------------------------------- charset
class Charset:
    """Index 0 is the CTC blank; real characters start at 1."""

    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.idx = {c: i + 1 for i, c in enumerate(self.chars)}

    def __len__(self):
        return len(self.chars) + 1

    def encode(self, s):
        return [self.idx[c] for c in s if c in self.idx]

    def decode(self, ids):
        """Greedy CTC decode: collapse repeats, then drop blanks."""
        out, prev = [], 0
        for i in ids:
            if i != 0 and i != prev:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)


# ------------------------------------------------------------------- data
AUG = T.Compose([
    T.RandomAffine(degrees=2, translate=(0.02, 0.05), scale=(0.9, 1.05),
                   shear=(-10, 10), fill=255),
    T.ColorJitter(brightness=0.3, contrast=0.3),
])


def load_image(path, train=False):
    """Grayscale -> fixed height -> ink=high, background=0. Returns (1, H, W)."""
    img = Image.open(path).convert("L")
    w, h = img.size
    sx = H / h * (random.uniform(0.8, 1.2) if train else 1.0)  # random width stretch
    img = img.resize((int(min(max(w * sx, 16), MAX_W)), H), Image.BILINEAR)
    if train:
        img = AUG(img)
    x = 1.0 - torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)
    return x.unsqueeze(0)


def read_manifest(path, root):
    rows = {"train": [], "val": [], "test": []}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["split"]].append((Path(root) / r["path"], r["text"]))
    return rows


class HTRDataset(Dataset):
    def __init__(self, items, charset, train):
        self.items, self.cs, self.train = items, charset, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text = self.items[i]
        return load_image(path, self.train), torch.tensor(self.cs.encode(text)), text


def collate(batch):
    xs, ys, texts = zip(*batch)
    W = max(x.shape[-1] for x in xs)
    W = (W + DOWNSAMPLE - 1) // DOWNSAMPLE * DOWNSAMPLE
    imgs = torch.zeros(len(xs), 1, H, W)
    for i, x in enumerate(xs):
        imgs[i, :, :, : x.shape[-1]] = x
    in_lens = torch.tensor([max(1, x.shape[-1] // DOWNSAMPLE) for x in xs])
    tg_lens = torch.tensor([len(y) for y in ys])
    return imgs, torch.cat(ys), in_lens, tg_lens, list(texts)


# ------------------------------------------------------------------ model
def conv_block(i, o):
    return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True)]


class CRNN(nn.Module):
    """CNN (reads the strokes) -> BiLSTM (reads left-to-right context) -> per-step char scores."""

    def __init__(self, n_classes, hidden=256):
        super().__init__()
        self.cnn = nn.Sequential(
            *conv_block(1, 32), nn.MaxPool2d(2),                        # H/2,  W/2
            *conv_block(32, 64), nn.MaxPool2d(2),                       # H/4,  W/4
            *conv_block(64, 128), *conv_block(128, 128), nn.MaxPool2d((2, 1)),   # H/8
            *conv_block(128, 256), *conv_block(256, 256), nn.MaxPool2d((2, 1)),  # H/16 = 4
            nn.Dropout2d(0.2),
        )
        self.proj = nn.Linear(256 * (H // 16), hidden)
        self.rnn = nn.LSTM(hidden, hidden, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.3)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):                      # x: (B, 1, H, W)
        f = self.cnn(x)                        # (B, C, H/16, W/4)
        B, C, Hh, Tt = f.shape
        f = f.permute(0, 3, 1, 2).reshape(B, Tt, C * Hh)   # one feature vector per time step
        f, _ = self.rnn(self.proj(f))
        return self.fc(f)                      # (B, T, n_classes)


# ---------------------------------------------------------------- metrics
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def evaluate(model, loader, cs, dev, n_show=3):
    model.eval()
    ce = cn = we = wn = 0
    shown = []
    for imgs, _, _, _, texts in loader:
        ids = model(imgs.to(dev)).argmax(-1).cpu().tolist()
        for seq, ref in zip(ids, texts):
            hyp = cs.decode(seq)
            ce += edit_distance(hyp, ref); cn += max(1, len(ref))
            we += edit_distance(hyp.split(), ref.split()); wn += max(1, len(ref.split()))
            if len(shown) < n_show:
                shown.append((ref, hyp))
    return ce / cn, we / wn, shown


# ------------------------------------------------------------------ train
def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_manifest(args.manifest, args.root)
    cs = Charset("".join(t for _, t in rows["train"]))
    if args.limit:
        rows["train"] = rows["train"][: args.limit]
        rows["val"] = rows["train"]          # overfit test: validate on the same data
    print(f"charset={len(cs)} classes | train={len(rows['train'])} val={len(rows['val'])}")

    mk = lambda items, tr: DataLoader(
        HTRDataset(items, cs, tr), batch_size=args.bs, shuffle=tr,
        num_workers=args.workers, collate_fn=collate, drop_last=tr)
    train_dl, val_dl = mk(rows["train"], True), mk(rows["val"], False)

    model = CRNN(len(cs)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best = 1e9
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for imgs, targets, in_lens, tg_lens, _ in train_dl:
            imgs = imgs.to(dev)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                logits = model(imgs)
            logp = logits.float().log_softmax(-1).permute(1, 0, 2)   # CTC wants (T, B, C)
            loss = ctc(logp, targets, in_lens, tg_lens)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item()

        cer, wer, shown = evaluate(model, val_dl, cs, dev)
        print(f"ep {ep:03d} | loss {total / len(train_dl):.3f} | val CER {cer:.3%} WER {wer:.3%}")
        for ref, hyp in shown[:2]:
            print(f"   ref: {ref}\n   hyp: {hyp}")
        if cer < best:
            best = cer
            torch.save({"model": model.state_dict(), "chars": cs.chars}, args.out)
    print(f"best val CER {best:.3%} -> {args.out}")


# ---------------------------------------------------------------- predict
@torch.no_grad()
def predict(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=dev)
    cs = Charset(ck["chars"])
    model = CRNN(len(cs)).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    for p in args.images:
        x = load_image(p).unsqueeze(0).to(dev)
        print(f"{p}: {cs.decode(model(x).argmax(-1)[0].tolist())}")


# ------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--manifest", required=True)
    t.add_argument("--root", default=".")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--bs", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--limit", type=int, default=0, help="use only N train samples (overfit sanity check)")
    t.add_argument("--out", default="htr_best.pt")
    t.set_defaults(fn=train)

    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True)
    p.add_argument("images", nargs="+")
    p.set_defaults(fn=predict)

    a = ap.parse_args()
    a.fn(a)
