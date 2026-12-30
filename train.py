"""Train the baseline CNN and the transfer-learning model.

The frozen layers' outputs are computed once and cached to disk, which makes
training EfficientNet-B0 practical on a CPU.

Run: python -m src.train baseline | cache | transfer | all
"""
import json, sys, time
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from .config import CACHE, MODELS, OUTPUTS, PRETRAINED, MODEL_PATH, SEED
from .data import read_split, class_names, eval_tf, augment_tf
from .model import BaselineCNN, efficientnet, frozen_part, tail, trainable_modules

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BASE_SIZE = 112

class Images(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        return self.tf(Image.open(self.items[i][0]).convert("RGB"))

def labels_of(split, classes):
    return torch.tensor([classes.index(c) for _, c in read_split(split)])

# ---------- baseline ----------
def small_images(split):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"small_{split}.npy"
    if not f.exists():
        np.save(f, np.stack([np.asarray(Image.open(p).convert("RGB").resize((BASE_SIZE, BASE_SIZE)))
                             for p, _ in read_split(split)]))
    return torch.from_numpy(np.load(f)).permute(0, 3, 1, 2)

def train_baseline(epochs=6):
    torch.manual_seed(SEED)
    classes = class_names()
    x, y = small_images("train"), labels_of("train", classes)
    vx, vy = small_images("val"), labels_of("val", classes)
    m = BaselineCNN(len(classes)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * (len(x) // 128))
    hist = []
    for ep in range(epochs):
        m.train(); t0 = time.time(); loss_sum = 0
        perm = torch.randperm(len(x))
        for s in range(len(x) // 128):
            i = perm[s * 128:(s + 1) * 128]
            xb = x[i].float().div(255)
            flip = torch.rand(len(i)) < 0.5
            xb[flip] = xb[flip].flip(3)
            loss = nn.functional.cross_entropy(m(xb.to(DEV)), y[i].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            loss_sum += loss.item()
        m.eval()
        with torch.inference_mode():
            pred = torch.cat([m(b.float().div(255).to(DEV)).argmax(1).cpu() for b in vx.split(256)])
        hist.append({"epoch": ep + 1, "loss": loss_sum / (len(x) // 128),
                     "val_acc": (pred == vy).float().mean().item()})
        print("baseline", hist[-1], f"{time.time() - t0:.0f}s", flush=True)
    torch.save({"state_dict": m.state_dict(), "classes": classes}, MODELS / "baseline_cnn.pt")
    (OUTPUTS / "history_baseline.json").write_text(json.dumps(hist, indent=2))

# ---------- transfer learning ----------
def cache_features():
    """Run the frozen layers once. Training images get one random augmentation each."""
    torch.manual_seed(SEED)
    CACHE.mkdir(parents=True, exist_ok=True)
    m = efficientnet(len(class_names()), PRETRAINED).to(DEV).eval()
    for split, tf in (("train", augment_tf), ("val", eval_tf)):
        dl = DataLoader(Images(read_split(split), tf), batch_size=64, num_workers=2)
        out, n, t0 = None, 0, time.time()
        for b in dl:
            with torch.inference_mode():
                f = frozen_part(m, b.to(DEV)).half().cpu().numpy()
            if out is None:
                out = np.lib.format.open_memmap(CACHE / f"feat_{split}.npy", "w+", "float16",
                                                (len(dl.dataset), *f.shape[1:]))
            out[n:n + len(f)] = f
            n += len(f)
        print("cached", split, n, f"{time.time() - t0:.0f}s", flush=True)

def train_transfer(epochs=(1, 3), batch=64):
    """Stage 1: train the new classifier only. Stage 2: fine-tune the last two stages."""
    torch.manual_seed(SEED)
    classes = class_names()
    x = np.load(CACHE / "feat_train.npy", mmap_mode="r")
    vx = np.load(CACHE / "feat_val.npy", mmap_mode="r")
    y, vy = labels_of("train", classes), labels_of("val", classes)
    m = efficientnet(len(classes), PRETRAINED).to(DEV)
    get = lambda a, i: torch.from_numpy(np.asarray(a[i])).float().to(DEV)
    hist, best = [], 0.0
    for stage, n_ep in enumerate(epochs, 1):
        m.eval()  # frozen BatchNorm layers keep ImageNet statistics
        for p in m.parameters():
            p.requires_grad = False
        mods = [m.classifier] if stage == 1 else trainable_modules(m)
        params = [p for mod in mods for p in mod.parameters()]
        for p in params:
            p.requires_grad = True
        opt = torch.optim.AdamW(params, lr=1e-2 if stage == 1 else 1e-3, weight_decay=0.01)
        steps = len(y) // batch
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, opt.param_groups[0]["lr"], total_steps=n_ep * steps)
        for ep in range(n_ep):
            for mod in mods:
                mod.train()
            perm = torch.randperm(len(y)).numpy()
            t0, loss_sum = time.time(), 0
            for s in range(steps):
                i = np.sort(perm[s * batch:(s + 1) * batch])
                loss = nn.functional.cross_entropy(tail(m, get(x, i)), y[i].to(DEV), label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
                loss_sum += loss.item()
                if s % 100 == 0:
                    print(f"stage {stage} ep {ep + 1} step {s}/{steps} loss {loss.item():.3f}", flush=True)
            m.eval()
            with torch.inference_mode():
                pred = torch.cat([tail(m, get(vx, np.arange(i, min(i + 128, len(vy))))).argmax(1).cpu()
                                  for i in range(0, len(vy), 128)])
            acc = (pred == vy).float().mean().item()
            hist.append({"stage": stage, "epoch": ep + 1, "loss": loss_sum / steps, "val_acc": acc})
            print("transfer", hist[-1], f"{time.time() - t0:.0f}s", flush=True)
            if acc > best:  # keep the checkpoint that is best on validation data
                best = acc
                torch.save({"state_dict": m.state_dict(), "classes": classes}, MODEL_PATH)
            (OUTPUTS / "history_transfer.json").write_text(json.dumps(hist, indent=2))

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUTPUTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    if what in ("baseline", "all"): train_baseline()
    if what in ("cache", "all"): cache_features()
    if what in ("transfer", "all"): train_transfer()
