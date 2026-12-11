"""MoDL: an unrolled CNN with conjugate-gradient data consistency, with or without T1.

Used by ``notebooks/T2_only.ipynb`` and ``notebooks/T1_assisted.ipynb``, which
differ only in ``Cfg.use_t1``. Every training and validation case is built by
``t1t2.evaluate`` (input repetition, SENSE-magnitude reference, per-slice
normalisation, masks, ACS-aligned T1 for val / test), and every score comes
from ``evaluate.score``, so MoDL rows stack with notebook 03's
``metrics/classical_val.csv``.

Model:

* x0 = A^H y, then K times:  z = D(x, T1);  x = argmin ||A x - y||^2 + lam ||x - z||^2,
  solved with ``cg_iters`` steps of conjugate gradient started at z.
* D is ONE residual U-Net shared by all K unrolls (3 levels, GroupNorm,
  LeakyReLU); its input is [real(x), imag(x)] plus, with T1, the aligned and
  normalised T1 as a third channel. Its last conv starts at zero, so the
  untrained net is iterated CG-SENSE.
* lam = exp(log_lam), one learnable scalar shared by all unrolls.
* Loss: L1 between |x| and the target inside the head mask.
"""

from __future__ import annotations

import os
import shutil
import tarfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from . import evaluate, recon
from .metrics import METRICS

CSV_COLUMNS = ["scan_id", "split", "rep", "mask", "R", "ref", "method", "lam", "sec_per_slice",
               "n_iter", "n_inner", "slice", "ssim", "psnr", "nrmse", "mask_frac"]


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclass
class Cfg:
    """Everything that defines a run. The T2-only and T1-assisted runs must
    differ only in ``use_t1``."""
    use_t1: bool = False
    # data
    R: float = 6                       # net acceleration; one model per R
    mask_kind: str = "equi"
    train_aligned: str = "full"        # T1 shift from the fully sampled T2 (training only)
    eval_aligned: str = "acs"          # T1 shift from the 12 ACS lines (val / test)
    train_reps: tuple = (0, 1, 2)      # every input repetition is an item, every epoch
    val_rep: int = 0                   # fixed input repetition for validation (as notebook 03)
    slices: tuple | None = None        # training slices; None = all. Val / test always use all
    n_ref: int = evaluate.N_REF
    # model
    K: int = 5
    cg_iters: int = 6
    lam_init: float = 0.05
    base: int = 32
    use_ckpt: bool = False             # gradient checkpointing (memory only, same maths)
    # training
    batch_size: int = 4                # slices per optimiser step
    items_per_load: int = 6            # (subject, rep) items read per DataLoader batch
    lr: float = 1e-4
    epochs: int = 12
    grad_clip: float = 1.0
    seed: int = 0
    num_workers: int = 2

    @property
    def tag(self) -> str:
        """``t1_assisted`` or ``t2_only``."""
        return "t1_assisted" if self.use_t1 else "t2_only"

    @property
    def method(self) -> str:
        """The ``method`` label of this model in the metric CSVs."""
        return "modl_t1" if self.use_t1 else "modl_t2"

    @property
    def run_name(self) -> str:
        """Checkpoint folder name, e.g. ``t1_assisted_R8_s0`` (``runs/<run_name>/``)."""
        return f"{self.tag}_R{self.R:g}_s{self.seed}"

    @property
    def guide_ch(self) -> int:
        """Number of guide (T1) input channels of the denoiser."""
        return 1 if self.use_t1 else 0


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def missing_t2_sense(root, splits=("train", "val")) -> list[Path]:
    """Processed files under ``root`` that have no ``t2_sense`` (made before
    code version 0.2, or copied before ``add_t2_sense`` reached them)."""
    import h5py
    bad = []
    for split in splits:
        for p in sorted((Path(root) / "processed" / split).glob("*.h5")):
            with h5py.File(p, "r") as f:
                if "t2_sense" not in f:
                    bad.append(p)
    return bad


def _same_file(src: Path, dst: Path) -> bool:
    """True if ``dst`` is an up-to-date copy of ``src``: same size and same
    modification time (to the second; Drive reports whole seconds)."""
    if not dst.exists():
        return False
    a, b = src.stat(), dst.stat()
    return a.st_size == b.st_size and int(a.st_mtime) == int(b.st_mtime)


def prepare_data(use_mini: bool, shared, local="/content", splits=("train", "val")) -> Path:
    """Data root on the Colab disk (reading every batch from Drive is slow).

    use_mini: extract ``<shared>/t1t2_mini.tar`` to ``<local>/t1t2_mini``;
    an extraction from an older tar (files without ``t2_sense``) is replaced.
    Otherwise copy ``meta`` and ``processed/<split>`` for each of ``splits``
    to ``<local>/t1t2_full``, keeping each file's modification time; a local
    file is copied again whenever its size or modification time differs from
    the Drive file (size alone is not enough: HDF5 files do not shrink when a
    dataset is removed). Test files are copied only if ``splits`` names
    "test" (notebook 04_evaluate with RUN_TEST = True); training never does.

    Fails before training if any staged file of ``splits`` lacks ``t2_sense``:
    the Drive copy itself is then out of date (``add_t2_sense`` not run, or
    its changes not yet uploaded by the session that ran it).
    """
    shared, local = Path(shared), Path(local)
    if use_mini:
        root = local / "t1t2_mini"
        if root.is_dir() and missing_t2_sense(root):
            shutil.rmtree(root)                      # extracted from an older tar
        if not root.is_dir():
            with tarfile.open(shared / "t1t2_mini.tar") as tar:
                tar.extractall(local, filter="data")
    else:
        root = local / "t1t2_full"
        copied = 0
        for sub in ("meta", *(f"processed/{sp}" for sp in splits)):
            for src in sorted((shared / sub).glob("*")):
                dst = root / sub / src.name
                if src.is_file() and not _same_file(src, dst):
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)                   # copy2 keeps the modification time
                    copied += 1
        print(f"staged {root}: {copied} files copied, the rest already up to date")
    bad = missing_t2_sense(root, splits)
    if bad:
        names = ", ".join(f"{p.parent.name}/{p.stem}" for p in bad[:5])
        where = f"{shared}/t1t2_mini.tar" if use_mini else f"{shared}/processed"
        raise RuntimeError(
            f"{len(bad)} staged files have no t2_sense ({names}{', ...' if len(bad) > 5 else ''}): "
            f"their copy in {where} predates add_t2_sense or its upload has not finished. "
            "Fix Drive (t1t2.add_t2_sense; drive.flush_and_unmount() in the session that ran it), "
            "then rerun this cell: only changed files are copied again.")
    return root


def subject_paths(root, split: str) -> list[Path]:
    """Usable subjects of ``split`` (meta/splits.csv) whose file exists, sorted by scan_id."""
    root = Path(root)
    sp = pd.read_csv(root / "meta" / "splits.csv", dtype={"scan_id": str})
    ids = sorted(sp[(sp.split == split) & sp.usable].scan_id)
    paths = [root / "processed" / split / f"{i}.h5" for i in ids]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"WARNING: {len(missing)} usable {split} subjects are not processed: {missing[:5]}")
    return [p for p in paths if p.exists()]


class TrainScans(Dataset):
    """One item = (subject, input repetition): all training slices of that pair,
    built exactly like an evaluation case (``evaluate.load_subject`` +
    ``evaluate.undersample``) but with the training T1 alignment."""

    def __init__(self, root, cfg: Cfg, split: str = "train"):
        self.cfg = cfg
        self.items = [(p, r) for p in subject_paths(root, split) for r in cfg.train_reps]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, rep = self.items[i]
        c = self.cfg
        sub = evaluate.load_subject(path, rep=rep, slices=list(c.slices) if c.slices else None,
                                    aligned=c.train_aligned, n_ref=c.n_ref)
        case = evaluate.undersample(sub, c.R, c.mask_kind)
        n = len(case["kspace"])
        return dict(kspace=torch.from_numpy(case["kspace"]), maps=torch.from_numpy(case["maps"]),
                    mask=torch.from_numpy(case["mask"].astype(np.float32)).expand(n, -1).clone(),
                    target=torch.from_numpy(case["target"]),
                    t1=torch.from_numpy(case["t1"].astype(np.float32)),
                    head_mask=torch.from_numpy(case["head_mask"]),
                    scan_id=case["scan_id"], rep=rep)


def make_loader(ds: TrainScans, cfg: Cfg, epoch: int) -> DataLoader:
    """Items reshuffled every epoch with a generator seeded by cfg.seed + epoch,
    so the order is reproducible and survives a resume."""
    return DataLoader(ds, batch_size=cfg.items_per_load, shuffle=True,
                      generator=torch.Generator().manual_seed(cfg.seed + epoch),
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
                      drop_last=False)


def iter_minibatches(batch: dict, bs: int, device, generator: torch.Generator | None = None):
    """Flatten [items, slices, ...] to [items * slices, ...], shuffle with
    ``generator`` (None = keep order) and yield minibatches of ``bs`` slices."""
    n_items, n = batch["kspace"].shape[:2]
    flat = {k: v.flatten(0, 1) for k, v in batch.items() if torch.is_tensor(v) and v.dim() >= 2}
    N = n_items * n
    idx = torch.randperm(N, generator=generator) if generator is not None else torch.arange(N)
    for i in range(0, N, bs):
        j = idx[i:i + bs]
        yield {k: v[j].to(device, non_blocking=True) for k, v in flat.items()}


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
def sense_op(maps: torch.Tensor, mask: torch.Tensor) -> recon.SenseOp:
    """A = M F S for a batch: maps [B, C, H, W], one PE mask per sample [B, W]."""
    return recon.SenseOp(maps, mask[:, None, None, :])


def _vdot(a, b):
    """Per-sample real inner product <a, b> over H, W: [B]."""
    return (a.conj() * b).sum(dim=(-2, -1)).real


def cg_solve(op, b, x0, iters: int, eps: float = 1e-12):
    """Plain CG for op(x) = b (op Hermitian positive definite), differentiable."""
    x = x0
    r = b - op(x)
    p = r.clone()
    rs = _vdot(r, r)
    for _ in range(iters):
        Ap = op(p)
        alpha = rs / (_vdot(p, Ap) + eps)
        x = x + alpha[:, None, None] * p
        r = r - alpha[:, None, None] * Ap
        rs_new = _vdot(r, r)
        p = r + (rs_new / (rs + eps))[:, None, None] * p
        rs = rs_new
    return x


def _conv_block(cin, cout):
    # GroupNorm, not BatchNorm: the batch is a few slices
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.LeakyReLU(0.1, inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.LeakyReLU(0.1, inplace=True))


class Denoiser(nn.Module):
    """Residual 3-level U-Net on [real, imag] (+ guide channels)."""

    def __init__(self, guide_ch: int = 0, base: int = 32):
        super().__init__()
        self.e1 = _conv_block(2 + guide_ch, base)
        self.e2 = _conv_block(base, base * 2)
        self.e3 = _conv_block(base * 2, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = _conv_block(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = _conv_block(base * 2, base)
        self.out = nn.Conv2d(base, 2, 1)

    def forward(self, x, guide=None):
        """x [B, H, W] complex, guide [B, g, H, W] or None -> x + residual, [B, H, W] complex."""
        h = torch.stack([x.real, x.imag], dim=1)
        if guide is not None:
            h = torch.cat([h, guide], dim=1)
        e1 = self.e1(h)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        res = self.out(d1)
        return x + torch.complex(res[:, 0], res[:, 1])


class UnrolledNet(nn.Module):
    """MoDL: K unrolls of (shared denoiser, CG data consistency) with a learned lambda."""

    def __init__(self, K=5, cg_iters=6, lam_init=0.05, guide_ch=0, base=32, use_ckpt=False):
        super().__init__()
        self.K, self.cg_iters, self.use_ckpt = K, cg_iters, use_ckpt
        self.denoiser = Denoiser(guide_ch, base)                  # shared by every unroll
        self.log_lam = nn.Parameter(torch.tensor(float(np.log(lam_init))))
        nn.init.zeros_(self.denoiser.out.weight)                  # untrained net = iterated CG-SENSE
        nn.init.zeros_(self.denoiser.out.bias)

    @property
    def lam(self) -> torch.Tensor:
        """The data-consistency weight lambda = exp(log_lam)."""
        return self.log_lam.exp()

    def _step(self, x, x0, maps, mask, guide):
        lam = self.lam
        z = self.denoiser(x, guide)
        op = sense_op(maps, mask)
        return cg_solve(lambda v: op.normal(v) + lam * v, x0 + lam * z, z, self.cg_iters)

    def forward(self, y, maps, mask, guide=None):
        """y [B, C, H, W] undersampled k-space, maps [B, C, H, W], mask [B, W],
        guide [B, g, H, W] or None -> complex image [B, H, W]."""
        x0 = sense_op(maps, mask).adjoint(y)
        x = x0
        for _ in range(self.K):
            if self.use_ckpt and self.training:
                x = checkpoint(self._step, x, x0, maps, mask, guide, use_reentrant=False)
            else:
                x = self._step(x, x0, maps, mask, guide)
        return x


def build_net(cfg: Cfg) -> UnrolledNet:
    """The network described by ``cfg`` (untrained)."""
    return UnrolledNet(cfg.K, cfg.cg_iters, cfg.lam_init, cfg.guide_ch, cfg.base, cfg.use_ckpt)


def count_params(net: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def guide(mb: dict, cfg: Cfg):
    """The T1 channel [B, 1, H, W] for the T1-assisted model, None otherwise."""
    return mb["t1"][:, None] if cfg.use_t1 else None


def l1_head(pred_abs, target, head_mask):
    """Training loss: mean |pred - target| over head-mask pixels."""
    return ((pred_abs - target).abs() * head_mask).sum() / head_mask.sum()


# --------------------------------------------------------------------------
# prediction and evaluation (always through t1t2.evaluate)
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(net: UnrolledNet, case: dict, cfg: Cfg, device, bs: int = 6):
    """Reconstruct every slice of a case. Returns (|x| [S, H, W] numpy, seconds per
    slice). The time includes moving data to and from the device, as in notebook 03."""
    net.eval()
    device = torch.device(device)
    n = len(case["kspace"])
    k, maps = torch.from_numpy(case["kspace"]), torch.from_numpy(case["maps"])
    mask = torch.from_numpy(case["mask"].astype(np.float32))
    t1 = torch.from_numpy(case["t1"].astype(np.float32))
    out = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, n, bs):
        sl = slice(i, min(i + bs, n))
        m = mask.expand(sl.stop - sl.start, -1).to(device)
        g = t1[sl, None].to(device) if cfg.use_t1 else None
        out.append(net(k[sl].to(device), maps[sl].to(device), m, g).abs().cpu())
    sec = (time.perf_counter() - t0) / n
    return torch.cat(out).numpy(), sec


def eval_case(path, cfg: Cfg):
    """The evaluation case of one subject: input rep cfg.val_rep, ACS-aligned T1,
    all slices, mask seed from evaluate.MASK_SEEDS[split] for random masks."""
    sub = evaluate.load_subject(path, rep=cfg.val_rep, aligned=cfg.eval_aligned, n_ref=cfg.n_ref)
    return evaluate.undersample(sub, cfg.R, cfg.mask_kind)


def evaluate_split(net: UnrolledNet, cfg: Cfg, paths, device, refs=("target",)) -> list[dict]:
    """Per-slice rows (evaluate.score) for every subject in ``paths``.

    Columns match metrics/classical_val.csv: method = cfg.method, lam = the
    learned lambda, sec_per_slice, n_iter = K unrolls, n_inner = CG steps."""
    rows = []
    for path in paths:
        case = eval_case(path, cfg)
        pred, sec = predict(net, case, cfg, device)
        for ref in refs:
            rows += evaluate.score(pred, case, ref=ref, method=cfg.method, lam=net.lam.item(),
                                   sec_per_slice=sec, n_iter=cfg.K, n_inner=cfg.cg_iters)
    return rows


def reference_rows(cfg: Cfg, paths, refs=("target",)) -> list[dict]:
    """Rows for the zero-filled baseline (|A^H y|) and the noise reference
    ``full_single_rep`` on the same cases, for context next to the model."""
    rows = []
    for path in paths:
        case = eval_case(path, cfg)
        for ref in refs:
            for method in ("zero_filled", "full_single_rep"):
                img = case["zf"] if method == "zero_filled" else case["full_single_rep"]
                rows += evaluate.score(img, case, ref=ref, method=method, lam=0.0,
                                       sec_per_slice=np.nan, n_iter=0, n_inner=0)
    return rows


def summarize(rows) -> pd.DataFrame:
    """Slices -> per-subject mean -> mean and std over subjects, per method and ref."""
    df = pd.DataFrame(rows)
    per_subj = df.groupby(["split", "ref", "method", "scan_id"])[list(METRICS)].mean()
    return per_subj.groupby(["split", "ref", "method"]).agg(["mean", "std"]).round(4)


def save_rows(rows, path) -> Path:
    """Write per-slice rows with the classical_val.csv column order (overwrites)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).reindex(columns=CSV_COLUMNS).to_csv(path, index=False)
    return path


def validate(net: UnrolledNet, cfg: Cfg, paths, device) -> dict:
    """Mean over subjects of each subject's mean SSIM / PSNR / NRMSE (main target)."""
    df = pd.DataFrame(evaluate_split(net, cfg, paths, device))
    return df.groupby("scan_id")[list(METRICS)].mean().mean().to_dict()


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train(net: UnrolledNet, cfg: Cfg, train_ds: TrainScans, val_paths, run_dir, device,
          resume: bool = True) -> pd.DataFrame:
    """Train for cfg.epochs (cosine schedule over cfg.epochs), validate every epoch,
    keep the best checkpoint by validation SSIM.

    Writes run_dir/last.pt (net, optimiser, scheduler, history, cfg) every epoch
    and run_dir/best.pt (net, cfg, epoch, val metrics) when SSIM improves.
    With ``resume``, continues from last.pt; it refuses if the saved cfg differs.
    The history logs train L1, lam, val SSIM / PSNR / NRMSE and minutes per epoch.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    start, best, hist = 0, -np.inf, []
    last = run_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        diff = {k: (v, asdict(cfg).get(k)) for k, v in ck["cfg"].items()
                if k != "num_workers" and asdict(cfg).get(k) != v}
        if diff:
            raise ValueError(f"{last} was trained with a different cfg (saved, now): {diff}")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
        print(f"resumed {run_dir.name} at epoch {start}")
    for ep in range(start, cfg.epochs):
        net.train()
        t0, losses = time.time(), []
        slice_gen = torch.Generator().manual_seed(cfg.seed + ep)
        for batch in make_loader(train_ds, cfg, ep):
            for mb in iter_minibatches(batch, cfg.batch_size, device, slice_gen):
                opt.zero_grad(set_to_none=True)
                out = net(mb["kspace"], mb["maps"], mb["mask"], guide(mb, cfg)).abs()
                loss = l1_head(out, mb["target"], mb["head_mask"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                opt.step()
                losses.append(loss.item())
        sched.step()
        v = validate(net, cfg, val_paths, device)
        hist.append(dict(epoch=ep, train_l1=float(np.mean(losses)), lam=net.lam.item(), **v,
                         minutes=(time.time() - t0) / 60))
        print({k: round(x, 5) if isinstance(x, float) else x for k, x in hist[-1].items()}, flush=True)
        if v["ssim"] > best:
            best = v["ssim"]
            torch.save(dict(net=net.state_dict(), cfg=asdict(cfg), epoch=ep, val=v), run_dir / "best.pt")
        tmp = run_dir / "last.pt.tmp"                 # write then rename: a disconnect never leaves half a file
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep, best=best, hist=hist, cfg=asdict(cfg)), tmp)
        os.replace(tmp, last)
    return pd.DataFrame(hist)


def load_run(run_dir, device, which: str = "best"):
    """(net in eval mode, cfg) from run_dir/<which>.pt."""
    ck = torch.load(Path(run_dir) / f"{which}.pt", map_location=device, weights_only=False)
    cfg = Cfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["cfg"].items()})
    net = build_net(cfg).to(device)
    net.load_state_dict(ck["net"])
    return net.eval(), cfg


# --------------------------------------------------------------------------
# checks before training (the notebooks' "gates")
# --------------------------------------------------------------------------
def run_gates(cfg: Cfg, train_ds: TrainScans, device) -> dict:
    """Sanity checks on one minibatch; prints and returns the numbers.

    adjoint error of A, sum |S|^2 in the head, CG residual after 0 / 6 / 30
    steps, K = 0 returns A^H y, the untrained K = 1 net equals one CG solve
    started at A^H y, parameter count, and time / peak memory of one step.
    """
    device = torch.device(device)
    batch = next(iter(DataLoader(train_ds, batch_size=1, shuffle=False)))
    mb = next(iter_minibatches(batch, cfg.batch_size, device))
    y, S, m = mb["kspace"], mb["maps"], mb["mask"]
    op = sense_op(S, m)
    out = {}
    x = torch.randn(y.shape[0], *y.shape[-2:], dtype=torch.complex64, device=device)
    v = torch.randn_like(y)
    lhs = (op.forward(x) * v.conj()).sum()
    rhs = (x * op.adjoint(v).conj()).sum()
    out["adjoint_error"] = float(abs(lhs - rhs) / abs(lhs))
    hm = mb["head_mask"].bool()
    out["sum_S2_in_head"] = float((S.abs() ** 2).sum(1)[hm].mean())
    lam = cfg.lam_init
    normal = lambda z: op.normal(z) + lam * z
    b = op.adjoint(y)
    for it in (0, 6, 30):
        xs = cg_solve(normal, b, torch.zeros_like(b), it)
        out[f"cg_residual_{it}"] = float((normal(xs) - b).abs().norm() / b.abs().norm())
    g = guide(mb, cfg)
    with torch.no_grad():
        net0 = build_net(Cfg(**{**asdict(cfg), "K": 0})).to(device).eval()
        out["K0_equals_AHy"] = bool(torch.allclose(net0(y, S, m, g), b))
        net1 = build_net(Cfg(**{**asdict(cfg), "K": 1})).to(device).eval()
        ref = cg_solve(normal, b + lam * b, b, cfg.cg_iters)
        out["untrained_K1_equals_cg"] = bool(torch.allclose(net1(y, S, m, g), ref, rtol=1e-4, atol=1e-5))
    net = build_net(cfg).to(device).train()
    out["params"] = count_params(net)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t = time.perf_counter()
    loss = l1_head(net(y, S, m, g).abs(), mb["target"], mb["head_mask"])
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
        out["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    out["step_seconds"] = time.perf_counter() - t
    for k, val in out.items():
        print(f"{k:24s} {val}")
    return out


def overfit_check(cfg: Cfg, train_ds: TrainScans, device, steps: int = 150, lr: float = 1e-3,
                  every: int = 25) -> list[float]:
    """Fit one minibatch with a high learning rate; the loss must keep falling."""
    seed_everything(cfg.seed)
    net = build_net(cfg).to(device).train()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    batch = next(iter(DataLoader(train_ds, batch_size=1, shuffle=False)))
    mb = next(iter_minibatches(batch, cfg.batch_size, device))
    losses = []
    for step in range(steps + 1):
        opt.zero_grad()
        loss = l1_head(net(mb["kspace"], mb["maps"], mb["mask"], guide(mb, cfg)).abs(),
                       mb["target"], mb["head_mask"])
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % every == 0:
            print(step, round(loss.item(), 4))
    return losses


def show_example(net: UnrolledNet, cfg: Cfg, path, device, slice_idx: int = 8):
    """Zero-filled, model and target on one validation slice, with error maps."""
    import matplotlib.pyplot as plt
    case = eval_case(path, cfg)
    pred, _ = predict(net, case, cfg, device)
    i = min(slice_idx, len(pred) - 1)
    tgt, hm = case["target"][i], case["head_mask"][i]
    vmax = np.percentile(tgt[hm], 99.5)
    fig, ax = plt.subplots(1, 5, figsize=(22, 4.5))
    for a, img, name in zip(ax[:3], [case["zf"][i], pred[i], tgt], ["zero-filled |A^H y|", cfg.method, "target"]):
        a.imshow(img * hm, cmap="gray", vmin=0, vmax=vmax)
        a.set_title(name)
    for a, img, name in zip(ax[3:], [case["zf"][i], pred[i]], ["|error| zero-filled", f"|error| {cfg.method}"]):
        h = a.imshow(np.abs(img - tgt) * hm, cmap="hot", vmin=0, vmax=0.5)
        a.set_title(name)
    for a in ax:
        a.axis("off")
    plt.colorbar(h, ax=ax[-1], fraction=0.046)
    plt.suptitle(f"{case['scan_id']} slice {int(case['slice_ids'][i])}, R={cfg.R:g}")
    plt.tight_layout()
    return fig
