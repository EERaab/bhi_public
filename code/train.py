"""Train the DDPM on the black hole images. Resumable.

    python train.py --size small_unet --attn_resolutions 16 --run_name small_unet_attn16
    python train.py --size medium_unet --attn_resolutions 16 --run_name medium_unet_attn16_all

Everything for a run lives in <out_dir>/<run_name>/ (default .data/runs/<size>/, git-ignored):
    latest.pt   checkpoint (model, EMA, optimiser, RNG states, config, intensity transform)
    log.csv     training loss (mean over each logging window)

Every image of the dataset is used for training.

Running the same command again resumes from latest.pt. On resume the model and data settings are taken from
the checkpoint; the number of steps, batch size, saving and logging come from the command line.
For use in the notebook: `load_run(path)` returns (diffusion, ema_model, transform, checkpoint).
"""
import argparse
import copy
import csv
import math
import os
import time

import torch

from data import DEFAULT_CACHE_DIR, DEFAULT_DATA_DIR, ROOT, IntensityTransform, load_dataset
from ddpm_method import DDPM
from model import UNET_CONFIGS, build_unet, num_parameters

DEFAULT_OUT_DIR = os.path.join(ROOT, ".data", "runs")
GRAD_CLIP = 1.0

# Settings that define the run; on resume they are taken from the checkpoint.
STRUCTURAL = ("size", "attn_resolutions", "beta_start", "beta_end", "target_std", "seed")
# Settings added after some checkpoints were written, with the value those checkpoints effectively used.
ADDED_LATER = {"beta_start": 1e-4, "beta_end": 0.02}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", choices=sorted(UNET_CONFIGS), default="small_unet")
    p.add_argument("--attn_resolutions", type=int, nargs="*", default=None,
                   help="feature-map sizes with self-attention, e.g. 32 16 (default: none)")
    p.add_argument("--beta_start", type=float, default=1e-4, help="first beta of the linear schedule (default: Ho et al.)")
    p.add_argument("--beta_end", type=float, default=0.02, help="last beta of the linear schedule (default: Ho et al.)")
    p.add_argument("--run_name", default=None, help="default: the size")
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)

    d = p.add_argument_group("data")
    d.add_argument("--target_std", type=float, default=0.5)
    d.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    d.add_argument("--cache_dir", default=DEFAULT_CACHE_DIR)

    o = p.add_argument_group("optimisation (lr, warmup and EMA as in the DDPM paper)")
    o.add_argument("--total_steps", type=int, default=100_000)
    o.add_argument("--batch_size", type=int, default=16)
    o.add_argument("--lr", type=float, default=2e-4)
    o.add_argument("--warmup", type=int, default=5000)
    o.add_argument("--ema_decay", type=float, default=0.9999)
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--device", default=None)

    s = p.add_argument_group("logging and checkpoints")
    s.add_argument("--log_every", type=int, default=100)
    s.add_argument("--save_every", type=int, default=2000, help="steps between checkpoints")
    s.add_argument("--save_minutes", type=float, default=10.0, help="also checkpoint if this long since the last one")
    args = p.parse_args(argv)
    args.run_name = args.run_name or args.size
    return args


# ----------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------
@torch.no_grad()
def ema_update(ema, model, step, decay):
    decay = min(decay, (1 + step) / (10 + step))  # shorter averaging window at the start
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


class CsvLog:
    """Append-only CSV that flushes on every row; on resume, drops rows from after the checkpoint."""

    def __init__(self, path, fields, resume_step):
        self.path, self.fields = path, fields
        kept = []
        if os.path.exists(path):
            with open(path, newline="") as f:
                kept = [r for r in csv.DictReader(f) if int(r["step"]) <= resume_step]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(kept)

    def append(self, row):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields).writerow(row)


def save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # an interrupted job never leaves a half-written checkpoint


def get_rng_state():
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    torch.set_rng_state(state["cpu"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
        except Exception as e:  # e.g. a different number of GPUs
            print(f"Could not restore CUDA RNG state ({e}); continuing without.")


def load_run(path, device="cpu", use_ema=True):
    """Rebuild a trained model from a checkpoint. Returns (diffusion, model in eval mode, transform, checkpoint)."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    ma = ck["model_args"]
    model = build_unet(ma["size"], ma["image_size"], ma["attn_resolutions"])
    model.load_state_dict(ck["ema" if use_ema else "model"])
    model = model.to(device).eval().requires_grad_(False)
    d = ck["diffusion"]
    if d.get("schedule", "linear") != "linear" or d.get("logsnr_shift", 0.0) != 0.0:
        raise ValueError(f"unsupported noise schedule {d}: only the linear one")
    diffusion = DDPM(d["T"], d["beta_start"], d["beta_end"], device=device)
    return diffusion, model, IntensityTransform.from_state_dict(ck["transform"]), ck


# ----------------------------------------------------------------------------------------------------
# Setup and resume
# ----------------------------------------------------------------------------------------------------
def setup_device(name=None):
    device = torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    return device


def args_from_checkpoint(args, ckpt):
    """Copy of `args` with the STRUCTURAL settings replaced by those stored in the checkpoint."""
    args = copy.copy(args)
    stored = {**ADDED_LATER, **ckpt["args"]}
    changed = {k: (getattr(args, k), stored[k]) for k in STRUCTURAL if getattr(args, k) != stored[k]}
    for k in STRUCTURAL:
        setattr(args, k, stored[k])
    if changed:
        print("Resuming: using settings from the checkpoint instead of the command line for:",
              ", ".join(f"{k} ({new} -> {old})" for k, (new, old) in changed.items()))
    return args


def load_data(args, ckpt=None):
    """Training images in data space (N, 1, H, W) and the fitted transform; on resume, warn if the transform no longer
    matches the checkpoint's."""
    x, tf = load_dataset(target_std=args.target_std, data_dir=args.data_dir, cache_dir=args.cache_dir)
    if ckpt is not None:
        old = ckpt["transform"]
        if abs(tf.mean - old["mean"]) > 1e-6 * max(1.0, abs(old["mean"])) or abs(tf.std - old["std"]) > 1e-6 * old["std"]:
            print(f"WARNING: fitted transform differs from the checkpoint's ({tf.state_dict()} vs {old}); did the data change?")
    print(f"Train: {len(x)} images, {x.shape[-1]}x{x.shape[-1]}")
    return x, tf


def build_model(args, image_size, device):
    """The U-Net, its EMA copy and the optimiser."""
    model = build_unet(args.size, image_size, args.attn_resolutions).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"U-Net '{args.size}': {num_parameters(model) / 1e6:.2f}M parameters")
    return model, ema, opt


def restore(ckpt, model, ema, opt):
    """Load the training state from a checkpoint in place. Returns the step it was saved at."""
    model.load_state_dict(ckpt["model"])
    ema.load_state_dict(ckpt["ema"])
    opt.load_state_dict(ckpt["opt"])
    set_rng_state(ckpt["rng"])
    return ckpt["step"]


# ----------------------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------------------
def learning_rate(args, step):
    """Linear warmup to args.lr, then constant."""
    return args.lr * min(1.0, (step + 1) / max(1, args.warmup))


def sample_batch(x_train, args, step):
    """A random batch that depends on (seed, step) only, so resuming reproduces the same data order."""
    gen = torch.Generator().manual_seed(args.seed * 1_000_003 + step)
    idx = torch.randint(len(x_train), (args.batch_size,), generator=gen)
    return x_train[idx.to(x_train.device)]


def train_step(diffusion, model, opt, x0, lr):
    """One optimiser step with gradient clipping. Returns the (detached) loss."""
    for g in opt.param_groups:
        g["lr"] = lr
    model.train()
    loss = diffusion.loss(model, x0)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()
    return loss.detach()


class TrainLog:
    """Averages the training loss between log lines; writes the mean to log.csv and prints it."""

    def __init__(self, path, resume_step, total_steps):
        self.csv = CsvLog(path, ["step", "loss", "lr", "seconds"], resume_step)
        self.total_steps = total_steps
        self.loss_sum, self.count = 0.0, 0  # summed on the device: no GPU sync every step
        self.t_start = self.t_last = time.time()

    def add(self, loss):
        self.loss_sum = self.loss_sum + loss
        self.count += 1

    def write(self, step, lr):
        now = time.time()
        mean_loss = (self.loss_sum / self.count).item()
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"Loss is {mean_loss} at step {step}; not saving. Resume will restart from the last checkpoint.")
        self.csv.append(dict(step=step, loss=mean_loss, lr=lr, seconds=round(now - self.t_start, 1)))
        print(f"step {step}/{self.total_steps}  loss {mean_loss:.5f}  lr {lr:.2e}  "
              f"{self.count / (now - self.t_last):.2f} it/s", flush=True)
        self.loss_sum, self.count, self.t_last = 0.0, 0, now


def run(args):
    """Train (or resume) until args.total_steps. Returns {"start_step", "final_step", "run_dir"}."""
    device = setup_device(args.device)
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    ckpt_path = os.path.join(run_dir, "latest.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True) if os.path.exists(ckpt_path) else None
    if ckpt is not None:
        args = args_from_checkpoint(args, ckpt)
    print(f"Run '{args.run_name}' on {device}; {'resuming from step ' + str(ckpt['step']) if ckpt else 'starting fresh'}")

    x_train, tf = load_data(args, ckpt)
    image_size = x_train.shape[-1]
    diffusion = DDPM(beta_start=args.beta_start, beta_end=args.beta_end, device=device)
    model, ema, opt = build_model(args, image_size, device)
    if ckpt is not None:
        step = restore(ckpt, model, ema, opt)
    else:
        step = 0
        torch.manual_seed(args.seed)
    start_step = step

    def save(step):
        save_atomic(dict(
            step=step, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
            args=vars(args), diffusion=diffusion.config,
            model_args=dict(size=args.size, image_size=image_size, attn_resolutions=args.attn_resolutions),
            transform=tf.state_dict(), rng=get_rng_state(),
        ), ckpt_path)

    # Main loop.
    x_train = x_train.to(device)
    train_log = TrainLog(os.path.join(run_dir, "log.csv"), step, args.total_steps)
    t_last_save = time.time()
    while step < args.total_steps:
        lr = learning_rate(args, step)
        loss = train_step(diffusion, model, opt, sample_batch(x_train, args, step), lr)
        step += 1
        ema_update(ema, model, step, args.ema_decay)
        train_log.add(loss)

        is_last = step == args.total_steps
        due_save = step % args.save_every == 0 or time.time() - t_last_save > args.save_minutes * 60 or is_last
        if step % args.log_every == 0 or due_save:
            train_log.write(step, lr)
        if due_save:
            save(step)
            t_last_save = time.time()

    if step == start_step:
        print(f"Nothing to do: checkpoint is already at step {step} >= total_steps {args.total_steps}.")
    else:
        print(f"Done at step {step}. Checkpoint: {ckpt_path}")
    return dict(start_step=start_step, final_step=step, run_dir=run_dir)


if __name__ == "__main__":
    run(parse_args())
