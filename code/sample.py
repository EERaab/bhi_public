"""Draw prior samples from a trained run, with a sampler config (run this on the GPU machine):
    python sample.py ../.data/runs/medium_unet_attn16_all/latest.pt configs/prior/clip.json
        -> ../.data/runs/medium_unet_attn16_all/prior/clip/samples.pt (+ config.json)
The config sets the activation applied to the estimate of the clean image at every step, the final clamp at 0 Jy, the
number of samples, the batch size and the seed: see sampling_config.py. --n overrides the config's number of samples.

Batch b (b = 0, batch, 2 * batch, ...) uses seed + b, so the first k samples are the same whatever n is.
An existing samples file is never overwritten: if it holds fewer than n samples, the missing ones are drawn and
appended (same config and checkpoint step required); otherwise nothing is done. Delete the folder to draw it again."""
import argparse
import os
import time

import torch

from sampling_config import check_or_write_config, load_config, make_activation, make_final, output_dir
from train import load_run, setup_device


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("config", help="a JSON file in configs/prior/")
    p.add_argument("--n", type=int, default=None, help="number of samples (default: the config's)")
    args = p.parse_args()

    name, cfg = load_config(args.config)
    n_total = args.n or cfg["n"]
    folder = output_dir(args.checkpoint, "prior", name)
    path = os.path.join(folder, "samples.pt")
    check_or_write_config(folder, cfg)
    old = torch.load(path, weights_only=True) if os.path.exists(path) else None
    if old is not None and len(old["samples"]) >= n_total:
        print(f"{path} already holds {len(old['samples'])} >= {n_total} samples; nothing to do.")
        return

    diffusion, model, tf, ck = load_run(args.checkpoint, setup_device())
    activation = make_activation(cfg["activation"], tf)
    final = make_final(cfg, tf)
    print(f"config {name}: {cfg}")

    start, out = 0, []
    if old is not None:  # extend: same config (checked above) and checkpoint step
        if old["step"] != ck["step"] or len(old["samples"]) % cfg["batch"]:
            raise SystemExit(f"{path} cannot be extended (other checkpoint step or batch size); delete the folder.")
        start, out = len(old["samples"]), [old["samples"]]
        print(f"Extending {path}: {start} -> {n_total} samples")

    size = ck["model_args"]["image_size"]
    t0 = time.time()
    for b in range(start, n_total, cfg["batch"]):  # batch b uses seed + b
        n = min(cfg["batch"], n_total - b)
        x = diffusion.sample(model, n, (1, size, size), seed=cfg["seed"] + b, activation=activation, final=final)
        out.append(x.cpu())
        print(f"{b + n}/{n_total} samples, {time.time() - t0:.0f} s", flush=True)

    torch.save(dict(samples=torch.cat(out), step=ck["step"]), path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
