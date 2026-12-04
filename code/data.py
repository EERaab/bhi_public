"""Black hole image dataset: loading, caching and intensity transform.

The raw data are 256x256 images stored in .npz files (one per image) in .data/dataset, together with
the simulation parameters. Reading ~6k small files on every run is slow, so they are read once and
cached as a single .npz file in .data/cache (git-ignored, like the data itself; do not share it).

Command line (run once on the machine that does the training):
    python data.py cache    # build the cache

From Python:
    x, tf = load_dataset()   # all images in data space, and the fitted transform
"""
import argparse
import glob
import os
from dataclasses import asdict, dataclass

import numpy as np
import torch

#We pick out the code directory and expect the data to be present nearby.
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE_DIR)
DEFAULT_DATA_DIR = os.path.join(ROOT, ".data", "dataset")
DEFAULT_CACHE_DIR = os.path.join(ROOT, ".data", "cache")

# The images are the `image` arrays of the raw files: flux per pixel in Jy (sums to the total flux).

# Per-image metadata: name in the cache -> (key in the raw .npz files, type).
META_FIELDS = {
    "source": ("param_bh", str),
    "flux_state": ("param_flux", str),
    "spin": ("param_spin", float),
    "dump_index": ("param_dump_index", int),
    "total_flux": ("flux_total_jy", float),
    "fov_muas": ("fov_muas", float),
    "fov_gm": ("param_fov_gm_c2", float),  # field of view in GM/c^2 (sets the pixel scale)
}


# ----------------------------------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------------------------------
def cache_path(cache_dir):
    return os.path.join(cache_dir, "cache_image.npz")


def build_cache(data_dir=DEFAULT_DATA_DIR, cache_dir=DEFAULT_CACHE_DIR):
    """Read every .npz in `data_dir` once and write images + metadata to a single cache file."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    if not files:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")

    with np.load(files[0]) as d:
        shape = d["image"].shape
    images = np.empty((len(files), *shape), dtype=np.float32)
    names, meta = [], {k: [] for k in META_FIELDS}

    for i, f in enumerate(files):
        with np.load(f) as d:
            images[i] = d["image"]
            for field, (raw_key, kind) in META_FIELDS.items():
                meta[field].append(kind(d[raw_key].item()))
        names.append(os.path.basename(f))
        if (i + 1) % 500 == 0 or i + 1 == len(files):
            print(f"  read {i + 1}/{len(files)}", flush=True)

    os.makedirs(cache_dir, exist_ok=True)
    path = cache_path(cache_dir)
    tmp = path + ".tmp.npz"  # write-then-rename so an interrupted job never leaves a half-written cache
    np.savez(tmp, images=images, names=np.array(names), **{k: np.array(v) for k, v in meta.items()})
    os.replace(tmp, path)
    print(f"Wrote {path}")
    return path


def load_cache(data_dir=DEFAULT_DATA_DIR, cache_dir=DEFAULT_CACHE_DIR):
    path = cache_path(cache_dir)
    if not os.path.exists(path):
        print(f"No cache at {path}, building it (one-time).")
        build_cache(data_dir, cache_dir)
    with np.load(path) as d:
        cache = {k: d[k] for k in d.files}
    missing = [k for k in META_FIELDS if k not in cache]
    if missing:
        raise RuntimeError(f"The cache {path} has no {missing}; it was built by an older data.py. "
                           f"Rebuild it: python data.py cache")
    return cache


# ----------------------------------------------------------------------------------------------------
# Intensity transform
# ----------------------------------------------------------------------------------------------------
@dataclass
class IntensityTransform:
    """Invertible affine map from intensity x (Jy per pixel) to the model's data space:

        y = (max(x, 0) - mean) / std * target_std   (mean/std fitted on the training images)

    `target_std`: std of the data the network sees (0.5 gives roughly the [-1, 1] range DDPM was designed for).
    The fitted `mean`/`std` are part of the state and are stored in checkpoints (see `state_dict`).
    """

    target_std: float = 0.5
    mean: float = 0.0
    std: float = 1.0

    @torch.no_grad()
    def fit(self, x, chunk=256):
        """Fit mean/std on x: (N, H, W)."""
        n, total, total_sq = 0, 0.0, 0.0
        for i in range(0, len(x), chunk):
            z = x[i : i + chunk].double().clamp_min(0)
            n += z.numel()
            total += z.sum().item()
            total_sq += (z**2).sum().item()
        self.mean = total / n
        self.std = max((total_sq / n - self.mean**2) ** 0.5, 1e-12)
        return self

    def __call__(self, x):
        """x: (..., H, W) intensity -> y in data space."""
        return (x.clamp_min(0) - self.mean) / self.std * self.target_std

    def inverse(self, y):
        """y: (..., H, W) in data space -> intensity, clamped to be non-negative."""
        return (y / self.target_std * self.std + self.mean).clamp_min(0)

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state_dict(cls, d):
        d = dict(d)  # checkpoints from before the clean-up also store norm and gamma: only "none" and 1 are supported
        norm, gamma = d.pop("norm", "none"), d.pop("gamma", 1.0)
        if norm != "none" or gamma != 1.0:
            raise ValueError(f"unsupported intensity transform (norm {norm}, gamma {gamma}): only norm none, gamma 1")
        return cls(**d)


# ----------------------------------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------------------------------
def load_dataset(target_std=0.5, data_dir=DEFAULT_DATA_DIR, cache_dir=DEFAULT_CACHE_DIR):
    """(x, transform): every image of the cache in data space, (N, 1, H, W) float32, and the transform fitted on them."""
    images = torch.from_numpy(load_cache(data_dir, cache_dir)["images"])
    tf = IntensityTransform(target_std=target_std).fit(images)
    return tf(images).unsqueeze(1).contiguous(), tf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["cache"])
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--cache_dir", default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    build_cache(args.data_dir, args.cache_dir)
