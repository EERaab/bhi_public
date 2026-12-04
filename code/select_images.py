"""Pick a set of training images to use as ground truths (dps.py --train_image i), reproducibly from a seed.

    python select_images.py --name grid_m87 --seed 2 --n 10 --groups all --source M87
        -> configs/image_sets/grid_m87.txt   (the indices, one per line)
           configs/image_sets/grid_m87.json  (the settings, the list and each image's parameters)
The settings of each set are in its .json (seed, n, groups, source, exclude). eval10 and test1 are older sets, kept
because grid_sgra and recon_sgra exclude them.

Candidates: the images of one source (--source, default SgrA: for measurements simulated on the Sgr A* coverage of the
paper's synthetic observation; M87: for the M87 coverage, dps.py --setup m87). Two groups:
    in_fov18   rendered at 18 GM/c^2
    out_fov18  any other field of view
With --groups all (all sets used in summary.ipynb) there is one group, "all": every image of the source.
--exclude: image sets (.txt) whose images are not candidates (e.g. the images used to choose a setting).
Selection: the candidate indices of each group in increasing order, then numpy.random.default_rng(seed).choice(...,
n, replace=False) on each group (first in_fov18, then out_fov18, with the same generator), and the picks sorted.
"""
import argparse
import json
import os

import numpy as np

from data import load_cache

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", required=True, help="name of the image set (files configs/image_sets/<name>.txt / .json)")
p.add_argument("--seed", type=int, required=True)
p.add_argument("--n", type=int, default=5, help="images per group")
p.add_argument("--groups", choices=["split", "all"], default="split",
               help="split: n in-fov18 and n out-fov18 images; all: n images of any field of view")
p.add_argument("--source", choices=["SgrA", "M87"], default="SgrA", help="the source of the candidate images")
p.add_argument("--exclude", nargs="*", default=[], help="image sets (.txt) whose images may not be picked")
p.add_argument("--cache_dir", default=None)
args = p.parse_args()

cache = load_cache(cache_dir=args.cache_dir) if args.cache_dir else load_cache()
source = cache["source"] == args.source
fov18 = np.isclose(cache["fov_gm"], 18.0, rtol=0.01)
excluded = {int(line) for path in args.exclude for line in open(path) if line.strip()}
keep = ~np.isin(np.arange(len(source)), sorted(excluded))
if args.groups == "split":
    candidates = {"in_fov18": np.flatnonzero(source & fov18 & keep), "out_fov18": np.flatnonzero(source & ~fov18 & keep)}
else:
    candidates = {"all": np.flatnonzero(source & keep)}

rng = np.random.default_rng(args.seed)
picks = {group: sorted(int(i) for i in rng.choice(idx, args.n, replace=False)) for group, idx in candidates.items()}
assert not excluded & {i for idx in picks.values() for i in idx}, "an excluded image was picked"
if excluded:
    print(f"excluded {len(excluded)} images ({', '.join(args.exclude)}); none of them picked")

details = {}
for group, idx in picks.items():
    print(f"{group} ({len(candidates[group])} candidates):")
    for i in idx:
        details[i] = dict(group=group, name=str(cache["names"][i]), flux_state=str(cache["flux_state"][i]),
                          spin=float(cache["spin"][i]), fov_gm=round(float(cache["fov_gm"][i]), 2),
                          fov_muas=round(float(cache["fov_muas"][i]), 1), total_flux_jy=round(float(cache["total_flux"][i]), 3))
        d = details[i]
        print(f"  {i:5d}  {d['flux_state']:4s} a={d['spin']:+.2f}  {d['fov_gm']:5.1f} GM/c^2 = {d['fov_muas']:5.1f} µas  "
              f"{d['total_flux_jy']:6.3f} Jy  {d['name'][:60]}")

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "image_sets")
os.makedirs(folder, exist_ok=True)
base = os.path.join(folder, args.name)
if os.path.exists(base + ".txt"):
    raise SystemExit(f"{base}.txt exists: choose another name or delete it")
with open(base + ".txt", "w") as f:
    f.write("\n".join(str(i) for group in picks for i in picks[group]) + "\n")
with open(base + ".json", "w") as f:
    json.dump(dict(seed=args.seed, n=args.n, groups=args.groups, source=args.source, exclude=args.exclude, **picks, details={str(k): v for k, v in details.items()}), f, indent=1)
print(f"Wrote {base}.txt and {base}.json")
