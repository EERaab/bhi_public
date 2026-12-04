"""Write one DPS config per point of a grid over zeta' and the residual-block weights (term_weights).

    python make_grid.py --name eht2 --base configs/dps/grid_eht2/grid_eht2_z1_cp1_lca1_fl1_sm1.json \
        --zeta 1 0.1 0.01 0.001 0.0001 --w_flux 1 0.1 --step_max none 1 1:0.01 --n 16
        -> configs/dps/grid_eht2/grid_eht2_z1_cp1_lca1_fl1_smnone.json, ... (5 x 2 x 3 = 30 configs)
    (grid_eht2 was made from a config since moved to .old_code; any of its configs as the base gives the same 30.)

--step_max (likelihood_step_max of the config): none (no clip), c (clip at c times the noise level), or start:end (c
log-linear from start at the first step to end at the last). Without --step_max the base config's value is kept and
the names have no _sm part.
Every config is the base config with zeta, term_weights, n (and likelihood_step_max) replaced; everything else (activations, final clamp,
flux_sigma, batch, seed) comes from the base. The file names start with the grid name, so the output folders
(runs/<model>/dps/<config>) of different grids do not collide. Run them with dps_grid_arrhenius.sh.
"""
import argparse
import itertools
import json
import os

from sampling_config import load_config

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", required=True, help="grid name (folder configs/dps/grid_<name>)")
p.add_argument("--base", required=True, help="the DPS config the grid points are based on")
p.add_argument("--zeta", type=float, nargs="+", required=True)
p.add_argument("--w_cp", type=float, nargs="+", default=[1.0])
p.add_argument("--w_lca", type=float, nargs="+", default=[1.0])
p.add_argument("--w_flux", type=float, nargs="+", default=[1.0])
p.add_argument("--step_max", nargs="+", default=None, help="none, c or start:end (see above)")
p.add_argument("--n", type=int, default=64, help="samples per grid point")
args = p.parse_args()


def parse_step_max(text):
    """(config value, name part) of one --step_max value."""
    if text == "none":
        return None, "_smnone"
    if ":" in text:
        start, end = (float(v) for v in text.split(":"))
        return [start, end], f"_sm{start:g}to{end:g}"
    return float(text), f"_sm{float(text):g}"


# without --step_max: one entry, the base config's value kept (see below)
step_maxes = [(None, "")] if args.step_max is None else [parse_step_max(v) for v in args.step_max]

_, base = load_config(args.base, sampler="dps")
folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "dps", f"grid_{args.name}")
if os.path.exists(folder):
    raise SystemExit(f"{folder} exists: choose another grid name or delete it")
os.makedirs(folder)

for zeta, w_cp, w_lca, w_flux, (step_max, sm_name) in itertools.product(args.zeta, args.w_cp, args.w_lca, args.w_flux,
                                                                          step_maxes):
    cfg = {**base, "zeta": zeta, "term_weights": {"cp": w_cp, "lca": w_lca, "flux": w_flux}, "n": args.n}
    if args.step_max is not None:
        cfg["likelihood_step_max"] = step_max
    name = f"grid_{args.name}_z{zeta:g}_cp{w_cp:g}_lca{w_lca:g}_fl{w_flux:g}{sm_name}"
    with open(os.path.join(folder, f"{name}.json"), "w") as f:
        json.dump(cfg, f, indent=1)
n = len(os.listdir(folder))
print(f"Wrote {n} configs to {folder}; run them with e.g.\n"
      f"  sbatch --array=0-{n - 1} dps_grid_arrhenius.sh <run> configs/dps/grid_{args.name} --paper_synthetic")
