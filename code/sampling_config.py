"""Sampler configurations: what is done to the estimate of the clean image x0_hat while sampling, and where the results
go. Used by sample.py (prior samples) and dps.py (posterior samples).

A config is a JSON file; its name (without .json) names the output folder:
    runs/<model>/prior/<config>/samples.pt     sample.py, configs in configs/prior/
    runs/<model>/dps/<config>/<data>.pt        dps.py,    configs in configs/dps/   (<data>: truth<i> for --train_image i, or m87)
A copy of the config is saved as config.json next to the results. A script refuses to add results to a folder whose
config.json differs from the config it is given (except for n), so a config edited after use cannot mix results.

Keys (defaults in DEFAULTS / DPS_DEFAULTS):
    activation        applied to x0_hat at every step: in the prior step (mean of q(x_{t-1} | x_t, x0_hat)) and, for
                      DPS, in the likelihood unless likelihood_activation is given. One of
                          {"kind": "none"}
                          {"kind": "clamp"}                    hard clamp at zero intensity (0 Jy)
    final_clamp       true: the returned sample is clamped at 0 Jy (negative intensities set to 0); false: returned as is
    n, batch, seed    number of samples, batch size, seed (batch b uses seed + b)
DPS only:
    likelihood_activation   as activation, but for x0_hat inside the likelihood only; null: the same as activation
    zeta              step size zeta' of the DPS correction (required)
    flux_sigma        sigma_flux in Jy; null: the paper's value
    term_weights      {"cp": w_cp, "lca": w_lca, "flux": w_flux}: weights of the blocks of the residual inside the
                      joint norm, ||(w_cp r_cp, w_lca r_lca, w_flux r_flux)||; null: all 1 (the original DPS setup).
                      A weight w_k is the same as sigma_k -> sigma_k / w_k.
    likelihood        "eht" (default): the closure likelihood; "deconv": side experiment, rwd's deconvolution
                      likelihood (deconv_likelihood.py), with
    deconv            {"kernel": ["gaussian", size, sigma_px], "obs_var": ...} (flux_sigma, term_weights unused)
    likelihood_step_max   null (default): the DPS correction as is; c: its size is clipped per sample and step to
                      ||zeta' grad|| <= c sqrt(beta_t D) (D pixels), c times the expected size of the noise added in that
                      step, keeping its direction (c = 1: never larger than the noise level); [start, end]: c runs
                      log-linearly from start at the first step (t = T) to end at the last (t = 0), e.g. [1, 0.01]
"""
import argparse
import json
import os

from train import ADDED_LATER, load_data

BASE = dict(final_clamp=True, n=128, batch=16, seed=0)
DEFAULTS = {  # per sampler: "prior" (sample.py), "dps" (dps.py)
    "prior": {**BASE, "activation": {"kind": "none"}},
    "dps": {**BASE, "activation": {"kind": "none"}, "likelihood_activation": None, "zeta": None, "flux_sigma": None,
            "term_weights": None, "likelihood": "eht", "deconv": None, "likelihood_step_max": None,
            "n": 16},
}


def load_config(path, sampler="prior"):
    """(name, config with defaults filled in) of the JSON file at path, for sampler "prior" or "dps"."""
    with open(path) as f:
        cfg = json.load(f)
    defaults = DEFAULTS[sampler]
    unknown = set(cfg) - set(defaults)
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}; allowed: {sorted(defaults)}")
    cfg = {**defaults, **cfg}
    if sampler == "dps" and cfg["zeta"] is None:
        raise ValueError(f"{path}: a DPS config needs zeta")
    return os.path.splitext(os.path.basename(path))[0], cfg


def zero_intensity(tf):
    """0 Jy in the model's data space."""
    return -tf.mean / tf.std * tf.target_std


def brightest_training_pixel(ck, cache_dir=None):
    """Brightest pixel of the run's training images, in data space (same data settings as in training)."""
    run_args = argparse.Namespace(**{**ADDED_LATER, **ck["args"]})
    run_args.cache_dir = cache_dir or run_args.cache_dir
    x, _ = load_data(run_args, ck)
    return x.max().item()


def make_activation(spec, tf):
    """The map applied to x0_hat (data space -> data space) for an activation spec (see the module docstring)."""
    if spec["kind"] == "none":
        return lambda x: x
    if spec["kind"] == "clamp":
        zero = zero_intensity(tf)
        return lambda x: x.clamp(min=zero)
    raise ValueError(f"unknown activation {spec}")


def make_final(cfg, tf):
    """The map applied to the returned sample: clamp at 0 Jy if cfg["final_clamp"], else None."""
    zero = zero_intensity(tf)
    return (lambda x: x.clamp(min=zero)) if cfg["final_clamp"] else None


def output_dir(checkpoint, kind, name):
    """runs/<model>/<kind>/<name>, kind "prior" or "dps"."""
    return os.path.join(os.path.dirname(os.path.abspath(checkpoint)), kind, name)


def check_or_write_config(folder, cfg, ignore=("n",)):
    """Save cfg as folder/config.json, or stop if a different config is already saved there."""
    path = os.path.join(folder, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        differ = sorted(k for k in set(saved) | set(cfg) if k not in ignore and saved.get(k) != cfg.get(k))
        if differ:
            raise SystemExit(f"{path} differs from the given config in {differ}: give the new setup its own config name")
    else:
        os.makedirs(folder, exist_ok=True)
        with open(path, "w") as f:
            json.dump(cfg, f, indent=1)
