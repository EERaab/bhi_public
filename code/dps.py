"""Diffusion posterior sampling (DPS, Chung et al. 2023) with a trained DDPM prior and the EHT closure likelihood.

    python dps.py ../.data/runs/medium_unet_attn16_all/latest.pt configs/dps/recon_sgra/recon_sgra.json --train_image 235
    python dps.py ../.data/runs/medium_unet_attn16_all/latest.pt configs/dps/modes_sgra.json --paper_synthetic
        -> ../.data/runs/medium_unet_attn16_all/dps/recon_sgra/truth235.pt, dps/modes_sgra/fig8.pt (+ config.json)

The config (sampling_config.py) sets the activation of x0_hat in the prior step and in the likelihood, the final clamp
at 0 Jy, zeta', sigma_flux, the number of samples, the batch size and the seed.

Set up as the original code (github.com/DPS2022/diffusion-posterior-sampling, 1000-step DDPM): every step is the prior
sampler's ancestral step (as DDPM.sample, with the activation) from x_t to x'_{t-1}, followed by

    x_{t-1} = x'_{t-1} - zeta' * grad_{x_t} ||r(x0_hat(x_t))||
    (optionally with the residual blocks weighted inside the norm: config term_weights)

r: the whitened residuals of the closure phases, log closure amplitudes and flux, so ||r|| = sqrt(2 f) with f of Eq. 22
(fwd_model.neg_log_likelihood). The gradient goes through the network. In the likelihood, x0_hat (after the likelihood
activation) is mapped to Jy with the affine inverse of the intensity transform, without a clamp at 0 Jy. After the last
step the final clamp (if on) sets negative intensities to 0.
Deviation: the norm is taken per sample (the original takes it over the whole batch, but runs one sample at a time).

--train_image i: training image i (index in the dataset cache) is the ground truth; its measurements are simulated with
noise (fwd_model.Observation.simulate) on the (u, v) coverage and noise levels of the paper's synthetic Sgr A* observation
file, at the image's own field of view. (Only the observing setup comes from that file, not its truth or measurements.)
Output file truth<i>.pt (keys truth, truth_index).
--setup m87 (with --train_image): the measurements are simulated on the M87 2017 day 096 coverage and noise levels
instead, at the image's own field of view, with the noise scaled to the measured M87 total flux (ref_flux = y^flux of
the file); output truth<i>_m87.pt (key setup).
--real: the stored M87 measurements, field of view M87_FOV_MUAS.
--paper_synthetic: the paper's synthetic Sgr A* measurements as stored (its Figure 8 data) and its ground truth, at the
ground truth's field of view (158 µas); output fig8.pt.
Config "likelihood": "deconv" (side experiment): instead of the EHT likelihood, rwd's deconvolution likelihood
(deconv_likelihood.py), with --train_image or --paper_synthetic (its ground truth only; measurements simulated).
Output files are never overwritten; with the diagnostics of dps_sample: norm, norm_cp, norm_lca, norm_flux, grad_norm
(T, n), row t = step t, and first_nonfinite (n,).
"""
import argparse
import os
import time

import numpy as np
import torch

from data import DEFAULT_CACHE_DIR, load_cache
from fwd_model import SIGMA_FLUX, UAS, Observation
from sampling_config import (brightest_training_pixel, check_or_write_config, load_config, make_activation, make_final,
                             output_dir)
from train import load_run, setup_device

EHT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".data", "eht")  # made by eht_data.py
M87_FOV_MUAS = 65.2  # 18 GM/c^2 for M87, the field of view of the fov_gm 18 training images


def step_cap(step_max, i, T):
    """c of the step clip at step i (i = T - 1: the first step, i = 0: the last). A number c is used at every step;
    a pair [start, end] runs log-linearly from start at the first step to end at the last."""
    if isinstance(step_max, (int, float)):
        return step_max
    start, end = step_max
    return start * (end / start) ** (1 - i / (T - 1))


def dps_sample(diffusion, model, tf, obs, y, n, zeta, seed, activation, likelihood_activation, final=None,
               shape=(1, 256, 256), term_weights=None, step_max=None):
    """n posterior samples in data space; as DDPM.sample plus the DPS correction after every step.
    activation: map applied to x0_hat in the prior step; likelihood_activation: the one inside the likelihood;
    final: map applied to the returned sample (or None).
    term_weights: weights of the residual blocks inside the joint norm (None: all 1, the original setup).
    step_max: None (the original setup), or c: the DPS correction zeta' grad is scaled down, per sample and step, to
    size at most c sqrt(beta_t D) (D pixels; the expected size of the noise sqrt(beta_t) z of the step); or a pair
    [start, end]: c changes log-linearly over the steps (step_cap).
    Also returns diagnostics, per step t (row t) and sample: the (weighted) norm ||r|| whose gradient is taken, the
    UNWEIGHTED norms of its closure-phase, log closure amplitude and flux blocks, and the norm of the gradient
    grad_{x_t} ||r||; and per sample the first t
    (counting down) after which x_{t-1} is non-finite (-1: never).
    Prior vs likelihood, per step and sample (added 2026-11-29): score_norm = ||grad log p_t(x_t)|| =
    ||eps_theta(x_t, t)|| / sqrt(1 - abar_t) (the prior's score, from the raw x0_hat); prior_step = ||mean of the
    ancestral step - x_t|| (the prior's deterministic move); noise_step = ||sqrt(beta_t) z|| (the noise added);
    likelihood_step = ||zeta' grad ||r|| || (the DPS correction applied, after the step_max clip if on). All in data
    space."""
    device = diffusion.betas.device
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(n, *shape, generator=gen, device=device)
    per_step = ("norm", "norm_cp", "norm_lca", "norm_flux", "grad_norm",
                "score_norm", "prior_step", "noise_step", "likelihood_step")
    diag = {k: torch.full((diffusion.T, n), float("nan")) for k in per_step}
    diag["first_nonfinite"] = torch.full((n,), -1, dtype=torch.long)
    for i in reversed(range(diffusion.T)):
        x = x.requires_grad_()
        x0_raw = diffusion.denoise(model, x, torch.full((n,), i, device=device, dtype=torch.long))

        # prior step: mean of q(x_{t-1} | x_t, x0_hat) plus noise
        prior_mean = diffusion.coef_x0[i] * activation(x0_raw) + diffusion.coef_xt[i] * x
        noise = torch.zeros_like(x)
        if i > 0:
            noise = diffusion.betas[i].sqrt() * torch.randn(x.shape, generator=gen, device=device)
        x_prev = prior_mean + noise

        # likelihood step: ||r|| per sample; summing the norms keeps the gradients of different samples apart
        img = likelihood_activation(x0_raw) / tf.target_std * tf.std + tf.mean  # Jy per pixel (affine, no clamp at 0)
        if getattr(obs, "is_deconvolution", False):  # side experiment (deconv_likelihood.py): ||r|| and its gradient
            norm, grad_img = obs.norm_and_grad(img, y)  # with respect to img, from JAX; on through the network here
            grad = torch.autograd.grad(img, x, grad_outputs=grad_img)[0]
            terms = ()
        else:
            terms = obs.neg_log_likelihood_terms(img, y)  # f_cp, f_lca, f_flux
            w = (1.0, 1.0, 1.0) if term_weights is None else (term_weights["cp"], term_weights["lca"], term_weights["flux"])
            norm = (2 * sum(wk**2 * f for wk, f in zip(w, terms))).sqrt()  # joint norm of the weighted residual blocks
            grad = torch.autograd.grad(norm.sum(), x)[0]
        x_t = x.detach()
        step = zeta * grad  # the DPS correction
        if step_max is not None:  # optional: ||step|| <= c * sqrt(beta_t D), per sample, direction kept
            limit = step_cap(step_max, i, diffusion.T) * (diffusion.betas[i] * x[0].numel()).sqrt()
            size = step.flatten(1).norm(dim=1).view(-1, *[1] * (x.dim() - 1))
            step = step * (limit / size).clamp(max=1.0)
        x = (x_prev - step).detach()

        diag["norm"][i] = norm.detach().cpu()
        for name, f in zip(("norm_cp", "norm_lca", "norm_flux"), terms):  # (no blocks for deconv: stay NaN)
            diag[name][i] = (2 * f).sqrt().detach().cpu()  # ||r|| of each block: norm^2 = their squares summed
        diag["grad_norm"][i] = grad.flatten(1).norm(dim=1).cpu()
        with torch.no_grad():  # prior vs likelihood: the prior's score and the sizes of the three parts of the update
            abar = diffusion.alpha_bar[i]
            eps = (x_t - abar.sqrt() * x0_raw.detach()) / (1 - abar).sqrt()  # eps_theta(x_t, t), from the raw x0_hat
            diag["score_norm"][i] = (eps.flatten(1).norm(dim=1) / (1 - abar).sqrt()).cpu()
            diag["prior_step"][i] = (prior_mean.detach() - x_t).flatten(1).norm(dim=1).cpu()
            diag["noise_step"][i] = noise.flatten(1).norm(dim=1).cpu()
        diag["likelihood_step"][i] = step.flatten(1).norm(dim=1).cpu()  # as applied (after the clip, if on)
        new = (~torch.isfinite(x).flatten(1).all(1)).cpu() & (diag["first_nonfinite"] < 0)
        diag["first_nonfinite"][new] = i
    return (x if final is None else final(x)), diag


def add_data_arguments(p):
    """Command-line options for the data."""
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--train_image", type=int,
                      help="training image i (dataset cache index) as ground truth, measurements simulated")
    data.add_argument("--real", action="store_true", help="the M87 2017 day 096 measurements")
    data.add_argument("--paper_synthetic", action="store_true",
                      help="the paper's synthetic Sgr A* measurements and ground truth (its Figure 8), as stored")
    p.add_argument("--setup", choices=["sgra", "m87"], default="sgra",
                   help="with --train_image: the observing setup the measurements are simulated on (default sgra)")
    p.add_argument("--cache_dir", default=None, help="dataset cache (default: the one used in training)")
    p.add_argument("--eht_dir", default=EHT, help="folder with the files made by eht_data.py")


def load_measurements(args, cfg, device):
    """(Observation, measurements y, ground-truth image or None) for --train_image i / --real / --paper_synthetic;
    sigma_flux from the config (else the paper's value). Simulated data: noise drawn with the config's seed.
    --paper_synthetic: the measurements stored in synthetic_sgra.npz (the paper's Figure 8 data, simulated by
    Sun & Bouman 2021, not by us), at the field of view of its ground truth gt.fits (fig8_truth.npz, 158 µas), with the
    paper's synthetic sigma_flux = sqrt(2) / m, m = round(1 / brightest pixel of gt regridded to 64 x 64)."""
    truth = None
    if args.real:
        obs = Observation(os.path.join(args.eht_dir, "m87_2017_096.npz"), M87_FOV_MUAS, device=device)
        y = obs.real_data()
    elif args.paper_synthetic:
        gt = np.load(os.path.join(args.eht_dir, "fig8_truth.npz"))
        obs = Observation(os.path.join(args.eht_dir, "synthetic_sgra.npz"), float(gt["fov_muas"]), device=device)
        y = obs.real_data()
        y.flux_sigma = torch.full_like(y.flux_sigma, SIGMA_FLUX / float(gt["multiplier"]))
        truth = torch.as_tensor(gt["image"]).float()[None, None].to(device)  # Jy per pixel, 128 x 128
        print(f"paper's synthetic data (Figure 8): ground truth gt.fits, {truth.shape[-1]} px, "
              f"{float(gt['fov_muas']):.1f} µas, total flux {truth.sum():.3f} Jy")
        print(f"chi^2 of the ground truth against the data: {obs.chi2(truth, y).item():.2f}")  # saved as truth_chi2
    else:
        cache = load_cache(cache_dir=args.cache_dir or DEFAULT_CACHE_DIR)
        i = args.train_image
        truth = torch.as_tensor(cache["images"][i])[None, None].to(device)  # Jy per pixel
        print(f"training image {i} (ground truth): {cache['names'][i]}, {cache['source'][i]}, "
              f"{cache['fov_gm'][i]:.1f} GM/c^2, total flux {truth.sum():.3f} Jy")
        if args.setup == "m87":  # M87 coverage; the file has no ref_flux: its measured total flux
            obs = Observation(os.path.join(args.eht_dir, "m87_2017_096.npz"), float(cache["fov_muas"][i]), device=device)
            obs.ref_flux = float(obs.data["flux"])
        else:
            obs = Observation(os.path.join(args.eht_dir, "synthetic_sgra.npz"), float(cache["fov_muas"][i]),
                              device=device)
        print(f"setup {args.setup}: field of view {float(cache['fov_muas'][i]):.1f} µas, ref_flux {obs.ref_flux:.3g} Jy")
        y = obs.simulate(truth, generator=torch.Generator(device=device).manual_seed(cfg["seed"]))
        print(f"chi^2 of the ground truth against its simulated data: {obs.chi2(truth, y).item():.2f}")  # saved as truth_chi2
    if cfg["flux_sigma"] is not None:
        y.flux_sigma = torch.full_like(y.flux_sigma, cfg["flux_sigma"])
    print(f"y^flux {y.flux.item():.3f} Jy, sigma_flux {y.flux_sigma.item():.2g} Jy")
    return obs, y, truth


def load_deconvolution(args, cfg, tf, ck, device):
    """(Deconvolution, measurements y, ground truth) for config "likelihood": "deconv" (side experiment,
    deconv_likelihood.py): the ground truth blurred, downsampled and noised by rwd's make_deconv, noise from the
    config's seed. T(x) = x / brightest training pixel (Jy). Ground truth: training image i (--train_image), or the
    paper's Figure 8 ground truth gt.fits (--paper_synthetic; 128 px, upsampled 2x by repeating each pixel, each
    divided by 4, so the total flux is kept)."""
    from deconv_likelihood import Deconvolution  # needs JAX: imported only here
    if args.real:
        raise SystemExit("the deconvolution likelihood needs a ground truth: --train_image or --paper_synthetic")
    peak_jy = brightest_training_pixel(ck, args.cache_dir) / tf.target_std * tf.std + tf.mean  # data space -> Jy
    obs = Deconvolution(cfg["deconv"]["kernel"], cfg["deconv"]["obs_var"], peak_jy)
    if args.paper_synthetic:
        gt = torch.as_tensor(np.load(os.path.join(args.eht_dir, "fig8_truth.npz"))["image"]).float()  # Jy per pixel
        k = ck["model_args"]["image_size"] // gt.shape[-1]  # 2: 128 -> 256 px
        truth = (gt.repeat_interleave(k, 0).repeat_interleave(k, 1) / k**2)[None, None].to(device)
        print(f"paper's Figure 8 ground truth gt.fits (upsampled {k}x), total flux {truth.sum():.3f} Jy")
    else:
        cache = load_cache(cache_dir=args.cache_dir or DEFAULT_CACHE_DIR)
        i = args.train_image
        truth = torch.as_tensor(cache["images"][i])[None, None].float().to(device)  # Jy per pixel
        print(f"training image {i} (ground truth): {cache['names'][i]}, total flux {truth.sum():.3f} Jy")
    print(f"deconvolution: kernel {obs.kernel}, obs_var {obs.obs_var}, T(x) = x / {peak_jy:.3g} Jy")
    y = obs.simulate(truth, cfg["seed"])
    print(f"chi^2 of the ground truth against its simulated data: {obs.chi2(truth, y).item():.2f}")  # ~1
    return obs, y, truth


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("config", help="a JSON file in configs/dps/")
    add_data_arguments(p)
    args = p.parse_args()

    name, cfg = load_config(args.config, sampler="dps")
    folder = output_dir(args.checkpoint, "dps", name)
    data_name = "m87" if args.real else "fig8" if args.paper_synthetic else f"truth{args.train_image}"  # truth<i>
    if args.train_image is not None and args.setup == "m87":
        data_name += "_m87"  # truth<i>_m87
    path = os.path.join(folder, f"{data_name}.pt")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; delete it to draw again.")

    device = setup_device()
    diffusion, model, tf, ck = load_run(args.checkpoint, device)
    check_or_write_config(folder, cfg)
    size = ck["model_args"]["image_size"]
    print(f"config {name}: {cfg}")

    deconv = cfg["likelihood"] == "deconv"
    obs, y, truth = load_deconvolution(args, cfg, tf, ck, device) if deconv else load_measurements(args, cfg, device)

    activation = make_activation(cfg["activation"], tf)
    likelihood_activation = (activation if cfg["likelihood_activation"] is None
                             else make_activation(cfg["likelihood_activation"], tf))
    final = make_final(cfg, tf)

    out, diags, t0 = [], [], time.time()
    for b in range(0, cfg["n"], cfg["batch"]):  # batch b uses seed + b
        n = min(cfg["batch"], cfg["n"] - b)
        x, diag = dps_sample(diffusion, model, tf, obs, y, n, cfg["zeta"], cfg["seed"] + b, activation,
                             likelihood_activation, final, (1, size, size), cfg["term_weights"],
                             cfg["likelihood_step_max"])
        out.append(x.cpu())
        diags.append(diag)
        print(f"{b + n}/{cfg['n']} samples, {time.time() - t0:.0f} s", flush=True)
    samples = torch.cat(out)
    diag = {k: torch.cat([d[k] for d in diags], dim=-1) for k in diags[0]}  # (T, n) and (n,)
    blown = diag["first_nonfinite"] >= 0
    if blown.any():
        print(f"{int(blown.sum())} samples became non-finite, after steps t = {diag['first_nonfinite'][blown].tolist()}")

    # data fit of the samples as images (Jy, negative pixels set to 0)
    with torch.no_grad():
        img = tf.inverse(samples.to(device))
        chi2 = obs.chi2(img, y).cpu()
        f = obs.neg_log_likelihood(img, y).cpu()
    good = "~1 (deconvolution)" if deconv else "~2"
    print(f"chi^2 of the samples ({good} is a good fit): median {chi2.nanmedian():.2f}, "
          f"min {chi2.nan_to_num(torch.inf).min():.2f}, max {chi2.nan_to_num(-torch.inf).max():.2f}")

    torch.save(dict(samples=samples, data=data_name, truth=None if truth is None else truth.cpu(),
                    truth_index=args.train_image, setup=args.setup if args.train_image is not None else None,
                    truth_chi2=None if truth is None else obs.chi2(truth, y).item(),  # reference: chi^2 at the noise level
                    likelihood=cfg["likelihood"],
                    y=y.cpu() if deconv else {k: v.cpu() for k, v in vars(y).items()},
                    fov_muas=None if deconv else obs.fov / UAS,
                    chi2=chi2, f=f, step=ck["step"], **diag), path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
