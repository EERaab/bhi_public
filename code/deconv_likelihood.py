"""Deconvolution likelihood for DPS (dps.py, config "likelihood": "deconv"): a side experiment, a sanity check of the
DPS setup with a simple linear forward model instead of the EHT closure likelihood.

The forward model and likelihood are used as is from Z.Z.'s rwd package (copied to ../.code, github.com/zgbkdlm/rwd),
rwd/likelihoods.py, make_deconv (JAX). Nothing in it is changed; this file only connects it to the PyTorch sampler:

    y = A(x) + n,   A(x) = (k * T(x)) at every second pixel (blur, then downsampling by 2),   n ~ N(0, obs_var I)
    k: normalised Gaussian kernel, kernel_config = ("gaussian", size, sigma in pixels)
    T(x) = x / (brightest training pixel), x in Jy per pixel: the image scaled to peak ~1 (their code expects [0, 1]),
           the same idea as the paper's flux multiplier m

DPS steers on ||r|| = ||y - A(x0_hat)|| / sqrt(obs_var), computed from their log-likelihood:
    log p(y | x) = -||r||^2 / 2 + c,   c = -(N / 2) log(2 pi obs_var),   N = number of measurements per sample
so ||r|| = sqrt(-2 (log p(y | x) - c)). Its gradient with respect to the image is taken with jax.grad and handed back
to PyTorch, which carries it on through the network (torch.autograd.grad with grad_outputs, in dps.py).
chi^2 = ||r||^2 / N: ~1 for a fit at the noise level.
"""
import math
import os
import sys

import numpy as np
import torch

RWD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".code")  # the rwd repository
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # JAX must not take most of the GPU memory from torch
if torch.cuda.is_available():
    torch.cuda.init()  # as their demos/pnpdm-cond.py: torch must start on the GPU before JAX (cuBLAS problem)
sys.path.insert(0, RWD)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from rwd.likelihoods import make_deconv  # noqa: E402


def to_jax(t):
    return jnp.asarray(t.detach().cpu().numpy())


def to_torch(a, like):
    return torch.as_tensor(np.array(a), dtype=like.dtype, device=like.device)  # np.array: a writable copy


class Deconvolution:
    """The rwd deconvolution likelihood, with images x as torch tensors (n, 1, H, W) in Jy per pixel."""
    is_deconvolution = True  # dps.py: use norm_and_grad instead of the EHT terms

    def __init__(self, kernel, obs_var, scale_jy):
        self.kernel, self.obs_var, self.scale_jy = tuple(kernel), obs_var, scale_jy
        logpdf, generate_obs, _ = make_deconv(transform_fn=lambda x: x / scale_jy, kernel_config=self.kernel,
                                              obs_var=obs_var)
        self.generate_obs = generate_obs

        def norms(x, y):  # ||r|| per sample, from their log-likelihood
            n_meas = y[0].size
            c = -0.5 * n_meas * math.log(2 * math.pi * obs_var)
            return jnp.sqrt(-2 * (logpdf(y, x) - c))

        def summed(x, y):  # the sum keeps the gradients of different samples apart; the norms go along as aux
            r = norms(x, y)
            return r.sum(), r

        self._norms = jax.jit(norms)
        self._norm_and_grad = jax.jit(jax.grad(summed, has_aux=True))

    def simulate(self, truth, seed):
        """Measurements y of the image truth (1, 1, H, W), noise from jax.random.PRNGKey(seed)."""
        return to_torch(self.generate_obs(jax.random.PRNGKey(seed), to_jax(truth)), truth)

    def norm_and_grad(self, x, y):
        """(||r|| per sample, its gradient with respect to x), as torch tensors like x."""
        grad, r = self._norm_and_grad(to_jax(x), to_jax(y))
        return to_torch(r, x), to_torch(grad, x)

    def chi2(self, x, y):
        """||r||^2 / N per sample: ~1 for a fit at the noise level."""
        r = to_torch(self._norms(to_jax(x), to_jax(y)), x)
        return r**2 / y[0].numel()

    def neg_log_likelihood(self, x, y):
        """f = ||r||^2 / 2 (the log-likelihood up to its constant), as fwd_model.Observation.neg_log_likelihood."""
        r = to_torch(self._norms(to_jax(x), to_jax(y)), x)
        return r**2 / 2
