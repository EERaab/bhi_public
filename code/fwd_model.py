"""Forward model and likelihood for black hole imaging from EHT closure quantities.

Follows Wu et al. 2024, "Principled Probabilistic Imaging using Diffusion Models as Plug-and-Play Priors" (PnP-DM),
Appendix B; equation numbers below refer to that paper.

    obs = Observation(".data/eht/synthetic_sgra.npz", fov_muas=90.5)   # or m87_2017_096.npz, fov_muas=65.2
    y = obs.simulate(x_true, generator=g)       # synthetic measurements, noise on the visibilities (Eq. 21)
    y = obs.real_data()                         # the measurements stored in the file (real M87 data)
    f = obs.neg_log_likelihood(x, y)            # f(x; y) of Eq. 22, one value per image, differentiable
    obs.chi2(x, y)                              # the paper's data mismatch: reduced chi^2_cph + chi^2_logcamp (~2: good)
    forward(obs, x)                             # noiseless |V| / total flux and closures of many images (no gradient)

Images x: (B, 1, H, W) intensity in Jy per pixel, i.e. the prior's samples after IntensityTransform.inverse.
They are sum-pooled to NPIX x NPIX pixels (total flux unchanged) before the Fourier transform.
Measurements y have a leading batch dimension that broadcasts against x (one truth, many samples: y of size 1).
The data files are made by eht_data.py (ehtim); this file needs torch and numpy only.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

NPIX = 64                    # image size of the forward model (as the paper)
SIGMA_FLUX = math.sqrt(2.0)  # paper's sigma_flux of Eq. 22, in its image units (Jy times the multiplier m)
UAS = math.pi / 180 / 3600 / 1e6  # one microarcsecond in radians
# Guard for |V| in the closures (Jy): |V| is computed as sqrt(|V|^2 + EPS_VIS^2), so log|V| and V / |V| and their
# gradients stay finite at V = 0. Far below the smallest |V| of the data (~2e-3 Jy) and of training images on both
# coverages (~2e-4 Jy): relative change of |V| <= 1e-5 there.
EPS_VIS = 1e-6

# Gaussian of the paper's multiplier heuristic for real data (process_obs: zbl, prior_fwhm).
M_GAUSS_FLUX, M_GAUSS_FWHM_UAS = 0.6, 40.0


@dataclass
class Measurements:
    """y = (y^cph, y^logcamp, y^flux) of Eq. 22 with their sigmas. Shapes (B, n) or (B,)."""
    cp: torch.Tensor          # y^cph, radians
    cp_sigma: torch.Tensor    # sigma_cph
    lca: torch.Tensor         # y^logcamp
    lca_sigma: torch.Tensor   # sigma_logcamp
    flux: torch.Tensor        # y^flux, Jy
    flux_sigma: torch.Tensor  # sigma_flux in Jy. The paper's sigma_flux / m: only this ratio enters Eq. 22
                              # (m converts Jy to the paper's image units). Default: the paper's value, see below.


def pixel_coords(fov, npix):
    """Pixel-centre coordinates (radians) along one axis, as ehtim's ftmatrix: the first pixel at +fov/2 - pixel/2."""
    pdim = fov / npix
    return pdim * (npix / 2 - 0.5 - np.arange(npix))


def fourier_matrix(u, v, fov, npix):
    """F with F[k, p] = sinc^2(u_k d) sinc^2(v_k d) exp(+2 pi i (u_k x_p + v_k y_p)), d the pixel size: the visibility
    of pixel p at the k-th (u, v). This is ehtim's ftmatrix (sign, pixel centres, row-major pixel order, triangle pixel
    shape whose Fourier transform is the sinc^2), which builds the paper's A matrices. Shape (K, npix * npix)."""
    d = fov / npix
    x = pixel_coords(fov, npix)  # columns
    y = pixel_coords(fov, npix)  # rows
    phase = 2 * np.pi * (v[:, None, None] * y[None, :, None] + u[:, None, None] * x[None, None, :])
    pulse = (np.sinc(u * d) * np.sinc(v * d)) ** 2  # np.sinc(z) = sin(pi z) / (pi z)
    return (pulse[:, None, None] * np.exp(1j * phase)).reshape(len(u), npix * npix)


class Observation:
    """One observation: its (u, v) points, noise levels and closure structure, and the measurements stored with it."""

    def __init__(self, path, fov_muas, npix=NPIX, device="cpu", eps=EPS_VIS):
        with np.load(path) as f:
            d = dict(f)
        self.fov, self.npix, self.device, self.eps = fov_muas * UAS, npix, device, eps
        t = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)
        self.F = t(fourier_matrix(d["vis_u"], d["vis_v"], self.fov, npix), torch.complex64)  # F_{a,b}^t of Eq. 21
        self.vis_sigma = t(d["vis_sigma"])                       # std of eta (Eq. 21), per real/imaginary part
        self.cp_index, self.cp_conj = t(d["cp_index"], torch.long), t(d["cp_conj"], torch.bool)
        self.lca_index = t(d["lca_index"], torch.long)
        a, b = d["flux_stations"]                                # the ALMA-APEX baseline, which measures y^flux
        self.flux_rows = t(np.flatnonzero((d["vis_t1"] == a) & (d["vis_t2"] == b) | (d["vis_t1"] == b) & (d["vis_t2"] == a)), torch.long)
        self.ref_flux = float(d["ref_flux"]) if "ref_flux" in d else None
        self.data = d

    # ------------------------------------------------------------------------------------------------
    # Forward model
    # ------------------------------------------------------------------------------------------------
    def pool(self, x):
        """(B, 1, H, W) -> (B, npix * npix), summing blocks of pixels (total flux unchanged)."""
        k = x.shape[-1] // self.npix
        return (F.avg_pool2d(x, k) * k * k).flatten(1)

    def visibilities(self, x):
        """F_{a,b}^t(x) for every row of the visibility table (Eq. 21 without gains and noise). (B, K) complex."""
        return self.pool(x).to(self.F.dtype) @ self.F.T

    def magnitude(self, v):
        """|v| guarded at 0: sqrt(|v|^2 + eps^2). Equal to |v| for |v| >> eps, with a finite gradient everywhere."""
        return (v.real**2 + v.imag**2 + self.eps**2).sqrt()

    def triangle_legs(self, vis):
        """The three visibilities V_ab, V_bc, V_ca of every closure triangle, from visibilities (B, K): (B, n_cp, 3)."""
        legs = vis[:, self.cp_index]
        return torch.where(self.cp_conj, legs.conj(), legs)     # legs measured as the reversed baseline

    def closures(self, vis):
        """A^cph and A^logcamp of App. B, from visibilities (B, K). Returns (B, n_cp), (B, n_lca)."""
        cp = torch.angle(self.triangle_legs(vis).prod(-1))      # angle(V_ab V_bc V_ca)
        amp = self.magnitude(vis[:, self.lca_index]).log()       # (B, n_lca, 4)
        lca = amp[..., 0] + amp[..., 1] - amp[..., 2] - amp[..., 3]   # log(|V_ab| |V_cd| / (|V_ac| |V_bd|))
        return cp, lca

    def closure_sigmas(self, vis, vis_sigma):
        """sigma_cph and sigma_logcamp as ehtim computes them from visibilities and their noise levels (first-order
        error propagation): sqrt(sum_k sigma_k^2 / |V_k|^2) over the legs of each closure."""
        inv_snr2 = (vis_sigma / vis.abs()) ** 2                  # (B, K)
        return inv_snr2[:, self.cp_index].sum(-1).sqrt(), inv_snr2[:, self.lca_index].sum(-1).sqrt()

    # ------------------------------------------------------------------------------------------------
    # Measurements
    # ------------------------------------------------------------------------------------------------
    def multiplier_gaussian(self):
        """Paper's multiplier for real data: 1 / (brightest pixel of a 0.6 Jy Gaussian, FWHM 40 µas, on our grid)."""
        s = M_GAUSS_FWHM_UAS * UAS / (2 * math.sqrt(2 * math.log(2)))
        x = pixel_coords(self.fov, self.npix)
        g = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2 * s**2))
        return 1.0 / (M_GAUSS_FLUX * g.max() / g.sum())

    def real_data(self):
        """The measurements stored in the file (for m87_2017_096.npz: the preprocessed EHT data).
        sigma_flux (Jy) = SIGMA_FLUX / m with the paper's real-data multiplier (~0.5 mJy for M87)."""
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device)[None]
        return Measurements(cp=t(self.data["cp"]), cp_sigma=t(self.data["cp_sigma"]), lca=t(self.data["lca"]),
                            lca_sigma=t(self.data["lca_sigma"]), flux=t(self.data["flux"]),
                            flux_sigma=t(SIGMA_FLUX / self.multiplier_gaussian()))

    @torch.no_grad()
    def simulate(self, x_true, noise=True, generator=None):
        """Synthetic measurements of the truths x_true (B, 1, H, W), as the paper's synthetic data:
        V = F(x) + eta (Eq. 21; station gain errors are left out, they cancel in closures), closures and their sigmas
        from the noisy V, y^flux = median |V| on ALMA-APEX, sigma_flux (Jy) = SIGMA_FLUX / m with the paper's synthetic
        multiplier m = round(1 / brightest truth pixel).
        The noise levels of the file are scaled by (truth flux / ref_flux), so every truth has the signal-to-noise of
        the observation the file comes from."""
        if self.ref_flux is None:
            raise ValueError("simulate() needs the file's ref_flux: use synthetic_sgra.npz")
        vis = self.visibilities(x_true)
        total = x_true.flatten(1).sum(1, keepdim=True)
        vis_sigma = self.vis_sigma * (total / self.ref_flux)     # (B, K)
        if noise:
            re = torch.randn(vis.shape, generator=generator, device=self.device)
            im = torch.randn(vis.shape, generator=generator, device=self.device)
            vis = vis + vis_sigma * torch.complex(re, im)
        cp, lca = self.closures(vis)
        cp_sigma, lca_sigma = self.closure_sigmas(vis, vis_sigma)
        flux = vis[:, self.flux_rows].abs().median(1).values
        m = torch.round(1.0 / self.pool(x_true).amax(1))
        return Measurements(cp=cp, cp_sigma=cp_sigma, lca=lca, lca_sigma=lca_sigma, flux=flux, flux_sigma=SIGMA_FLUX / m)

    # ------------------------------------------------------------------------------------------------
    # Likelihood
    # ------------------------------------------------------------------------------------------------
    def neg_log_likelihood_terms(self, x, y):
        """The three terms of f(x; y) of Eq. 22: closure phases, log closure amplitudes, flux; one value per image each.
        The closure-phase term uses 1 - cos(r) instead of r^2 / 2: equal for small residuals r, but without a jump where
        the phase wraps around +-pi. The flux term is in Jy, with y.flux_sigma in Jy (equal to the paper's term in its
        units m * Jy).
        cos(y_cp - cp) is computed without the angle, as Re(exp(-i y_cp) prod_k V_k / |V_k|) over the three legs, with the
        guarded magnitude: the same value, but its gradient stays finite where a visibility is 0 (that of the angle
        does not)."""
        vis = self.visibilities(x)
        _, lca = self.closures(vis)
        legs = self.triangle_legs(vis)
        phasor = (legs / self.magnitude(legs)).prod(-1)          # exp(i cp), (B, n_cp)
        cos_residual = (phasor * torch.polar(torch.ones_like(y.cp), -y.cp)).real
        f_cp = ((1 - cos_residual) / y.cp_sigma**2).sum(-1)
        f_lca = ((y.lca - lca) ** 2 / (2 * y.lca_sigma**2)).sum(-1)
        f_flux = (x.flatten(1).sum(1) - y.flux) ** 2 / (2 * y.flux_sigma**2)
        return f_cp, f_lca, f_flux

    def neg_log_likelihood(self, x, y):
        """f(x; y) of Eq. 22, one value per image (the sum of neg_log_likelihood_terms)."""
        f_cp, f_lca, f_flux = self.neg_log_likelihood_terms(x, y)
        return f_cp + f_lca + f_flux

    @torch.no_grad()
    def chi2(self, x, y):
        """The paper's data mismatch: reduced chi^2 of closure phases plus that of log closure amplitudes, with ehtim's
        definitions (ehtim.imaging.imager_utils.chisq_cphase / chisq_logcamp). Each is ~1 for a good fit."""
        cp, lca = self.closures(self.visibilities(x))
        chi2_cp = (2 * (1 - torch.cos(y.cp - cp)) / y.cp_sigma**2).mean(-1)
        chi2_lca = ((y.lca - lca) ** 2 / y.lca_sigma**2).mean(-1)
        return chi2_cp + chi2_lca


@torch.no_grad()
def forward(obs, x, chunk=128):
    """Noiseless forward outcome of images x (N, 1, H, W): |V| / total flux, closure phases and log closure amplitudes,
    as numpy arrays (N, ...)."""
    out = {"vis": [], "cp": [], "lca": []}
    for i in range(0, len(x), chunk):
        xi = x[i : i + chunk].float()
        vis = obs.visibilities(xi)
        cp, lca = obs.closures(vis)
        out["vis"].append(vis.abs() / xi.flatten(1).sum(1, keepdim=True))
        out["cp"].append(cp)
        out["lca"].append(lca)
    return {k: torch.cat(v).numpy() for k, v in out.items()}
