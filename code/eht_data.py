"""Download and preprocess EHT data for the closure-quantity likelihood (fwd_model.py).

Run once, in an environment with ehtim (`pip install ehtim`), NOT the training environment:
    python eht_data.py
writes two files to .data/eht/ (plain numpy, so fwd_model.py and the HPC never need ehtim):
    m87_2017_096.npz     real data: EHT 2017 M87, day 096 (official release github.com/eventhorizontelescope/2019-D01-01)
    synthetic_sgra.npz   the (u, v) coverage and noise levels of the paper's synthetic observation (Sgr A*, 9 stations;
                         Sun & Bouman 2021), used to simulate data for our own truth images

Everything follows Wu et al. 2024, "Principled Probabilistic Imaging using Diffusion Models as Plug-and-Play Priors"
(PnP-DM), github.com/zihuiwu/PnP-DM-public:
  - real data: `process_obs` in pnpdm/tasks/blackhole_imaging_realM87/blackhole_imaging_realM87.py and the helpers in
    ehtim_utils.py next to it, which follow the EHT imaging pipeline (github.com/eventhorizontelescope/2019-D01-02,
    eht-imaging_pipeline.py; EHT Collaboration 2019, Paper IV, ApJL 875 L4);
  - synthetic data: `process_obs` in pnpdm/tasks/blackhole_imaging.py (no preprocessing) and pnpdm/data/blackhole/.

Notation (PnP-DM, Appendix B):
    V_{a,b}^t                 visibility of telescopes a, b at time t (Eq. 21)      -> vis, vis_u, vis_v
    std of eta_{a,b} (Eq. 21) noise level of each visibility, per real/imag part     -> vis_sigma
    y^cph_{t,c}, sigma_cph    closure phases (radians)                              -> cp, cp_sigma
    y^logcamp_{t,d}, sigma    log closure amplitudes                                -> lca, lca_sigma
    y^flux                    total flux (Jy): median amplitude on the ALMA-APEX baseline (`flux_stations`) -> flux
Every closure quantity is formed from rows of the visibility table:
    closure phase c:   angle(V_1 V_2 V_3),                   V_k = vis[cp_index[c, k]], conjugated where cp_conj[c, k]
    log closure amp d: log|V_1| + log|V_2| - log|V_3| - log|V_4|,  V_k = vis[lca_index[d, k]]
This is the leg order ehtim uses to build the paper's A_cp and A_camp matrices.
"""
import os
import urllib.request

import numpy as np

import ehtim as eh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # same as data.ROOT (not imported: needs torch)
EHT_DIR = os.path.join(ROOT, ".data", "eht")
RAW_DIR = os.path.join(EHT_DIR, "raw")

M87_URL = "https://raw.githubusercontent.com/eventhorizontelescope/2019-D01-01/master/uvfits/"
M87_FILES = ["SR1_M87_2017_096_lo_hops_netcal_StokesI.uvfits", "SR1_M87_2017_096_hi_hops_netcal_StokesI.uvfits"]
SYN_URL = "https://raw.githubusercontent.com/zihuiwu/PnP-DM-public/master/pnpdm/data/blackhole/"
SYN_FILES = ["obs.uvfits", "gt.fits"]  # observation and the truth image it was made from

# Settings of the paper's process_obs (real M87 data).
ZBL = 0.6                       # total compact flux density (Jy)
UV_ZBLCUT = 0.1e9               # uv distance below which a baseline counts as a "zero baseline" (intra-site)
SYS_NOISE = 0.03                # fractional systematic noise
CAL_NPIX, CAL_FOV = 64, 128 * eh.RADPERUAS   # grid of the Gaussian used to calibrate the LMT (their imaging grid)


def download(url, names):
    os.makedirs(RAW_DIR, exist_ok=True)
    for name in names:
        path = os.path.join(RAW_DIR, name)
        if not os.path.exists(path):
            print(f"Downloading {name}")
            urllib.request.urlretrieve(url + name, path)
    return [os.path.join(RAW_DIR, name) for name in names]


# ----------------------------------------------------------------------------------------------------
# Real-data preprocessing, copied from the paper's code (process_obs and ehtim_utils.py)
# ----------------------------------------------------------------------------------------------------
# The functions in this section (down to the next section header) are adapted from PnP-DM,
# github.com/zihuiwu/PnP-DM-public, distributed under the MIT license:
#
# MIT License
#
# Copyright (c) 2024
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

def load_scan_averaged(path):
    obs = eh.obsdata.load_uvfits(path, remove_nan=False)
    obs.add_scans()
    return obs.avg_coherent(0.0, scan_avg=True)


def combine_obs(obs1, obs2):
    """Both bands in one table. The small time offset keeps closures from mixing the two bands."""
    obs2.data["time"] += 0.00001
    obs = obs1.copy()
    obs.data = np.concatenate([obs1.data, obs2.data])
    return obs


def rescale_zerobaseline(obs, totflux, orig_totflux, uv_max):
    """Rescale the short (intra-site) baselines so that they see `totflux` instead of `orig_totflux`: the difference
    is attributed to extended emission that the long baselines do not see."""
    multiplier = totflux / orig_totflux
    for j in range(len(obs.data)):
        if (obs.data["u"][j] ** 2 + obs.data["v"][j] ** 2) ** 0.5 >= uv_max:
            continue
        for field in ["vis", "qvis", "uvis", "vvis", "sigma", "qsigma", "usigma", "vsigma"]:
            obs.data[field][j] *= multiplier


def preprocess_obs(obs_orig):
    """Paper's preprocess_obs: zero-baseline flux rescaling, drop unused stations, order stations by SNR."""
    obs = obs_orig.copy()
    zbl_tot = np.median(obs.unpack_bl("AA", "AP", "amp")["amp"])  # total flux seen by the ALMA-APEX zero baseline
    allsites = set(obs.unpack(["t1"])["t1"]) | set(obs.unpack(["t2"])["t2"])
    obs.tarr = obs.tarr[[o in allsites for o in obs.tarr["site"]]]
    obs = eh.obsdata.Obsdata(obs.ra, obs.dec, obs.rf, obs.bw, obs.data, obs.tarr, source=obs.source, mjd=obs.mjd,
                             ampcal=obs.ampcal, phasecal=obs.phasecal)
    if ZBL != zbl_tot:
        rescale_zerobaseline(obs, ZBL, zbl_tot, UV_ZBLCUT)
    obs.reorder_tarr_snr()  # gives the minimal set of closure quantities with the highest SNR
    return obs


def precalibrate_obs(obs_orig):
    """Paper's precalibrate_obs: systematic noise, then calibrate the LMT amplitudes against a 0.6 Jy, 60 µas Gaussian
    on the short LMT-SMT baseline. One change: ttype='direct' (exact Fourier sum) instead of 'nfft', which needs an
    extra C library; the result is the same up to rounding."""
    obs = obs_orig.add_fractional_noise(SYS_NOISE)
    obs_lmt = obs.flag_uvdist(uv_max=2e9)  # only the short baselines (LMT-SMT)
    gauss = eh.image.make_square(obs, CAL_NPIX, CAL_FOV).add_gauss(0.6, (60.0 * eh.RADPERUAS, 60.0 * eh.RADPERUAS, 0, 0, 0))
    caltab = eh.selfcal(obs_lmt, gauss, sites=["LM"], gain_tol=1.0, method="both", ttype="direct", caltable=True)
    return caltab.applycal(obs, interp="nearest", extrapolate=True)


def load_m87():
    lo, hi = (load_scan_averaged(p) for p in download(M87_URL, M87_FILES))
    return precalibrate_obs(preprocess_obs(combine_obs(lo, hi)))


def load_synthetic():
    """The paper's synthetic observation, as loaded by their code (no preprocessing), and its truth image."""
    obs_path, gt_path = download(SYN_URL, SYN_FILES)
    return eh.obsdata.load_uvfits(obs_path), eh.image.load_fits(gt_path)


# ----------------------------------------------------------------------------------------------------
# Closure quantities as index tables into the visibility table
# ----------------------------------------------------------------------------------------------------
# Stations (t1..t4 of ehtim's closure tables) of leg k = 1, 2, ... of a closure, in ehtim's leg order (u1, v1), (u2, v2), ...
#   closure phase:       V_12 V_23 V_31
#   log closure amp:     log|V_12| + log|V_34| - log|V_14| - log|V_23|
LEG_STATIONS = {3: ((1, 2), (2, 3), (3, 1)), 4: ((1, 2), (3, 4), (1, 4), (2, 3))}


def leg_indices(obs, table, n_legs):
    """For every closure in `table` and each of its legs: the row of obs.data with that leg's time and stations, and
    whether the row is the reversed baseline (stations b, a), where V_ab = conj(V_ba).
    Matched by station names, not by (u, v): co-located stations (ALMA and APEX in the paper's synthetic array) have
    identical (u, v) to any third station. Every leg's (u, v) is checked against its row's."""
    d = obs.data
    rows = {(t, a, b): i for i, (t, a, b) in enumerate(zip(d["time"], d["t1"], d["t2"]))}
    index = np.zeros((len(table), n_legs), dtype=np.int64)
    conj = np.zeros((len(table), n_legs), dtype=bool)
    for c, row in enumerate(table):
        for k, (i, j) in enumerate(LEG_STATIONS[n_legs]):
            t, a, b = row["time"], row[f"t{i}"], row[f"t{j}"]
            conj[c, k] = (t, a, b) not in rows
            index[c, k] = rows[(t, b, a)] if conj[c, k] else rows[(t, a, b)]  # KeyError: a leg is not in the data
            sign = -1 if conj[c, k] else 1
            leg_uv, row_uv = (row[f"u{k + 1}"], row[f"v{k + 1}"]), (sign * d["u"][index[c, k]], sign * d["v"][index[c, k]])
            if not np.allclose(leg_uv, row_uv, rtol=0, atol=1.0):  # 1 wavelength
                raise ValueError(f"closure {c}, leg {k + 1} ({a}-{b}): (u, v) {leg_uv} differs from its row's {row_uv}")
    return index, conj


def save(obs, path, flux_stations, **extra):
    """Closure quantities (minimal sets, as the paper) and everything fwd_model.py needs, as plain numpy."""
    obs.add_cphase(count="min")
    obs.add_logcamp(count="min")
    flux = np.median(obs.unpack_bl(*flux_stations, "amp")["amp"])  # paper's estimate_flux
    cp_index, cp_conj = leg_indices(obs, obs.cphase, 3)
    lca_index, _ = leg_indices(obs, obs.logcamp, 4)  # amplitudes: the direction of a leg does not matter
    d = obs.data
    np.savez(
        path,
        vis=d["vis"], vis_sigma=d["sigma"], vis_u=d["u"], vis_v=d["v"],
        vis_time=d["time"], vis_t1=d["t1"].astype(str), vis_t2=d["t2"].astype(str),
        cp=obs.cphase["cphase"] * eh.DEGREE, cp_sigma=obs.cphase["sigmacp"] * eh.DEGREE,  # degrees -> radians
        cp_index=cp_index, cp_conj=cp_conj,
        lca=obs.logcamp["camp"], lca_sigma=obs.logcamp["sigmaca"], lca_index=lca_index,
        flux=flux, flux_stations=np.array(flux_stations), ra=obs.ra, dec=obs.dec, rf=obs.rf, **extra,
    )
    print(f"Wrote {path}: {len(d)} visibilities, {len(cp_index)} closure phases, {len(lca_index)} log closure "
          f"amplitudes, flux {flux:.3f} Jy")


def save_fig8_truth(gt, imsize=64):
    """The ground truth of the paper's synthetic observation (its Figure 8) for dps.py --paper_synthetic:
    the image in Jy per pixel as stored (128 x 128), its field of view, and the paper's flux multiplier
    m = round(1 / brightest pixel) of the image regridded to imsize x imsize (as their process_obs, imsize 64)."""
    path = os.path.join(EHT_DIR, "fig8_truth.npz")
    multiplier = round(1 / gt.regrid_image(gt.fovx(), imsize).imvec.max())
    np.savez(path, image=np.asarray(gt.imvec, dtype=np.float64).reshape(gt.ydim, gt.xdim), fov_muas=gt.fovx() / eh.RADPERUAS,
             total_flux=gt.total_flux(), multiplier=multiplier)
    print(f"Wrote {path}: {gt.xdim} x {gt.ydim} px, field of view {gt.fovx() / eh.RADPERUAS:.2f} µas, "
          f"{gt.total_flux():.4f} Jy, multiplier {multiplier}")


def main():
    save(load_m87(), os.path.join(EHT_DIR, "m87_2017_096.npz"), ("AA", "AP"))
    obs, gt = load_synthetic()
    # ref_flux: total flux of the truth the paper's synthetic noise levels belong to (for keeping its signal-to-noise)
    save(obs, os.path.join(EHT_DIR, "synthetic_sgra.npz"), ("ALMA", "APEX"), ref_flux=gt.total_flux())
    save_fig8_truth(gt)


if __name__ == "__main__":
    main()
