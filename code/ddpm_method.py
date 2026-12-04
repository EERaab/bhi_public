"""DDPM as in Ho et al. (2020).

Forward process (VP):  x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps,  with T = 1000 steps and the linear noise
schedule: beta_t linear from beta_start to beta_end (Ho et al.: 1e-4 to 0.02, the defaults; stored in the checkpoint).
The network eps_theta(x_t, t) predicts eps and is trained with the simple loss ||eps - eps_theta(x_t, t)||^2
(Algorithm 1). Sampling is ancestral (Algorithm 2) with sigma_t^2 = beta_t, written via the estimate of x_0,
to which an `activation` (e.g. a clamp) can be applied at every step and a `final` map (e.g. the clamp at 0 Jy) at the
end; see sampling_config.py.

Timesteps are 0-indexed: index i is the paper's t = i + 1.

    diffusion = DDPM(device=device)
    loss = diffusion.loss(model, x0)                          # training
    x = diffusion.sample(model, n, shape, seed)               # sampling (T network evaluations)
    x0_hat = diffusion.denoise(model, x_t, t)                 # E[x_0 | x_t], differentiable in x_t
"""
import torch
import torch.nn.functional as F


def make_betas(T, beta_start=1e-4, beta_end=0.02):
    """beta_t for t = 1..T (index 0..T-1): the linear schedule of Ho et al. 2020."""
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)


class DDPM:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.config = dict(T=T, beta_start=beta_start, beta_end=beta_end, schedule="linear")  # stored in checkpoints
        self.T = T
        betas = make_betas(T, beta_start, beta_end)
        alpha_bar = torch.cumprod(1 - betas, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])  # abar_{t-1}, with abar_0 = 1
        # Mean of q(x_{t-1} | x_t, x_0) = coef_x0 * x_0 + coef_xt * x_t (Ho et al. eq. 7). Computed here in float64:
        # 1 - abar_t is tiny for small t, and dividing by it in float32 loses precision.
        coef_x0 = alpha_bar_prev.sqrt() * betas / (1 - alpha_bar)
        coef_xt = (1 - betas).sqrt() * (1 - alpha_bar_prev) / (1 - alpha_bar)
        self.betas, self.alphas, self.alpha_bar, self.coef_x0, self.coef_xt = (
            v.float().to(device) for v in (betas, 1 - betas, alpha_bar, coef_x0, coef_xt))

    def _alpha_bar(self, t):
        """abar_t shaped (B, 1, 1, 1), to broadcast over images."""
        return self.alpha_bar[t].view(-1, 1, 1, 1)

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        eps = torch.randn_like(x0)
        ab = self._alpha_bar(t)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps  # Algorithm 1: x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps
        return F.mse_loss(model(x_t, t), eps)

    def denoise(self, model, x_t, t):
        """Estimate of x_0 from x_t (Tweedie). t: (B,) integer timesteps."""
        ab = self._alpha_bar(t)
        return (x_t - (1 - ab).sqrt() * model(x_t, t)) / ab.sqrt()

    @torch.no_grad()
    def sample(self, model, n, shape=(1, 256, 256), seed=None, activation=None, final=None):
        """n samples in data space. `model` should be in eval mode (use the EMA copy).
        `seed` fixes all the randomness, so the same seed gives the same samples.
        `activation`: map applied to the estimate of x_0 at every step (e.g. a clamp; sampling_config.make_activation).
        `final`: map applied to the returned sample (e.g. the clamp at 0 Jy; sampling_config.make_final)."""
        device = self.betas.device
        gen = None if seed is None else torch.Generator(device=device).manual_seed(seed)
        x = torch.randn(n, *shape, generator=gen, device=device)
        for i in reversed(range(self.T)):
            x0_raw = self.denoise(model, x, torch.full((n,), i, device=device, dtype=torch.long))  # estimate of x_0
            x0 = x0_raw if activation is None else activation(x0_raw)
            # mean of q(x_{t-1} | x_t, x_0). Without an activation this equals Algorithm 2, line 4.
            x = self.coef_x0[i] * x0 + self.coef_xt[i] * x
            if i > 0:
                x = x + self.betas[i].sqrt() * torch.randn(x.shape, generator=gen, device=device)  # sigma_t^2 = beta_t
        return x if final is None else final(x)
