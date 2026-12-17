
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.stats import norm

BP = 1e-4  # one basis point

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 13,
    "axes.labelsize": 13,
    "axes.titlelocation": "left",
    "legend.fontsize": 12,
    "legend.frameon": False,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

FOCAL = "#1F4E79"   # model / calibrated values
GREY = "#7F7F7F"    # market quotes / comparison values


# ---------------------------------------------------------------------------
# 1. Model: Hagan's implied normal vol for SABR with beta = 0
# ---------------------------------------------------------------------------
def sabr_normal_vol(F, K, T, alpha, rho, nu):
    """Implied normal (Bachelier) vol of SABR with beta = 0, Hagan et al. (2002)."""
    K = np.asarray(K, dtype=float)
    zeta = nu / alpha * (F - K)
    x = np.log((np.sqrt(1 - 2 * rho * zeta + zeta**2) + zeta - rho) / (1 - rho))
    # zeta / x(zeta) -> 1 at the money (K = F): avoid 0 / 0 there
    atm = np.abs(zeta) < 1e-10
    ratio = np.where(atm, 1.0, zeta / np.where(atm, 1.0, x))
    return alpha * ratio * (1 + (2 - 3 * rho**2) / 24 * nu**2 * T)


# ---------------------------------------------------------------------------
# 2. Pricing: Bachelier formula for swaptions
# ---------------------------------------------------------------------------
def bachelier_price(F, K, T, vol, annuity=1.0, payer=True):
    """Swaption price in the normal model: annuity * E[(F_T - K)^+] for a payer."""
    s = vol * np.sqrt(T)
    d = (F - K) / s
    if payer:
        return annuity * ((F - K) * norm.cdf(d) + s * norm.pdf(d))
    return annuity * ((K - F) * norm.cdf(-d) + s * norm.pdf(d))


# ---------------------------------------------------------------------------
# 3. Calibration: least squares on the smile of one expiry (beta = 0 fixed)
# ---------------------------------------------------------------------------
def calibrate_smile(F, strikes, T, market_vols):
    """Fit (alpha, rho, nu); returns the parameters and the fit error (RMSE) in bp."""
    def residuals(p):
        alpha, rho, nu = p
        return (sabr_normal_vol(F, strikes, T, alpha, rho, nu) - market_vols) / BP

    alpha0 = np.interp(F, strikes, market_vols)          # ATM vol as starting value
    result = least_squares(residuals, x0=[alpha0, 0.0, 0.3],
                           bounds=([1e-6, -0.999, 1e-4], [1.0, 0.999, 5.0]))
    rmse_bp = np.sqrt(np.mean(result.fun**2))
    return result.x, rmse_bp


def synthetic_market(F, strikes, true_params, noise_bp=0.5, seed=0):
    """Market quotes = SABR vols from known parameters plus noise (in bp)."""
    rng = np.random.default_rng(seed)
    return {T: sabr_normal_vol(F, strikes, T, *p) + rng.normal(0, noise_bp * BP, len(strikes))
            for T, p in true_params.items()}


# ---------------------------------------------------------------------------
# 4. Validation: Monte Carlo simulation of the SABR dynamics
# ---------------------------------------------------------------------------
def monte_carlo_payer(F, strikes, T, alpha, rho, nu, n_paths=100_000, n_steps=200, seed=1):
    """E[(F_T - K)^+] under SABR (beta = 0): Euler step for F, exact step for sigma."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    f = np.full(n_paths, F)
    sigma = np.full(n_paths, alpha)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n_paths)  # correlated
        f += sigma * np.sqrt(dt) * z1
        sigma *= np.exp(nu * np.sqrt(dt) * z2 - 0.5 * nu**2 * dt)
    payoff = np.maximum(f[:, None] - np.asarray(strikes)[None, :], 0.0)
    return payoff.mean(axis=0), payoff.std(axis=0) / np.sqrt(n_paths)


# ---------------------------------------------------------------------------
# 5. Plots
# ---------------------------------------------------------------------------
def expiry_label(T):
    return f"{int(round(T * 12))}M" if T < 1 else f"{T:g}Y"


def plot_parameter_effects(F, T, base):
    """One panel per parameter: vary it, keep the other two at their base values."""
    alpha, rho, nu = base
    offsets = np.linspace(-200, 200, 201)
    K = F + offsets * BP
    panels = [
        (r"$\alpha$ sets the level", [0.7 * alpha, alpha, 1.3 * alpha],
         lambda v: (v, rho, nu), lambda v: rf"$\alpha$ = {v / BP:.0f} bp"),
        (r"$\rho$ tilts the smile", [-0.6, rho, 0.4],
         lambda v: (alpha, v, nu), lambda v: rf"$\rho$ = {v:+.1f}"),
        (r"$\nu$ bends the wings", [0.1, nu, 0.8],
         lambda v: (alpha, rho, v), lambda v: rf"$\nu$ = {v:.1f}"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, (title, values, args, label) in zip(axes, panels):
        for v, style in zip(values, [":", "-", "--"]):
            is_base = style == "-"
            vols = sabr_normal_vol(F, K, T, *args(v)) / BP
            ax.plot(offsets, vols, style, color=FOCAL if is_base else GREY,
                    lw=2.2 if is_base else 1.6)
            ax.text(offsets[-1] + 10, vols[-1], label(v), va="center", fontsize=12,
                    color=FOCAL if is_base else "#6B6B6B")
        ax.set_title(title)
        ax.set_xlabel("strike − forward (bp)")
        ax.set_xticks([-200, -100, 0, 100, 200])
        ax.set_xlim(-210, 330)
    axes[0].set_ylabel(f"normal vol (bp), {expiry_label(T)} expiry")
    fig.tight_layout()
    return fig


def plot_smile_fits(F, strikes, market, fitted, rmse):
    """Market quotes vs. calibrated SABR smile, one panel per expiry."""
    offsets = (strikes - F) / BP
    fine = np.linspace(offsets[0], offsets[-1], 200)
    fig, axes = plt.subplots(1, len(market), figsize=(14, 4.6), sharey=True)
    for ax, T in zip(axes, market):
        ax.plot(offsets, market[T] / BP, "o", color=GREY, ms=6, label="market (synthetic)")
        ax.plot(fine, sabr_normal_vol(F, F + fine * BP, T, *fitted[T]) / BP,
                color=FOCAL, lw=2.2, label="SABR fit")
        ax.set_title(f"{expiry_label(T)}: RMSE {rmse[T]:.1f} bp")
        ax.set_xlabel("strike − forward (bp)")
        ax.set_xticks([-200, 0, 200])
        ax.margins(x=0.06)
    axes[0].set_ylabel("normal vol (bp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1.0))
    fig.suptitle(f"SABR matches the smile at every expiry (RMSE ≤ {max(rmse.values()):.1f} bp)",
                 x=0.01, ha="left", fontsize=13)
    fig.text(0.01, 0.01, f"Synthetic quotes: {len(strikes)} strikes per expiry, 0.5 bp noise.",
             fontsize=12, color="#6B6B6B")
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    return fig


def plot_parameters(expiries, fitted, true_params):
    """Calibrated vs. input parameters per expiry: does the calibration recover them?"""
    names = [r"$\alpha$ (bp)", r"$\rho$", r"$\nu$"]
    scale = [1 / BP, 1.0, 1.0]
    true = np.array([true_params[T] for T in expiries])
    fit = np.array([fitted[T] for T in expiries])
    recovered = (np.all(np.abs(fit[:, 0] / true[:, 0] - 1) < 0.03)
                 and np.all(np.abs(fit[:, 1] - true[:, 1]) < 0.1)
                 and np.all(np.abs(fit[:, 2] / true[:, 2] - 1) < 0.15))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for i, ax in enumerate(axes):
        ax.plot(expiries, true[:, i] * scale[i], "o--", color=GREY, mfc="white", ms=7,
                label="input")
        ax.plot(expiries, fit[:, i] * scale[i], "o-", color=FOCAL, ms=6, lw=2,
                label="calibrated")
        ax.set_xscale("log")
        ax.set_xticks(expiries)
        ax.set_xticklabels([expiry_label(T) for T in expiries])
        ax.minorticks_off()
        ax.set_xlabel("expiry")
        ax.set_ylabel(names[i])
        ax.margins(0.08)
    axes[0].legend()
    title = ("Calibration recovers the input parameters" if recovered
             else "Calibrated vs. input parameters")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    return fig


def plot_surface(F, expiries, fitted):
    """Implied normal-vol surface; parameters interpolated linearly in expiry."""
    offsets = np.linspace(-200, 200, 81)
    T_grid = np.linspace(min(expiries), max(expiries), 60)
    params = np.array([fitted[T] for T in expiries])
    alpha, rho, nu = (np.interp(T_grid, expiries, params[:, i]) for i in range(3))
    vols = np.array([sabr_normal_vol(F, F + offsets * BP, T, a, r, n)
                     for T, a, r, n in zip(T_grid, alpha, rho, nu)]) / BP
    X, Y = np.meshgrid(offsets, T_grid)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, vols, cmap="viridis", linewidth=0, antialiased=True)
    ax.set_xlabel("strike − forward (bp)", labelpad=12)
    ax.set_ylabel("expiry (years)", labelpad=12)
    ax.set_zlabel("normal vol (bp)", labelpad=12)
    ax.set_xticks([-200, -100, 0, 100, 200])
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.view_init(elev=30, azim=-40)   # drag with the mouse to rotate
    ax.set_title("Normal-vol surface from the calibrated SABR parameters")
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    F = 0.025                                            # forward swap rate 2.5 %
    offsets_bp = np.array([-200, -150, -100, -50, -25, 0, 25, 50, 100, 150, 200])
    strikes = F + offsets_bp * BP
    true_params = {                                      # illustrative (alpha, rho, nu)
        0.5: (0.0085, -0.10, 0.55),
        1.0: (0.0088, -0.12, 0.45),
        2.0: (0.0090, -0.15, 0.38),
        5.0: (0.0087, -0.20, 0.30),
        10.0: (0.0080, -0.25, 0.24),
    }
    expiries = list(true_params)
    market = synthetic_market(F, strikes, true_params)

    # Calibration per expiry
    fitted, rmse = {}, {}
    print("Calibration (beta = 0 fixed)")
    print(f"{'expiry':>6} | {'alpha (bp)':>16} | {'rho':>14} | {'nu':>12} | RMSE (bp)")
    print(f"{'':>6} | {'fit / input':>16} | {'fit / input':>14} | {'fit / input':>12} |")
    for T in expiries:
        fitted[T], rmse[T] = calibrate_smile(F, strikes, T, market[T])
        (a, r, n), (a0, r0, n0) = fitted[T], true_params[T]
        print(f"{expiry_label(T):>6} | {a / BP:7.1f} / {a0 / BP:6.1f} | {r:+6.3f} / {r0:+6.3f} "
              f"| {n:5.3f} / {n0:5.3f} | {rmse[T]:.2f}")

    # Pricing example: 1Y expiry into a 5Y swap (annuity of a 5Y swap about 4.6)
    T, annuity = 1.0, 4.6
    print(f"\nSwaption prices, {expiry_label(T)} expiry, annuity {annuity} (in bp of notional)")
    for off in [-100, 0, 100]:
        K = F + off * BP
        vol = sabr_normal_vol(F, K, T, *fitted[T])
        payer = bachelier_price(F, K, T, vol, annuity, payer=True)
        receiver = bachelier_price(F, K, T, vol, annuity, payer=False)
        print(f"  K = F {off:+4d} bp: vol {vol / BP:5.1f} bp | payer {payer / BP:6.1f} "
              f"| receiver {receiver / BP:6.1f}")

    # Validation: Hagan's formula vs. Monte Carlo (1Y, input parameters)
    K_check = F + np.array([-100, 0, 100]) * BP
    mc, se = monte_carlo_payer(F, K_check, T, *true_params[T])
    hagan = bachelier_price(F, K_check, T, sabr_normal_vol(F, K_check, T, *true_params[T]))
    print(f"\nHagan vs. Monte Carlo, {expiry_label(T)}, undiscounted payer (bp)")
    for K, h, m, s in zip(K_check, hagan, mc, se):
        print(f"  K = F {(K - F) / BP:+4.0f} bp: Hagan {h / BP:6.2f} | "
              f"MC {m / BP:6.2f} ± {1.96 * s / BP:.2f} (95 %)")

    return [plot_parameter_effects(F, 2.0, true_params[2.0]),
            plot_smile_fits(F, strikes, market, fitted, rmse),
            plot_parameters(expiries, fitted, true_params),
            plot_surface(F, expiries, fitted)]


if __name__ == "__main__":
    figures = main()

    # Also save the plots as PNG files, so they can be opened as tabs in VS Code
    out_dir = Path(__file__).resolve().parent / "plots"
    out_dir.mkdir(exist_ok=True)
    names = ["1_parameter_effects", "2_smile_fits", "3_calibrated_parameters", "4_vol_surface"]
    for fig, name in zip(figures, names):
        fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    print(f"\nPlots saved in {out_dir}")

    try:
        plt.show()      # interactive windows; the script ends when they are closed
    except KeyboardInterrupt:
        pass            # Ctrl+C ends the script without a traceback
