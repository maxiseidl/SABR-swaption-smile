# Normal SABR (β = 0) for swaption volatility smiles

Python implementation of the SABR stochastic-volatility model with β = 0 ("normal SABR"), as used for EUR swaption smiles quoted in normal (basis-point) volatility. The script calibrates SABR to synthetic smiles for five expiries, prices swaptions with the Bachelier formula, checks Hagan's approximation against a Monte Carlo simulation and plots the resulting volatility surface.

> **Note:** This is a learning project with synthetic data, independent of my work at UniCredit.

## Model

SABR dynamics of the forward swap rate $F$ under the annuity measure:

$$
dF_t = \sigma_t \, dW^1_t, \qquad d\sigma_t = \nu \, \sigma_t \, dW^2_t, \qquad d\langle W^1, W^2 \rangle_t = \rho \, dt, \qquad \sigma_0 = \alpha
$$

- $\alpha$ sets the level of the smile, $\rho$ its skew and $\nu$ (vol of vol) its curvature.
- With $\nu = 0$ the model reduces to the Bachelier (normal) model with a flat smile.

**Implied normal vol** (Hagan et al., 2002, for β = 0):

$$
\zeta = \frac{\nu}{\alpha}(F - K), \qquad
x(\zeta) = \ln\frac{\sqrt{1 - 2\rho\zeta + \zeta^2} + \zeta - \rho}{1 - \rho}, \qquad
\sigma_N(K) = \alpha \, \frac{\zeta}{x(\zeta)} \left[ 1 + \frac{2 - 3\rho^2}{24} \, \nu^2 T \right]
$$

**Pricing** (Bachelier formula, annuity $A$):

$$
\text{Payer} = A \left[ (F - K)\,\Phi(d) + \sigma_N \sqrt{T}\,\varphi(d) \right], \qquad d = \frac{F - K}{\sigma_N \sqrt{T}}
$$

## What the script does

1. **Synthetic market:** SABR vols from given parameters plus 0.5 bp noise; 11 strikes within ±200 bp of the forward (2.5 %); expiries 6M, 1Y, 2Y, 5Y and 10Y.
2. **Calibration:** least-squares fit of $(\alpha, \rho, \nu)$ per expiry in vol space (`scipy.optimize.least_squares` with bounds).
3. **Pricing:** payer and receiver swaptions, 1Y expiry into a 5Y swap.
4. **Validation:** Monte Carlo simulation of the SABR dynamics (100,000 paths, 200 time steps; Euler step for $F$, exact lognormal step for $\sigma$) compared with Hagan's formula.
5. **Plots:** saved to `plots/`.

## Results (synthetic data)

| Expiry | α fit / input (bp) | ρ fit / input | ν fit / input | RMSE (bp) |
|---|---|---|---|---|
| 6M | 85.2 / 85.0 | −0.107 / −0.100 | 0.541 / 0.550 | 0.29 |
| 1Y | 87.7 / 88.0 | −0.104 / −0.120 | 0.456 / 0.450 | 0.34 |
| 2Y | 89.8 / 90.0 | −0.153 / −0.150 | 0.382 / 0.380 | 0.27 |
| 5Y | 87.0 / 87.0 | −0.188 / −0.200 | 0.306 / 0.300 | 0.38 |
| 10Y | 81.0 / 80.0 | −0.283 / −0.250 | 0.223 / 0.240 | 0.43 |

Hagan vs. Monte Carlo (1Y, undiscounted payer in bp, ± = 95 % interval):

| Strike | Hagan | Monte Carlo |
|---|---|---|
| F − 100 bp | 107.27 | 107.64 ± 0.49 |
| ATM | 35.69 | 35.99 ± 0.33 |
| F + 100 bp | 6.16 | 6.29 ± 0.15 |

All three agree within the Monte Carlo error.

## Plots

**Parameter effects:** how α, ρ and ν change the 2Y smile, varying one parameter at a time.

![Parameter effects](plots/1_parameter_effects.png)

**Smile fits:** synthetic quotes and the calibrated SABR smile for each expiry, with the fit error in bp.

![Smile fits](plots/2_smile_fits.png)

**Calibrated parameters:** the calibration recovers the input parameters; at 10Y, ρ and ν deviate together because they partly offset each other.

![Calibrated parameters](plots/3_calibrated_parameters.png)

**Volatility surface:** normal vol across strikes and expiries from the calibrated parameters, linearly interpolated between expiries.

![Volatility surface](plots/4_vol_surface.png)

## Run

```bash
pip install -r requirements.txt
python sabr_demo.py
```

The script prints the three tables, saves the plots to `plots/` and opens them in windows.

## Limitations

- Hagan's formula is an asymptotic approximation: it is less accurate for long expiries and high ν and can imply arbitrage (negative densities) far in the wings.
- Parameters are interpolated linearly between expiries, which causes kinks in the surface.
- β is fixed at 0, and all market data is synthetic.

## Reference

Hagan, P. S., Kumar, D., Lesniewski, A. S. and Woodward, D. E. (2002). *Managing Smile Risk.* Wilmott Magazine, 84–108.
