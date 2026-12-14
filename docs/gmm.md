# Choosing moments for Hawkes jump-diffusion GMM

Install from the repository root with `python -m pip install -e ".[gmm]"`.
The optional extra supplies pandas and threadpoolctl. For tests install
`".[dev]"`. Run the [three-asset tutorial](../examples/jump_gmm.ipynb)
or the [paired observation methods](../examples/gmm_pair_methods.ipynb).

## A first joint fit

```python
from hawkes_tools.gmm import HawkesGMM, MomentSet, simulate_panel

returns, info = simulate_panel(
    decay=[25, 25, 45], background=4, sigma=[.085, .10, .09],
    excitation=[[8, 1, 2], [6, 8, 2], [1, 4, 8]],
    mark_rates=[34, 31, 30], prob_negative=[.85, .80, .75],
    seed=17, n_steps=60000, dt=1/52, kappa=8, xi=2, leverage=[-.25, -.4, -.2])

menu = MomentSet(squares=(1, 2, 5, (2, 8)), return_square=(1, 2, 5))
print(menu.names(n_assets=3))

fit = HawkesGMM(
    menu, volatility="stochastic", dt=1/52, threshold=.04,
    marks=([34, 31, 30], [.85, .80, .75]),
    shared={"decay": ["a", "a", "b"], "background": True, "self_excitation": True},
).fit(returns[:50000])

print(fit.converged_, fit.rank_, len(fit.free_parameters_))
for issue in fit.fit_issues_:
    print(issue)
print(fit.moment_table())
print(fit.adjacency_)  # receiving rows, triggering columns
print(-fit.score(returns[50000:]))  # smaller is better for this fixed specification
```

Supply a chronological matrix of finite, synchronized decimal log returns.
DataFrame labels must be unique. Rows represent equally spaced intervals of
length `dt`. The estimator preserves column order. Missing values are rejected.
Do the alignment and choose the estimation fold before calling fit. The joint
engine works with two or more assets. It has no dependency on market data,
exchange calendars or the separate jump-diffusion package.

## Choose a menu

`HawkesGMM("daily")` and `HawkesGMM(MomentSet.preset("daily"))` select the
same conditions. A preset chooses the menu only. The default for constant
volatility is sparse. The stochastic default is daily_sv. Every preset
contains the two means, two variances, one covariance and four marginal
tails for a pair. Counts generalize with the number of assets.

| Preset | Squared-return windows | Earlier return against later squares | Pair count |
| --- | --- | --- | ---: |
| compact | Lags 1 through 4 | None | 25 |
| sparse | 1, 5, 10, 15, 20 | None | 29 |
| daily | 1, 5, 10 | None | 21 |
| daily_sv | 1, 5, 10 | 1, 5, 10 | 33 |
| day_parts | (1,2), (2,5), (4,10), (5,20), (5,35), (5,50) | Same windows | 57 |

For the alternating day/night design use `dt=1/504, period=2` with
`"day_parts"`. This centers each lag input within its phase. Marginal
moments retain the pooled means. The caller supplies correctly ordered
intervals. For irregular exchange times the exact calendar and overlap
geometry are outside the regular-grid estimator.

```python
menu = MomentSet(
    contemporaneous=("mean", "variance", "covariance", "fourth"),
    squares=(1, 5, (2, 8)),
    linear=(1,),
    return_square=(1, 5),
    square_return=(2,),
    pairs=((0, 1), (1, 0)),
)
print(menu.names())
reduced = menu.without("linear[1->0,width=1,lag=1]")
model = HawkesGMM(reduced, weights={"fourth": .5, "mean[0]": 2.})
```

- Names use zero-based positions in `fit.assets_`. For lagged conditions the
  arrow goes from the **earlier** to the **later** observation. The same
  direction has reversed indices in the excitation matrix.
- `squares`, `linear`, `return_square`, `square_return` use powers (2,2),
  (1,1), (1,2), (2,1) respectively. An integer gives a unit-width lag.
  A pair (w,k) sums each powered sequence over w bins and separates the
  starts by k bins. Require k ≥ w ≥ 1. Setting a family to `()` omits it.
  Use ordered sequences such as `squares=(5,)` for a single lag,
  `squares=((2, 5),)` for a single window and `pairs=((0, 1),)` for a
  single direction. Select individual exclusions after calling `names()`.
- Raw powers enter lagged covariances. The third and fourth marginal
  moments are centered. A sample of T rows contributes
  T − max(k+w−1) common rows. For disjoint windows, exact theory sums
  single-bin lag covariances with multiplicity w−|offset|.
- `target="exact"` uses the polynomial generator for finite return
  intervals. `"leading"` substitutes leading jump terms in the two
  marginal tail orders. `"variation"` is the bivariate interval-variation
  design with leading tails and only squares and return_square lag families.
  Observed sums of squares proxy quadratic variation in that design.

## Parameter restrictions and units

With excitation B, background b and decay a, event j increases intensity
i by B[i,j]. Between events intensity i reverts to b[i] at rate a[i].
The integrated kernel mass is A[i,j] = B[i,j]/a[i]. The solver rescales
a nonnegative matrix so the spectral radius of A stays below one.
The stationary rate solves (I−A)m = b. The log return combines drift,
correlated Brownian increments and independent signed exponential marks.

| Setting | Meaning |
| --- | --- |
| `shared=("decay", "background")` | One decay and one background across the panel, the default |
| `shared=()` | Separate receiver decays and backgrounds |
| `shared={"decay": [0, 0, 1], "sigma": True}` | Pool the first two decays and all diffusion scales. Unlisted families are free |
| `shared=("self_excitation", "cross_excitation")` | One jump size on the diagonal and one off it, in intensity units |

The poolable families are `decay`, `background`, `drift`, `sigma`,
`self_excitation`, `cross_excitation` and, with stochastic volatility,
`leverage`. Give one nonmissing, hashable label per asset in column order.
For cross-excitation, give n(n−1) labels in row-major order excluding the
diagonal. Equal excitation jumps can have different integrated masses
when their decays differ.

With `volatility="stochastic"`, all assets load on the same mean-one
factor satisfying dU = κ(1−U)dt + ξ√U dB. The variance of asset i is
σᵢ²U. The estimator enforces ξ² ≤ 2κ and a valid joint Brownian correlation
matrix. κ and ξ describe the one common factor. `"constant"` fixes ξ at
zero and omits those coordinates from optimization. Simulation uses exact
marked branching conditional on a finite burn and Euler substeps for U.

## Calibration and diagnostics

1. With `marks=None`, estimate one rate per asset from mean absolute
   threshold exceedances. Set `excess=True` to subtract the threshold.
   Negative sign probabilities use the third and fourth central moments.
   Out-of-range estimates raise an error. Supply `marks=(rates, probabilities)`
   to use fixed values. Diffusion starts use jointly truncated returns.
2. Optimize the jump parameters with diffusion fixed, then all free groups
   with diagonal weights. The default final pass uses a Bartlett HAC matrix.
   `weighting="diagonal"` stops after the diagonal step. `"identity"` uses
   an unscaled final step. `bandwidth` sets the HAC lag limit and
   `eigen_floor` regularizes small eigenvalues of the scaled covariance.
   Positive `weights` scale the corresponding residuals by their square root
   before whitening. Exact names override family weights.
3. `n_starts` and `random_state` control restarts. `max_nfev` applies per
   stage. The lowest final criterion wins. Check `stages_`, `best_start_`,
   `converged_`, `near_bounds_`, `singular_values_` and `rank_`. The rank
   threshold is the larger of 1e−10 and 1e−6 times the largest singular value.
   A fit can return a nonconverged candidate. The objective is the quadratic
   form of `residuals_` with `weight_matrix_`. The residual table uses raw units.

Read `fit_issues_` before interpreting parameters. The tuple reports a
failed final stage, a deficient numerical rank, or coordinates within 1e−4
of a bound. For example, a fitted `variance_cv` close to 1 means the CIR
constraint ξ² ≤ 2κ is nearly binding. The tuple also flags two structural
problems with custom menus. Include every contemporaneous covariance to
estimate all Brownian correlations. For stochastic `target="variation"`,
include a `return_square` condition with an earlier return in each free
leverage group. Squared variation alone carries no leverage information.

The solver requires at least as many conditions as free coordinates.
Neither this count nor an empty `fit_issues_` establishes identification.
Weak jumps, collinear lags, short samples and a near-constant variance
factor can make individual parameters difficult to recover. The degree-four
latent basis and numerical Jacobian grow quickly, so begin with a small
panel. Select moments and settings inside training. Score a later segment
with the same columns, the same units and fixed training weights. Different
menus change the loss.

## Earlier estimators

The staged pair routines were ported from
`hawkes-jump-diffusion` revision `fdde603`.
They retain their original support, mark conventions and optimization schedules.
Use them when matching a previous run. The configurable estimator above uses
its own common-support selection and constrained optimizer.

| Entry point in `hawkes_tools.gmm` | Use |
| --- | --- |
| `one_sided.fit(returns, upward_asset="A", downward_asset="B")` | Buccioli–Kokholm paired opposite jump signs, 20 raw conditions |
| `two_asset.fit(returns, asset_1="A", asset_2="B")` | Three-stage constant volatility with the 29-condition sparse default |
| `two_asset.fit_close_returns(returns, asset_1="A", asset_2="B", volatility="stochastic")` | Shared-variance pair on daily closes. Constant is also supported |
| `two_asset.fit_open_close(opens, closes, asset_1="A", asset_2="B", alignment="asset_1_later", conditions=((1, 1), (2, 5)))` | Paired day parts, also supports stochastic volatility |

Use unique sorted DatetimeIndex rows. In the last method also choose
`"asset_2_later"` or `"synchronous"` as appropriate. The theoretical
variation and shared factor conventions follow Aït-Sahalia, Cacho-Diaz
and Laeven (2015), *Modeling financial contagion using mutually exciting
jump processes*, Appendix B. Specific menus and optimizer budgets are
implementation choices.
