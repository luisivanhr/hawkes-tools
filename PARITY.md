# Hawkes-Tools API Support

Audit date: 2026-07-05.

[Coarse Hawkes regression](docs/coarse.md) is a discrete-time extension with fixed, shared and edge-specific retention. See `tests/test_hawkes_coarse.py`.

The current package is a standalone pure-Python/NumPy/SciPy/Numba library. It
keeps a broad production API for Hawkes processes, GLM helpers, solvers,
proximal operators, preprocessing, survival analysis, robust models, metrics,
plotting, random helpers, array serialization, and dataset loaders.

The source-backed equivalence ledger reads a frozen manifest of 171 Hawkes
behavior cases without requiring any external compiled Hawkes package. Current
classification is 171 `pass`, 0 `xfail_equivalence_gap`, and 0
`skip_optional_backend`.

| Area | Supported hawkes-tools surface | Notes / exclusions |
| --- | --- | --- |
| Simulations | `SimuPoissonProcess`, `SimuInhomogeneousPoisson`, `SimuHawkes`, `SimuHawkesExpKernels`, `SimuHawkesSumExpKernels`, and `SimuHawkesMulti`. | Common point-process utilities are present: `track_intensity`, `is_intensity_tracked`, `store_compensator_values`, `set_timestamps`, `reset`, `threshold_negative_intensity`, and `SimuHawkes.check_parameters_coherence`. Source-backed stochastic simulation tests preserve statistical and stopping assertions; exact compiled RNG stream parity is not claimed. Fresh constant-baseline `SimuHawkes` runs with zero/exponential/time-function kernels use exact recursive exponential updates plus JIT-backed finite-support time-function windows, avoiding old full-history scans. Public deep import paths such as `hawkes_tools.hawkes.simulation.base` resolve through compatibility aliases. |
| Kernels | `HawkesKernel0`, `HawkesKernelExp`, `HawkesKernelSumExp`, `HawkesKernelPowerLaw`, `HawkesKernelTimeFunc`, and the convenience `HawkesKernel` export. | Value, primitive, norm, support, string, and TeX-style string behavior is covered by compatibility tests. Raw attributes replace some read-only property wrappers from compiled implementations. |
| Models | `ModelHawkesExpKernLogLik`, `ModelHawkesExpKernLeastSq`, `ModelHawkesSumExpKernLogLik`, and `ModelHawkesSumExpKernLeastSq`. | `fit`, `incremental_fit`, `loss`, `grad`, `loss_and_grad`, `hessian`, `hessian_norm`, and `cast_period_length` are available. Deterministic model formulas are the strongest equivalence area. |
| Learners | `HawkesExpKern`, `HawkesSumExpKern`, `HawkesEM`, `HawkesADM4`, `HawkesBasisKernels`, `HawkesConditionalLaw`, `RKHSHawkes`, `HawkesCumulantMatching`, `HawkesCumulantMatchingTf`, `HawkesCumulantMatchingPyT`, and `HawkesSumGaussians`. | Constructors mostly preserve the established parameter names and defaults. Fit/score/kernel accessors, learner plotting helpers, objective methods, cumulant computation, RKHS univariate kernel inversion, RKHS basis recovery/plotting, and PyTorch-backed cumulant solve variants are covered by source-backed tests. `RKHSHawkes` implements the thesis/notebook RKHS pipeline with explicit user-provided bandwidth and exposes the recovered kernel through `TimeFunction`/`HawkesKernelTimeFunc`; optimal-bandwidth selection is intentionally not ported. `HawkesCumulantMatchingTf` is kept only as a legacy class name that delegates to the PyTorch backend; TensorFlow is not a supported production backend. |
| GLM models, learners, and generic simulation helpers | `hawkes_tools.linear_model` exports linear, logistic, Poisson, hinge, quadratic-hinge, and smoothed-hinge models, plus linear/logistic/Poisson learners and simulators. `hawkes_tools.simulation` exports `features_normal_cov_uniform`, `features_normal_cov_toeplitz`, `weights_sparse_exp`, and `weights_sparse_gauss`. | Dense loss/gradient loops are Numba JIT-backed, sparse logistic paths use SciPy CSR algebra, coefficient vectors use the established weights-first/intercept-last convention, and learner/model methods validate fit state, shapes, finite inputs, solver settings, and penalties `none`, `l1`, `l2`, `elasticnet`, `tv`, and `binarsity`. `binarsity` requires explicit `blocks_start` and `blocks_length`. |
| Prox and solvers | `hawkes_tools.prox` and `hawkes_tools.solver` expose pure-Python `Prox*` operators plus `GD`, `AGD`, `BFGS`, `GFB`, `SCPG`, `SGD`, `AdaGrad`, `SVRG`, `SAGA`, and `SDCA` style `set_model(...).set_prox(...).solve(...)` flows. | Solver settings, stochastic option strings, starts, malformed models, and malformed prox inputs fail with explicit validation errors. SVRG and SAGA use sparse stochastic mini-batches and variance-reduced update formulas; compiled asynchronous worker semantics are intentionally out of scope. |
| Plotting | `hawkes_tools.plot` and `hawkes_tools.hawkes.plot` export Hawkes kernels/norms/baselines, basis kernels, point processes, QQ diagnostics, time functions, optimization history, estimated intensity, and generic `stems`. | Optional Bokeh rendering for `stems` is kept behind Bokeh imports; Matplotlib behavior is covered by tests. Full visual pixel parity is not claimed. |
| Datasets | `hawkes_tools.datasets` loads bundled Hawkes Bund, Adult, Covtype, IJCNN, KDD2010 test, Reuters, and Abalone payloads. The large KDD2010 training payload downloads from the `dataset` GitHub release into the local cache, and URL reputation data is handled as a managed external dataset. | Metadata documents source, format, shape, nonzero counts, byte size, SHA-256, URL, and vendored/external status. Tests verify every vendored manifest entry is present and matches its recorded size and checksum, and that release-backed external payloads download through `data_home` with checksum validation. |
| Utility methods | `TimeFunction` is exported from `hawkes_tools` and `hawkes_tools.hawkes`; `BaseEstimator.get_params` and `set_params` are available. | `TimeFunction` covers constants, interpolation modes, border modes, `value`, `dt`, `get_norm`, `primitive`, and `future_bound`. Compiled memory/layout details and exact read-only attribute semantics are intentionally not mirrored. |

Mandatory NumPy/Numba acceleration is part of the standalone runtime contract:
the package requires Numba and dispatches hot loops through JIT helpers.
Python/NumPy reference formulas remain in-tree for equivalence assertions.
Benchmark smoke coverage reports cold, warm, and direct reference timings but
does not enforce wall-clock thresholds:

```powershell
& "C:\Users\luisi\Documents\Programming\Python\.misc314\Scripts\python.exe" benchmarks\benchmark_numba_hot_paths.py
& "C:\Users\luisi\Documents\Programming\Python\.misc314\Scripts\python.exe" -m unittest discover -s tests -p test_benchmark_smoke.py
```

First calls into JIT-backed helpers include compile latency, so benchmark
output separates cold, warm, and direct reference timings. Numba may write
`.nbc` / `.nbi` cache files near `__pycache__`; cache path or permission issues
should be fixed directly rather than by changing numerical assertions. See the
[validation guide](docs/validation.md) for the current test counts and
run `python -m pytest` with the dev extra for the combined suite. Equivalence status
remains 171 pass, 0 xfail, and 0 optional skips.

[Jump-diffusion GMM](docs/gmm.md) adds optional panel estimation and staged
pair fits. Run `python -m pytest tests/gmm` with the dev extra to exercise
these extensions independently of event-time equivalence checks.

## Full Module-Family Ledger

Standalone inventory date: 2026-07-05. This table summarizes the current
package families and documented exclusions. It is intentionally conservative:
compiled backend internals, exact C++ memory layout, exact compiled RNG
bitstreams, and source-tree test/build packages are documented exclusions
rather than production requirements for this standalone library.

| Package family | Current standalone status | Tests / next action |
| --- | --- | --- |
| `hawkes_tools.array` | Ported for standalone dense/sparse float serialization through `hawkes_tools.array.serialize_array` and `hawkes_tools.array.load_array`. The package uses its own NumPy container format rather than C++ interop files. | Covered by `tests.test_array`; use the standalone NumPy container format for hawkes-tools artifacts. |
| `hawkes_tools.base` | Ported for standalone public utility use. `Base`, `BaseEstimator`, `TimeFunction`, estimator parameter plumbing, `History`, event normalization, distance helpers, `actual_kwargs`, and `ThreadPool` exist in `hawkes_tools.base`. | Covered by `tests.test_core`, `tests.test_base`, and Hawkes equivalence tests. C++-aware read-only metaclass enforcement, build-loader OS helpers, compiled exception bridges, and random re-export details are intentional standalone exclusions. |
| `hawkes_tools.base_model` | Ported for the public protocol classes and constants: `Model`, `ModelFirstOrder`, `ModelSecondOrder`, `ModelLabelsFeatures`, `ModelSelfConcordant`, `ModelGeneralizedLinear`, `ModelLipschitz`, and operation/counter names. Deep wrapper modules such as `hawkes_tools.base_model.model_first_order` resolve. | Covered by `tests.test_base_model`; compiled backend objects and dtype-to-C++ dispatch are intentionally not mirrored. |
| `hawkes_tools.datasets` | Ported for bundled dataset loading, release-backed external dataset loading, metadata, checksum metadata, and URL helpers. Ten public payload blobs are vendored; the large KDD2010 training payload is fetched from the `dataset` GitHub release, and URL reputation is managed external with explicit feature-count and day-range validation. | Covered by `tests.test_datasets`; tests verify every vendored manifest entry is present and matches its recorded size and SHA-256, and that the release-backed KDD2010 training payload downloads through an explicit cache root with size and checksum validation. |
| `hawkes_tools.linear_model` | Ported for the top-level standalone public surface. Linear, logistic, Poisson, hinge, quadratic-hinge, and smoothed-hinge models are present, along with linear/logistic/Poisson learners, simulators, and `weights_sparse_gauss`. The standalone GLM learners expose `none`, `l1`, `l2`, `elasticnet`, `tv`, and `binarsity` penalties through pure-Python prox operators, with the intercept excluded from the penalized range. | Covered by `tests.test_linear_model`, `tests.test_hinge_models`, `tests.test_optim`, and gallery tests. Coverage includes source-backed gradient checks, sparse logistic behavior, fit-state and shape validation, malformed coefficient/index validation, explicit solver/penalty constructor errors, TV/binarsity prox wiring, Poisson `loglik`, rounded Poisson predictions, and warm-start coefficient reuse. |
| `hawkes_tools.metrics` | Ported for `support_fdp` and `support_recall`. | Covered by `tests.test_survival_robust_metrics`. |
| `hawkes_tools.plot` | Ported for the public standalone plotting surface: Hawkes kernels/norms/baselines, basis kernels, point processes, QQ diagnostics, time functions, optimization history, estimated intensity, and generic `stems`. | Covered by gallery/public-behavior tests plus `tests.test_plot_stems` and `tests.test_plot_public`, including source-derived point-process interval extraction and global-minimum history plots. Full visual pixel parity is not claimed. |
| `hawkes_tools.preprocessing` | Ported for `FeaturesBinarizer`, `LongitudinalFeaturesProduct`, `LongitudinalFeaturesLagger`, `LongitudinalSamplesFilter`, `safe_array`, `check_censoring_consistency`, and `check_longitudinal_features_consistency`. The longitudinal classes use pure NumPy/SciPy sparse implementations. | Covered by `tests.test_preprocessing`; deeper performance parity with compiled preprocessing kernels is not claimed. |
| `hawkes_tools.prox` | Ported for the public standalone prox operator names: `ProxZero`, `ProxPositive`, `ProxL1`, `ProxL1w`, `ProxL2Sq`, `ProxL2`, `ProxTV`, `ProxNuclear`, `ProxSlope`, `ProxElasticNet`, `ProxMulti`, `ProxEquality`, `ProxBinarsity`, and `ProxGroupL1`. | Covered by `tests.test_optim` and `tests.test_prox_public`, including source-derived formulas for common separable/group operators and explicit validation for ranges, strengths, steps, ratios, weights, nuclear shape, and grouped-block definitions. Exact compiled backend edge cases and TV solver internals are not claimed. |
| `hawkes_tools.random` | Ported for the public standalone distribution helpers: `test_uniform`, `test_gaussian`, `test_exponential`, `test_poisson`, `test_uniform_int`, `test_discrete`, and `test_uniform_threaded`. | Covered by `tests.test_random`; seeded calls are reproducible within hawkes-tools, but exact compiled sample sequences are not claimed. |
| `hawkes_tools.robust` | Ported for `RobustLinearRegression`, `ModelLinRegWithIntercepts`, `ModelHuber`, `ModelModifiedHuber`, `ModelEpsilonInsensitive`, `ModelAbsoluteRegression`, `std_iqr`, and `std_mad`. The loss models use pure NumPy/SciPy dense and CSR algebra with the established weights-first/intercept-last convention. | Covered by `tests.test_survival_robust_metrics` and `tests.test_robust_models`, with source-derived formula, finite-difference, sparse parity, Lipschitz, and validation checks. Compiled backend objects and serialization internals are intentionally not mirrored. |
| `hawkes_tools.simulation` | Ported for the top-level public helper surface: `features_normal_cov_uniform`, `features_normal_cov_toeplitz`, `weights_sparse_exp`, and `weights_sparse_gauss`. GLM simulators remain under `hawkes_tools.linear_model`. | Covered by `tests.test_simulation_helpers`; deeper compiled simulation internals are not part of the public helper surface. |
| `hawkes_tools.solver` | Ported for the public standalone solver names: `GD`, `AGD`, `BFGS`, `SCPG`, `SGD`, `SVRG`, `SAGA`, `SDCA`, `GFB`, `AdaGrad`, and `History`. Deterministic/stochastic flows run through `set_model(...).set_prox(...).solve(...)` for compatible standalone models, and invalid options/starts are rejected early. | Covered by `tests.test_optim` and `tests.test_solver_public`, including source-derived stochastic option validation (`rand_type`, `variance_reduction`, `step_type`), numeric solver-setting validation, malformed model/start validation, and negative seed handling. Gallery stochastic-solver examples remain part of the final notebook gate. |
| `hawkes_tools.survival` | Ported for the standalone public survival/SCCS surface. `CoxRegression`, `ModelCoxRegPartialLik`, `ModelSCCS`, `SimuCoxReg`, `SimuCoxRegWithCutPoints`, `SimuSCCS`, `ConvSCCS`, `BatchConvSCCS`, `StreamConvSCCS`, `CustomEffects`, `kaplan_meier`, and `nelson_aalen` exist. | Covered by `tests.test_survival_robust_metrics`; Cox and SCCS optimization use the standalone Python backend, so exact compiled optimizer coefficient snapshots, old parallel multi-solve behavior, and C++ internal layout parity are intentional standalone exclusions. |
| Hawkes deep import paths | Top-level Hawkes API is strong; public paths under `simulation`, `simulation.base`, `simulation.hawkes_kernels`, `model`, and `inference` resolve through compatibility aliases. | Covered by `tests.test_hawkes_public_behavior`; compiled `build` modules and source-tree `tests` packages are intentionally not mirrored. |
