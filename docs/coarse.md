# Coarse Hawkes regression

Use [the worked example](../examples/coarse_hawkes.ipynb) when observations are
counts per bin or event flags. For event timestamps use the continuous-time learners.

```python
import numpy as np
from hawkes_tools.hawkes import HawkesCoarse

counts = np.random.default_rng(9).poisson(0.2, (300, 3))
fit = HawkesCoarse(history=20, decay="shared").fit(counts[:240])
expected = fit.predict(counts)[240:]
excess = fit.relative_excess(counts)[240:]
```

For each target session the mean equals its own nonnegative background plus
the following contribution from each source. Sum the source's counts across
sessions in each of the previous H bins, weight those totals by
`q**k / sum(q**j for j in range(H))` for k from 0 (most recent) to H−1,
multiply by the edge weight and divide by the number of receiving sessions.
The likelihood is Poisson with identity link. For binary flags this is a
quasi-likelihood and fitted means can exceed one.

- `decay=0.8` fixes retention, `"shared"` profiles one retention over all
  receivers, including a search inside the first and last grid intervals
  when an endpoint is a local minimum. The `"per_edge"` option starts from
  the shared fit and uses multiple local searches with an extra check for
  inactive edges.
- `adjacency_[receiver, source]` is total kernel mass. Transpose for
  source-by-receiver heatmaps. `kernel_` adds a lag axis. `retention_` is
  a matrix even for the shared fit. `half_life_` uses bins, with zero for
  lag one only, infinity for a flat kernel and NaN for unidentified decays.
- An edge with no source counts at positive-weight lags in the training
  rows receives zero mass. For `decay=0`, only the first lag counts.
- `baseline_`, `stationary_intensity_` and `n_observations_` index node and
  session. The reference is the average fitted training mean on eligible
  rows. Relative excess equals forecast divided by reference minus one.
  Stability of a generative branching process is not imposed.

For labeled DataFrames, provide unique nodes and increasing, unique bins.
Use matching indices and columns for openings and closings, or for counts
and their anchors and masks. A mask with one value per bin only needs the
matching index. Predictions on a labeled frame use the training node order.
Unlabeled arrays are positional.

## Two sessions per day

```python
from hawkes_tools.hawkes import session_events

flags, daily_scale = session_events(opens, closes, sigma=2, window=252)
anchors = np.indices(flags.shape)[0]
anchors[:, :, 1] -= 1
model = HawkesCoarse().fit(flags, anchors=anchors, mask=train_mask)
forecasts = model.predict(flags, anchors=anchors)
```

Supply positive aligned (date, node) prices. Day means open to close.
Night means previous close to open. Both use the square root of the mean
sum of squared night and day log returns over the preceding 252 rows. An
event strictly exceeds the threshold in absolute value. The example assumes
synchronous schedules. For different calendars build flags separately per
venue and reindex onto a common grid. Set anchors to −1 for closures,
the current bin for daytime and the previous **trading** date's bin for
overnight. Check that every included source bin was finished before the
target session began. Calendar construction remains with the caller.

A NaN count is unknown. Forecasts are unavailable until H complete source
bins precede the anchor. A known closure contributes zero. A training mask
selects targets and leaves observable history intact. Pass a chronological
prefix or include only sessions fully inside the training period. Replay
includes newly observed counts as time advances. It provides rolling
one-step forecasts, with in-sample values before calibration ends.
