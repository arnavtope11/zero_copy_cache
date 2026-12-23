# Zero Copy Cache

Zero Copy Cache (ZCC) manages pinned, NIC-registered memory segments for Cornflakes by decoupling hotset ranking from asynchronous background pinning and unpinning. It supports fixed-budget policies (`mfu`, `timestamplru`, `linkedlistlru`, `ondemandlru`, and `noalg`) as well as an optional, algorithm-independent **adaptive pinning control loop** (disabled by default).

## Adaptive Pinning Control Loop

The following sections describe the design of the adaptive pinning controller. To read about the system in more detail, you can read the report [here](https://github.com/arnavtope11/zcc-graph-scripts/blob/main/report/main.pdf).

### 1. Objective and scope

The adaptive controller adjusts ZCC's pinning budget online to trade pinned memory for zero-copy coverage. Its control signal is the server-side zero-copy reference hit rate measured over completed intervals; client-side latency is used as an evaluation metric rather than a controller input.

Cornflakes can represent a logical value or response as one or more datapath buffers/subobjects depending on the loader and protocol, and the controller measures each eligible buffer reference that reaches ZCC. In the CDN loader specifically, each logical trace object is split into subobjects of at most 8 KB and requests are sent one subobject at a time.

Adaptive mode is **disabled by default**. Existing fixed-budget behavior, command-line cache-algorithm selection, and `mfu`, LRU, and other cache policies remain unchanged when it is off.

### 2. Separation of responsibilities

The adaptive architecture enforces a strict three-way boundary:

- **Cache algorithm (ranking):** decides *which* segments are ranked highest. Policy-specific state (such as MFU counts, aging, or LRU history) stays inside the selected policy.
- **Adaptive controller (budget):** decides *how many* segments the algorithm may return via a generic segment limit. It contains no MFU- or LRU-specific logic and does not reset or replace the policy during normal probing.
- **ZCC reconciliation path (registration safety):** `update_pinned_list()` remains the sole path that pins and unpins segments. The controller never directly manipulates NIC registration or calls pin/unpin operations.

### 3. Metrics and measurement intervals

For each interval, only references that enter `record_access_and_get_io_info_if_pinned()` are counted:

- `eligible_count`: eligible nonempty buffer/subobject references examined by ZCC;
- `zero_copy_hit_count`: references for which ZCC returns usable zero-copy metadata;
- `copied_count`: eligible references that fall back to copying;
- fallback reason counters: `zero_copy_miss_count` (unpinned segment), `lock_contention_count`, `pinning_transition_count`, and `unmanaged_count`;
- actual reconciled pinned segment count and bytes.

The controller computes:

```text
hit_rate = zero_copy_hits / eligible
pinned_fraction = actual_pinned_bytes / total_pinnable_dataset_bytes
```

Direct copies below Cornflakes' copying threshold never enter the ZCC lookup path and are excluded from the denominator. For the CDN workload, full subobjects share the same 8 KB payload size (only an object's final subobject can be shorter), so unweighted reference hit rate is sufficient; workloads with substantially variable buffer sizes can later extend this interface with byte-weighted metrics.

An interval is valid only after the preceding target change has been reconciled, a fresh measurement window has been collected (the first pass after a target action establishes a clean warm-up baseline), and `eligible_count` meets `min_samples`.

### 4. Budget probe algorithm

Implemented as a pure state machine in `src/adaptive_controller.rs`, the controller runs a widening pendulum search around an accepted baseline budget `B` (in whole ZCC segments) with current probe size `delta`. The configured baseline threshold `T0` (`baseline_hit_rate_threshold`) applies to the initial probe size `delta_0`; the controller maintains a current aggregate threshold that scales proportionally with `delta`:

```text
threshold(delta) = baseline_hit_rate_threshold * (delta / delta_0)
```

Each probe cycle proceeds as follows:

1. **Try the preferred direction first.** The initial preference is downward (starting from the configured maximum budget to shed unnecessary pinned memory), so probe `B - delta`.
2. **Accept downward probe** if hit-rate loss is at most `threshold(delta)`. Commit the new budget, reset `delta`, the current threshold, and `probe_interval` to their baseline values, retain downward preference, and start the next settled wait.
3. **Fallback on rejection.** Roll back to `B` and, if within bounds, probe the opposite direction (`B + delta`).
4. **Accept upward probe** if hit-rate gain is at least `threshold(delta)`. Commit the new budget, reset `delta`, the current threshold, and `probe_interval` to their baseline values, switch preference to upward, and start the next settled wait.
5. **Local plateau.** If the opposite fallback is also rejected, roll back to `B`.
6. **Symmetric behavior.** Upward-preferred cycles follow the same rule in reverse. An accepted probe always sets the preferred direction for the next cycle (no immediate reverse verification probe, avoiding extra pin/unpin churn). If the preferred direction is blocked by a budget boundary, the opposite direction is tried; if it succeeds, it becomes the new preference.
7. **Plateau backoff and wraparound.** When both directions fail (or the opposite direction is unavailable at a boundary), hold `B` and grow the probe size and delay up to their configured caps:

```text
delta_next = min(2 * delta, max_probe_size)
threshold_next = threshold(delta) * (delta_next / delta)
probe_interval_next = min(2 * probe_interval, max_probe_interval)
```

   If `max_probe_size` truncates doubling, the threshold scales by the actual capped-size ratio. Startup validation ensures the maximum possible effective threshold stays within `[0, 1]`. If a complete two-sided cycle still fails at `max_probe_size`, `delta` and the current threshold wrap back to their initial values while keeping the longer backoff interval so intermediate budgets can be revisited without excessive churn.

**Stability gating and rollback baseline refresh.** Before launching a probe from the settled or backoff state, the controller compares the latest interval hit rate against the stored baseline using the *fixed* `baseline_hit_rate_threshold` (never the scaled threshold). If the absolute change exceeds that band, the baseline is refreshed and probing is deferred by one interval. After a rejected probe is rolled back, the first valid restored-budget interval is compared against the pre-probe baseline *only* when an opposite-direction candidate remains; the baseline is refreshed either way, and the opposite probe is deferred until a subsequent stable interval. Completed two-sided failures (or boundary-blocked fallbacks) enter backoff directly.

Budgets are always clamped to `[min_budget_segments, max_budget_segments]`.

### 5. Steady state, backoff, and workload changes

A plateau is local to the current probe size and does not guarantee a global optimum; cache rankings can be imperfect and MFU counts can become stale after a workload shift. During backoff, the controller holds `B` and waits for the longer probe interval without repeatedly pinning and unpinning memory, while the selected cache policy continues reconciling its ranking on its normal `zcc_sleep_duration` schedule.

The adaptive probe interval is deliberately separate from `zcc_sleep_duration`, so exponential probe backoff never slows MFU/LRU adaptation.

For an independently confirmed workload shift, `AdaptiveController::reset_after_workload_change()` keeps the current budget `B`, restores the initial probe size, baseline threshold, initial probe interval, and downward preference, and requires a fresh baseline interval before probing again. It does not reset MFU or LRU state.

### 6. Runtime integration in ZCC

The controller integrates into `ZeroCopyCache` (`src/data_structures.rs`) with a small generic interface:

- **Mutable budget:** `CacheBuilder` exposes `limit()` and `set_limit()` for every policy. `ZeroCopyCache` exposes validated `target_segments()`, `set_target_segments()`, `max_target_segments()`, `total_segment_count()`, `actual_pinned_segments()`, and `actual_pinned_segment_count()`, keeping targets in whole-segment units bounded by `pinning_limit`.
- **Shared state across threads:** Cloning `ZeroCopyCache` for the background thread shares `cache_builder` via `Arc<Mutex<_>>`, so target updates made by the controller are visible to both the request path and reconciliation logic. The controller still waits for reconciliation before evaluating a target.
- **Lock-free cumulative stats:** `COPY_STATS` uses lock-free cumulative atomics compiled independently of the `statscollection` feature and exposed via `snapshot_copy_stats()` and `CopyStatsSnapshot::delta_since()`. Consumers keep independent previous snapshots rather than resetting shared counters. Detailed outcome collection is controlled by the explicit `collect_stats` argument (resolved by Cornflakes as `zcc_adaptive || cfg!(feature = "statscollection")`). When per-pass pinned-memory sampling is enabled without detailed stats, `eligible_count` remains enabled as a request-activity marker.
- **Background thread loop:** Enabled via `ZeroCopyCache::enable_adaptive_controller()`, `pin_and_unpin_thread()` runs on each `zcc_sleep_duration` iteration:
  1. `update_pinned_list()` (sole registration/unregistration path),
  2. optional flushed per-pass pinned-memory CSV sampler (`record_pinned_memory_stats`),
  3. timer-gated `run_adaptive_controller()` (with one warm-up pass after enablement or any probe/rollback action).
- **Policy scope:** Adaptive control supports normal background-reconciled cache algorithms. `NoAlg` and pin-on-demand mode remain outside this integration.

### 7. Configuration and evaluation

Adaptive settings are separate from existing cache-algorithm options and disabled by default:

- adaptive mode enabled/disabled (`zcc_adaptive`);
- minimum and maximum budgets in segments (`min_budget_segments`, `max_budget_segments`; Cornflakes derives the maximum from `zcc_pinning_limit / zcc_segment_size`);
- initial and maximum probe sizes in segments (`initial_probe_size`, `max_probe_size`);
- initial and maximum probe intervals (`initial_probe_interval`, `max_probe_interval`);
- baseline hit-rate threshold for the initial probe size (`baseline_hit_rate_threshold`, scaled proportionally with probe size);
- minimum eligible references per interval (`min_samples`).

Existing `zcc_alg`, `zcc_segment_size`, `zcc_pinning_limit`, and `zcc_sleep_duration` options remain unchanged. Experiments compare adaptive mode against static-budget sweeps using the same policy and trace, tracking hit rate, actual pinned memory, accepted/rejected probes, pin/unpin churn, fallback reasons, and client-side tail latency (as well as workload phase-change behavior).

## Tests

The controller state machine includes 13 deterministic unit tests in `src/adaptive_controller.rs`:

```bash
cargo test --lib adaptive_controller
```
