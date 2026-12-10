//! Algorithm-independent adaptive pinning-budget controller.
//!
//! The controller deliberately does not know how segments are ranked.  It
//! only proposes a target number of segments and waits for the existing ZCC
//! reconciliation path to apply that target before evaluating the next
//! interval.

use crate::data_structures::CopyStatsSnapshot;
use color_eyre::eyre::{ensure, Result};
use std::time::{Duration, Instant};

/// Configuration for the adaptive budget search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveControllerConfig {
    pub min_budget_segments: usize,
    pub max_budget_segments: usize,
    pub initial_probe_size: usize,
    pub max_probe_size: usize,
    pub initial_probe_interval: Duration,
    pub max_probe_interval: Duration,
    /// Baseline hit-rate deadband for the initial probe size. The controller
    /// scales its current aggregate criterion with the current probe size.
    pub baseline_hit_rate_threshold: f64,
    pub min_samples: usize,
}

impl AdaptiveControllerConfig {
    fn validate(&self, initial_budget_segments: usize) -> Result<()> {
        ensure!(
            self.min_budget_segments <= self.max_budget_segments,
            "Minimum budget cannot exceed maximum budget"
        );
        ensure!(
            (self.min_budget_segments..=self.max_budget_segments)
                .contains(&initial_budget_segments),
            "Initial budget must be within the configured budget bounds"
        );
        ensure!(
            self.initial_probe_size > 0,
            "Initial probe size must be nonzero"
        );
        ensure!(
            self.initial_probe_size <= self.max_probe_size,
            "Initial probe size cannot exceed maximum probe size"
        );
        ensure!(
            !self.initial_probe_interval.is_zero(),
            "Initial probe interval must be nonzero"
        );
        ensure!(
            self.initial_probe_interval <= self.max_probe_interval,
            "Initial probe interval cannot exceed maximum probe interval"
        );
        ensure!(
            self.baseline_hit_rate_threshold.is_finite()
                && (0.0..=1.0).contains(&self.baseline_hit_rate_threshold),
            "Baseline hit-rate threshold must be a finite fraction in [0, 1]"
        );
        let max_probe_distance = self.max_probe_size.min(
            self.max_budget_segments
                .saturating_sub(self.min_budget_segments),
        );
        let maximum_effective_threshold = self.baseline_hit_rate_threshold
            * max_probe_distance as f64
            / self.initial_probe_size as f64;
        ensure!(
            maximum_effective_threshold <= 1.0,
            "Baseline hit-rate threshold scales above 1.0 at the maximum probe distance"
        );
        ensure!(self.min_samples > 0, "Minimum sample count must be nonzero");
        Ok(())
    }
}

/// The direction of a budget probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeDirection {
    Up,
    Down,
}

impl ProbeDirection {
    fn opposite(self) -> Self {
        match self {
            Self::Up => Self::Down,
            Self::Down => Self::Up,
        }
    }
}

/// Action emitted by the controller.  The caller applies the target through
/// `ZeroCopyCache::set_target_segments`; the controller never pins memory
/// itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControllerAction {
    Wait,
    Probe {
        direction: ProbeDirection,
        target_segments: usize,
    },
    Rollback {
        target_segments: usize,
    },
}

/// Observable controller phase, useful for logging and deterministic tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControllerState {
    NeedBaseline,
    Settled,
    AwaitingUpwardProbe,
    RollingBackUpwardProbe,
    AwaitingDownwardProbe,
    RollingBackDownwardProbe,
    Backoff,
}

/// One completed measurement/reconciliation observation.
///
/// `stats` must be an interval delta, not a cumulative counter snapshot.
/// `reconciliation_complete` must describe the target requested by the last
/// controller action.  The actual count is recorded for observability; it is
/// intentionally not assumed to equal the target because a policy may have
/// fewer eligible segments than its budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControllerObservation {
    pub now: Instant,
    pub stats: CopyStatsSnapshot,
    pub actual_pinned_segments: usize,
    pub reconciliation_complete: bool,
}

impl ControllerObservation {
    pub fn new(
        now: Instant,
        stats: CopyStatsSnapshot,
        actual_pinned_segments: usize,
        reconciliation_complete: bool,
    ) -> Self {
        Self {
            now,
            stats,
            actual_pinned_segments,
            reconciliation_complete,
        }
    }
}

/// Pure adaptive pinning-budget state machine.
#[derive(Debug, Clone)]
pub struct AdaptiveController {
    config: AdaptiveControllerConfig,
    state: ControllerState,
    /// Direction to try first in the next probe cycle. The controller starts
    /// by reducing memory and follows the direction of the most recent
    /// accepted probe thereafter.
    preferred_direction: ProbeDirection,
    /// Direction selected at the start of the current two-sided cycle. This
    /// distinguishes the first probe from its opposite-direction fallback.
    first_probe_direction: Option<ProbeDirection>,
    baseline_budget_segments: usize,
    baseline_hit_rate: Option<f64>,
    probe_target_segments: Option<usize>,
    probe_size: usize,
    current_hit_rate_threshold: f64,
    probe_interval: Duration,
    next_probe_at: Option<Instant>,
    last_actual_pinned_segments: usize,
}

impl AdaptiveController {
    pub fn new(config: AdaptiveControllerConfig, initial_budget_segments: usize) -> Result<Self> {
        config.validate(initial_budget_segments)?;
        Ok(Self {
            config,
            state: ControllerState::NeedBaseline,
            preferred_direction: ProbeDirection::Down,
            first_probe_direction: None,
            baseline_budget_segments: initial_budget_segments,
            baseline_hit_rate: None,
            probe_target_segments: None,
            probe_size: config.initial_probe_size,
            current_hit_rate_threshold: config.baseline_hit_rate_threshold,
            probe_interval: config.initial_probe_interval,
            next_probe_at: None,
            last_actual_pinned_segments: 0,
        })
    }

    pub fn config(&self) -> AdaptiveControllerConfig {
        self.config
    }

    pub fn state(&self) -> ControllerState {
        self.state
    }

    pub fn baseline_budget_segments(&self) -> usize {
        self.baseline_budget_segments
    }

    pub fn baseline_hit_rate(&self) -> Option<f64> {
        self.baseline_hit_rate
    }

    pub fn probe_size(&self) -> usize {
        self.probe_size
    }

    /// Current aggregate hit-rate criterion, including plateau scaling.
    pub fn current_hit_rate_threshold(&self) -> f64 {
        self.current_hit_rate_threshold
    }

    pub fn probe_interval(&self) -> Duration {
        self.probe_interval
    }

    pub fn next_probe_at(&self) -> Option<Instant> {
        self.next_probe_at
    }

    pub fn last_actual_pinned_segments(&self) -> usize {
        self.last_actual_pinned_segments
    }

    pub fn preferred_direction(&self) -> ProbeDirection {
        self.preferred_direction
    }

    /// Reset probing after an independently confirmed workload change.  The
    /// current accepted budget is retained, while a fresh baseline interval is
    /// required before another probe is scheduled.
    pub fn reset_after_workload_change(&mut self) {
        self.state = ControllerState::NeedBaseline;
        self.preferred_direction = ProbeDirection::Down;
        self.first_probe_direction = None;
        self.baseline_hit_rate = None;
        self.probe_target_segments = None;
        self.probe_size = self.config.initial_probe_size;
        self.current_hit_rate_threshold = self.config.baseline_hit_rate_threshold;
        self.probe_interval = self.config.initial_probe_interval;
        self.next_probe_at = None;
    }

    /// Consume one observation and return the next target-budget action.
    pub fn step(&mut self, observation: ControllerObservation) -> ControllerAction {
        self.last_actual_pinned_segments = observation.actual_pinned_segments;

        match self.state {
            ControllerState::NeedBaseline => self.consume_initial_baseline(observation),
            ControllerState::Settled => self.consume_settled(observation),
            ControllerState::AwaitingUpwardProbe => self.consume_upward_probe(observation),
            ControllerState::RollingBackUpwardProbe => self.consume_upward_rollback(observation),
            ControllerState::AwaitingDownwardProbe => self.consume_downward_probe(observation),
            ControllerState::RollingBackDownwardProbe => {
                self.consume_downward_rollback(observation)
            }
            ControllerState::Backoff => self.consume_backoff(observation),
        }
    }

    fn consume_initial_baseline(&mut self, observation: ControllerObservation) -> ControllerAction {
        let Some(hit_rate) = self.valid_hit_rate(&observation.stats) else {
            return ControllerAction::Wait;
        };
        if !observation.reconciliation_complete {
            return ControllerAction::Wait;
        }

        self.baseline_hit_rate = Some(hit_rate);
        self.state = ControllerState::Settled;
        self.next_probe_at = Some(observation.now + self.probe_interval);
        ControllerAction::Wait
    }

    fn consume_settled(&mut self, observation: ControllerObservation) -> ControllerAction {
        let Some(hit_rate) = self.valid_hit_rate(&observation.stats) else {
            return ControllerAction::Wait;
        };
        if !observation.reconciliation_complete
            || self
                .next_probe_at
                .is_some_and(|next_probe_at| observation.now < next_probe_at)
        {
            return ControllerAction::Wait;
        }

        // Do not probe while the settled hit rate is still moving.
        if self.baseline_hit_rate.is_some_and(|baseline| {
            (hit_rate - baseline).abs() > self.config.baseline_hit_rate_threshold
        }) {
            self.baseline_hit_rate = Some(hit_rate);
            self.next_probe_at = Some(observation.now + self.probe_interval);
            return ControllerAction::Wait;
        }

        // Use the latest stable interval as the baseline for the next probe.
        // This lets the controller follow a gradual workload change without
        // resetting the selected cache algorithm.
        self.baseline_hit_rate = Some(hit_rate);
        self.start_next_probe(observation.now)
    }

    fn consume_upward_probe(&mut self, observation: ControllerObservation) -> ControllerAction {
        let Some(hit_rate) = self.valid_hit_rate(&observation.stats) else {
            return ControllerAction::Wait;
        };
        if !observation.reconciliation_complete {
            return ControllerAction::Wait;
        }

        let baseline_hit_rate = self
            .baseline_hit_rate
            .expect("upward probe requires a baseline hit rate");
        let target_segments = self
            .probe_target_segments
            .expect("upward probe requires a target budget");
        if hit_rate - baseline_hit_rate >= self.current_hit_rate_threshold {
            self.baseline_budget_segments = target_segments;
            self.baseline_hit_rate = Some(hit_rate);
            self.probe_target_segments = None;
            self.preferred_direction = ProbeDirection::Up;
            self.reset_probe_after_acceptance(observation.now);
            ControllerAction::Wait
        } else {
            self.state = ControllerState::RollingBackUpwardProbe;
            ControllerAction::Rollback {
                target_segments: self.baseline_budget_segments,
            }
        }
    }

    fn consume_upward_rollback(&mut self, observation: ControllerObservation) -> ControllerAction {
        if !observation.reconciliation_complete {
            return ControllerAction::Wait;
        }
        let Some(hit_rate) = self.valid_hit_rate(&observation.stats) else {
            return ControllerAction::Wait;
        };
        if self.first_probe_direction == Some(ProbeDirection::Up) {
            if let Some(target_segments) = self.downward_target() {
                // This is the first failed probe in the cycle. Compare the
                // restored-budget interval with the pre-probe baseline before
                // launching the opposite-direction candidate.
                let unstable = self.baseline_hit_rate.is_some_and(|baseline| {
                    (hit_rate - baseline).abs() > self.config.baseline_hit_rate_threshold
                });
                self.baseline_hit_rate = Some(hit_rate);
                if unstable {
                    return ControllerAction::Wait;
                }
                self.probe_target_segments = Some(target_segments);
                self.state = ControllerState::AwaitingDownwardProbe;
                return ControllerAction::Probe {
                    direction: ProbeDirection::Down,
                    target_segments,
                };
            }
        }

        // Both directions have already been tested, or the opposite
        // direction is unavailable at a boundary. Refresh the baseline and
        // let Backoff perform the next stability check before probing again.
        self.baseline_hit_rate = Some(hit_rate);
        self.enter_plateau(observation.now);
        ControllerAction::Wait
    }

    fn consume_downward_probe(&mut self, observation: ControllerObservation) -> ControllerAction {
        let Some(hit_rate) = self.valid_hit_rate(&observation.stats) else {
            return ControllerAction::Wait;
        };
        if !observation.reconciliation_complete {
            return ControllerAction::Wait;
        }

        let baseline_hit_rate = self
            .baseline_hit_rate
            .expect("downward probe requires a baseline hit rate");
        let target_segments = self
            .probe_target_segments
            .expect("downward probe requires a target budget");
        let hit_rate_loss = baseline_hit_rate - hit_rate;
        if hit_rate_loss <= self.current_hit_rate_threshold {
            self.baseline_budget_segments = target_segments;
            self.baseline_hit_rate = Some(hit_rate);
            self.probe_target_segments = None;
            self.preferred_direction = ProbeDirection::Down;
            self.reset_probe_after_acceptance(observation.now);
            ControllerAction::Wait
        } else {
            self.state = ControllerState::RollingBackDownwardProbe;
            ControllerAction::Rollback {
                target_segments: self.baseline_budget_segments,
            }
        }
    }

    fn consume_downward_rollback(
        &mut self,
        observation: ControllerObservation,
    ) -> ControllerAction {
        if !observation.reconciliation_complete {
            return ControllerAction::Wait;
        }
        let Some(hit_rate) = self.valid_hit_rate(&observation.stats) else {
            return ControllerAction::Wait;
        };
        if self.first_probe_direction == Some(ProbeDirection::Down) {
            if let Some(target_segments) = self.upward_target() {
                // This is the first failed probe in the cycle. Compare the
                // restored-budget interval with the pre-probe baseline before
                // launching the opposite-direction candidate.
                let unstable = self.baseline_hit_rate.is_some_and(|baseline| {
                    (hit_rate - baseline).abs() > self.config.baseline_hit_rate_threshold
                });
                self.baseline_hit_rate = Some(hit_rate);
                if unstable {
                    return ControllerAction::Wait;
                }
                self.probe_target_segments = Some(target_segments);
                self.state = ControllerState::AwaitingUpwardProbe;
                return ControllerAction::Probe {
                    direction: ProbeDirection::Up,
                    target_segments,
                };
            }
        }

        // Both directions have already been tested, or the opposite
        // direction is unavailable at a boundary. Refresh the baseline and
        // let Backoff perform the next stability check before probing again.
        self.baseline_hit_rate = Some(hit_rate);
        self.enter_plateau(observation.now);
        ControllerAction::Wait
    }

    fn consume_backoff(&mut self, observation: ControllerObservation) -> ControllerAction {
        let Some(hit_rate) = self.valid_hit_rate(&observation.stats) else {
            return ControllerAction::Wait;
        };
        if !observation.reconciliation_complete
            || self
                .next_probe_at
                .is_some_and(|next_probe_at| observation.now < next_probe_at)
        {
            return ControllerAction::Wait;
        }

        if self.baseline_hit_rate.is_some_and(|baseline| {
            (hit_rate - baseline).abs() > self.config.baseline_hit_rate_threshold
        }) {
            self.baseline_hit_rate = Some(hit_rate);
            self.next_probe_at = Some(observation.now + self.probe_interval);
            return ControllerAction::Wait;
        }

        self.baseline_hit_rate = Some(hit_rate);
        self.start_next_probe(observation.now)
    }

    fn valid_hit_rate(&self, stats: &CopyStatsSnapshot) -> Option<f64> {
        if stats.eligible_count == 0 || stats.eligible_count < self.config.min_samples {
            return None;
        }
        Some(stats.zero_copy_hit_count as f64 / stats.eligible_count as f64)
    }

    fn start_next_probe(&mut self, now: Instant) -> ControllerAction {
        self.first_probe_direction = None;
        for direction in [
            self.preferred_direction,
            self.preferred_direction.opposite(),
        ] {
            let target_segments = match direction {
                ProbeDirection::Up => self.upward_target(),
                ProbeDirection::Down => self.downward_target(),
            };
            if let Some(target_segments) = target_segments {
                self.first_probe_direction = Some(direction);
                self.probe_target_segments = Some(target_segments);
                self.state = match direction {
                    ProbeDirection::Up => ControllerState::AwaitingUpwardProbe,
                    ProbeDirection::Down => ControllerState::AwaitingDownwardProbe,
                };
                return ControllerAction::Probe {
                    direction,
                    target_segments,
                };
            }
        }
        self.enter_plateau(now);
        ControllerAction::Wait
    }

    fn upward_target(&self) -> Option<usize> {
        self.baseline_budget_segments
            .checked_add(self.probe_size)
            .filter(|target| *target <= self.config.max_budget_segments)
    }

    fn downward_target(&self) -> Option<usize> {
        self.baseline_budget_segments
            .checked_sub(self.probe_size)
            .filter(|target| *target >= self.config.min_budget_segments)
    }

    fn reset_probe_after_acceptance(&mut self, now: Instant) {
        self.probe_size = self.config.initial_probe_size;
        self.current_hit_rate_threshold = self.config.baseline_hit_rate_threshold;
        self.probe_interval = self.config.initial_probe_interval;
        self.state = ControllerState::Settled;
        self.next_probe_at = Some(now + self.probe_interval);
    }

    fn enter_plateau(&mut self, now: Instant) {
        self.probe_target_segments = None;
        if self.probe_size >= self.config.max_probe_size {
            // A failed maximum-scale cycle should not trap the search at the
            // coarsest probe forever. Return to the initial scale so a later
            // cycle can revisit smaller intermediate budget changes.
            self.probe_size = self.config.initial_probe_size;
            self.current_hit_rate_threshold = self.config.baseline_hit_rate_threshold;
        } else {
            let next_probe_size = self
                .probe_size
                .saturating_mul(2)
                .min(self.config.max_probe_size);
            if next_probe_size > self.probe_size {
                self.current_hit_rate_threshold = self.current_hit_rate_threshold
                    * next_probe_size as f64
                    / self.probe_size as f64;
                self.probe_size = next_probe_size;
            }
        }
        self.probe_interval = self
            .probe_interval
            .checked_mul(2)
            .unwrap_or(self.config.max_probe_interval)
            .min(self.config.max_probe_interval);
        self.state = ControllerState::Backoff;
        self.next_probe_at = Some(now + self.probe_interval);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> AdaptiveControllerConfig {
        AdaptiveControllerConfig {
            min_budget_segments: 1,
            max_budget_segments: 10,
            initial_probe_size: 2,
            max_probe_size: 8,
            initial_probe_interval: Duration::from_secs(1),
            max_probe_interval: Duration::from_secs(8),
            baseline_hit_rate_threshold: 0.05,
            min_samples: 10,
        }
    }

    fn observation(
        now: Instant,
        hits: usize,
        actual_pinned_segments: usize,
        reconciliation_complete: bool,
    ) -> ControllerObservation {
        ControllerObservation::new(
            now,
            CopyStatsSnapshot {
                eligible_count: 100,
                zero_copy_hit_count: hits,
                ..CopyStatsSnapshot::default()
            },
            actual_pinned_segments,
            reconciliation_complete,
        )
    }

    #[test]
    fn starts_downward_and_accepts_downward_probe() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 8).unwrap();

        assert_eq!(
            controller.step(observation(base, 80, 8, true)),
            ControllerAction::Wait
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(1), 80, 8, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 6,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 79, 6, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_budget_segments(), 6);
        assert_eq!(controller.preferred_direction(), ProbeDirection::Down);
        assert_eq!(controller.probe_size(), 2);
        assert_eq!(controller.probe_interval(), Duration::from_secs(1));
        assert_eq!(controller.state(), ControllerState::Settled);
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(3), 79, 6, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 4,
            }
        );
    }

    #[test]
    fn settled_waits_for_a_stable_hit_rate_before_probing() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 8).unwrap();

        assert_eq!(
            controller.step(observation(base, 50, 8, true)),
            ControllerAction::Wait
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(1), 70, 8, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_hit_rate(), Some(0.70));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 80, 8, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_hit_rate(), Some(0.80));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(3), 82, 8, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 6,
            }
        );
    }

    #[test]
    fn uses_upward_probe_when_downward_boundary_is_unavailable() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 1).unwrap();

        controller.step(observation(base, 50, 1, true));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(1), 50, 1, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 3,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 60, 3, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.preferred_direction(), ProbeDirection::Up);
    }

    #[test]
    fn failed_downward_probe_rolls_back_then_tests_upward_probe() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 8).unwrap();
        controller.step(observation(base, 80, 8, true));
        assert!(matches!(
            controller.step(observation(base + Duration::from_secs(1), 80, 8, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 6
            }
        ));

        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 60, 6, true)),
            ControllerAction::Rollback { target_segments: 8 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(3), 79, 8, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 10,
            }
        );
        assert_eq!(controller.baseline_hit_rate(), Some(0.79));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(4), 90, 10, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.preferred_direction(), ProbeDirection::Up);
    }

    #[test]
    fn rollback_refreshes_baseline_before_opposite_probe_when_unstable() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 8).unwrap();
        controller.step(observation(base, 80, 8, true));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(1), 80, 8, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 6,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 60, 6, true)),
            ControllerAction::Rollback { target_segments: 8 }
        );

        // The restored interval is far from the pre-probe baseline. Refresh
        // the baseline, but do not start the upward fallback yet.
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(3), 60, 8, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_hit_rate(), Some(0.60));
        assert_eq!(
            controller.state(),
            ControllerState::RollingBackDownwardProbe
        );

        // Once the refreshed baseline is stable, the opposite probe can be
        // evaluated against the restored budget.
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(4), 61, 8, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 10,
            }
        );
    }

    #[test]
    fn failed_upward_probe_rolls_back_then_accepts_downward_probe() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 1).unwrap();

        controller.step(observation(base, 50, 1, true));
        controller.step(observation(base + Duration::from_secs(1), 50, 1, true));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 60, 3, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.preferred_direction(), ProbeDirection::Up);
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(3), 60, 3, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 5,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(4), 61, 5, true)),
            ControllerAction::Rollback { target_segments: 3 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(5), 60, 3, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 1,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(6), 59, 1, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.preferred_direction(), ProbeDirection::Down);
    }

    #[test]
    fn accepts_downward_probe_when_loss_is_within_threshold() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 8).unwrap();
        controller.step(observation(base, 80, 8, true));
        controller.step(observation(base + Duration::from_secs(1), 80, 8, true));

        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 79, 6, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_budget_segments(), 6);
        assert_eq!(controller.preferred_direction(), ProbeDirection::Down);
        assert_eq!(controller.state(), ControllerState::Settled);
    }

    #[test]
    fn rejected_both_sides_double_probe_and_interval() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 4).unwrap();
        controller.step(observation(base, 50, 4, true));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(1), 50, 4, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 2,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 40, 2, true)),
            ControllerAction::Rollback { target_segments: 4 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(3), 49, 4, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 6,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(4), 49, 6, true)),
            ControllerAction::Rollback { target_segments: 4 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(5), 30, 4, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_hit_rate(), Some(0.30));
        assert_eq!(controller.state(), ControllerState::Backoff);
        assert_eq!(controller.probe_size(), 4);
        assert_eq!(controller.probe_interval(), Duration::from_secs(2));

        // The backoff stability gate handles the next interval; the plateau
        // transition itself was not delayed by the unstable rollback sample.
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(7), 50, 4, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_hit_rate(), Some(0.50));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(9), 50, 4, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 8,
            }
        );
    }

    #[test]
    fn failed_maximum_probe_cycle_wraps_to_initial_scale() {
        let base = Instant::now();
        let mut plateau_config = config();
        plateau_config.max_probe_size = 4;
        let mut controller = AdaptiveController::new(plateau_config, 5).unwrap();

        controller.step(observation(base, 50, 5, true));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(1), 50, 5, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 3,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 40, 3, true)),
            ControllerAction::Rollback { target_segments: 5 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(3), 50, 5, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 7,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(4), 50, 7, true)),
            ControllerAction::Rollback { target_segments: 5 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(5), 50, 5, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.probe_size(), 4);
        assert_eq!(controller.probe_interval(), Duration::from_secs(2));

        assert_eq!(
            controller.step(observation(base + Duration::from_secs(7), 50, 5, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 1,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(8), 39, 1, true)),
            ControllerAction::Rollback { target_segments: 5 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(9), 50, 5, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 9,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(10), 50, 9, true)),
            ControllerAction::Rollback { target_segments: 5 }
        );

        // The maximum-size cycle failed in both directions. Wrap the probe
        // scale and threshold, but retain the longer backoff interval.
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(11), 50, 5, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.probe_size(), 2);
        assert_eq!(controller.current_hit_rate_threshold(), 0.05);
        assert_eq!(controller.probe_interval(), Duration::from_secs(4));

        assert_eq!(
            controller.step(observation(base + Duration::from_secs(15), 50, 5, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 3,
            }
        );
    }

    #[test]
    fn backoff_waits_for_stability_using_the_configured_threshold() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 4).unwrap();
        controller.step(observation(base, 50, 4, true));
        controller.step(observation(base + Duration::from_secs(1), 50, 4, true));
        controller.step(observation(base + Duration::from_secs(2), 40, 2, true));
        controller.step(observation(base + Duration::from_secs(3), 49, 4, true));
        controller.step(observation(base + Duration::from_secs(4), 49, 6, true));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(5), 48, 4, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.state(), ControllerState::Backoff);
        assert_eq!(controller.current_hit_rate_threshold(), 0.1);

        // The seven-point movement is larger than the configured five-point
        // stability band, even though it is smaller than the scaled probe
        // criterion. The wider probe must therefore be deferred.
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(7), 55, 4, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_hit_rate(), Some(0.55));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(9), 58, 4, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 8,
            }
        );
    }

    #[test]
    fn plateau_scales_threshold_with_probe_size() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 5).unwrap();
        controller.step(observation(base, 50, 5, true));
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(1), 50, 5, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 3,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(2), 40, 3, true)),
            ControllerAction::Rollback { target_segments: 5 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(3), 50, 5, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 7,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(4), 50, 7, true)),
            ControllerAction::Rollback { target_segments: 5 }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(5), 50, 5, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.probe_size(), 4);
        assert_eq!(controller.probe_interval(), Duration::from_secs(2));

        assert_eq!(
            controller.step(observation(base + Duration::from_secs(7), 50, 5, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 1,
            }
        );
        // The 9 percentage-point loss is too large for the initial 5-point
        // threshold, but is accepted after the plateau doubles it to 10
        // points for the doubled probe.
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(8), 41, 1, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_budget_segments(), 1);
        assert_eq!(controller.probe_size(), 2);
        // Acceptance restores the configured baseline threshold along with
        // the initial probe size. A six-point gain is accepted on the next
        // two-segment probe, rather than requiring the prior ten-point value.
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(9), 41, 1, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Up,
                target_segments: 3,
            }
        );
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(10), 47, 3, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.baseline_budget_segments(), 3);
    }

    #[test]
    fn workload_reset_restores_probe_parameters_and_requires_new_baseline() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 8).unwrap();
        controller.step(observation(base, 80, 8, true));
        controller.step(observation(base + Duration::from_secs(1), 80, 8, true));
        controller.step(observation(base + Duration::from_secs(2), 60, 6, true));
        controller.step(observation(base + Duration::from_secs(3), 80, 8, true));
        controller.step(observation(base + Duration::from_secs(4), 90, 10, true));
        assert_eq!(controller.preferred_direction(), ProbeDirection::Up);

        controller.reset_after_workload_change();
        assert_eq!(controller.state(), ControllerState::NeedBaseline);
        assert_eq!(controller.probe_size(), 2);
        assert_eq!(controller.probe_interval(), Duration::from_secs(1));
        assert_eq!(controller.baseline_budget_segments(), 10);
        assert_eq!(controller.preferred_direction(), ProbeDirection::Down);
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(5), 70, 10, true)),
            ControllerAction::Wait
        );
        assert_eq!(controller.state(), ControllerState::Settled);
        assert_eq!(
            controller.step(observation(base + Duration::from_secs(6), 70, 10, true)),
            ControllerAction::Probe {
                direction: ProbeDirection::Down,
                target_segments: 8,
            }
        );
    }

    #[test]
    fn invalid_or_unreconciled_intervals_do_not_trigger_actions() {
        let base = Instant::now();
        let mut controller = AdaptiveController::new(config(), 4).unwrap();
        let mut invalid = observation(base, 50, 4, true);
        invalid.stats.eligible_count = 9;
        assert_eq!(controller.step(invalid), ControllerAction::Wait);
        assert_eq!(controller.state(), ControllerState::NeedBaseline);

        assert_eq!(
            controller.step(observation(base + Duration::from_secs(1), 50, 4, false)),
            ControllerAction::Wait
        );
        assert_eq!(controller.state(), ControllerState::NeedBaseline);
    }
}
