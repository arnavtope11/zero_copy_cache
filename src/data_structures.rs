extern crate core_affinity;

use super::pagesizes;
use crate::adaptive_controller::{
    AdaptiveController, AdaptiveControllerConfig, ControllerAction, ControllerObservation,
    ControllerState,
};
use color_eyre::eyre::{bail, ensure, Result};
use core_affinity::CoreId;
use std::{
    collections::{HashMap, HashSet, LinkedList},
    hash::Hash,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread::sleep,
    time::Instant,
};
// Shared statistics are compiled independently of the optional logging feature.
// Detailed outcome collection is enabled when adaptive control or stats logging
// is enabled; sampled fixed-budget runs also use the eligible counter as a
// request-activity marker.
use once_cell::sync::Lazy;
pub static COPY_STATS: Lazy<CopyStats> = Lazy::new(CopyStats::default);

/// Lock-free cumulative request-path counters.
///
/// The controller and sampler consume snapshots, so request-path updates do
/// not need a mutex or a reset between intervals.
#[derive(Debug)]
pub struct CopyStats {
    eligible_count: AtomicUsize,
    lock_contention_count: AtomicUsize,
    pinning_transition_count: AtomicUsize,
    zero_copy_miss_count: AtomicUsize,
    zero_copy_hit_count: AtomicUsize,
    copied_count: AtomicUsize,
    unmanaged_count: AtomicUsize,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy, Default)]
pub struct CopyStatsSnapshot {
    pub eligible_count: usize,
    pub zero_copy_hit_count: usize,
    pub zero_copy_miss_count: usize,
    pub copied_count: usize,
    pub lock_contention_count: usize,
    pub pinning_transition_count: usize,
    pub unmanaged_count: usize,
}

impl CopyStatsSnapshot {
    /// Return the counters accumulated since an earlier cumulative snapshot.
    pub fn delta_since(&self, previous: &Self) -> Self {
        Self {
            eligible_count: self.eligible_count.saturating_sub(previous.eligible_count),
            zero_copy_hit_count: self
                .zero_copy_hit_count
                .saturating_sub(previous.zero_copy_hit_count),
            zero_copy_miss_count: self
                .zero_copy_miss_count
                .saturating_sub(previous.zero_copy_miss_count),
            copied_count: self.copied_count.saturating_sub(previous.copied_count),
            lock_contention_count: self
                .lock_contention_count
                .saturating_sub(previous.lock_contention_count),
            pinning_transition_count: self
                .pinning_transition_count
                .saturating_sub(previous.pinning_transition_count),
            unmanaged_count: self
                .unmanaged_count
                .saturating_sub(previous.unmanaged_count),
        }
    }
}

impl Default for CopyStats {
    fn default() -> Self {
        Self {
            eligible_count: AtomicUsize::new(0),
            lock_contention_count: AtomicUsize::new(0),
            pinning_transition_count: AtomicUsize::new(0),
            zero_copy_miss_count: AtomicUsize::new(0),
            zero_copy_hit_count: AtomicUsize::new(0),
            copied_count: AtomicUsize::new(0),
            unmanaged_count: AtomicUsize::new(0),
        }
    }
}

impl Clone for CopyStats {
    fn clone(&self) -> Self {
        Self::from_snapshot(self.snapshot())
    }
}

impl PartialEq for CopyStats {
    fn eq(&self, other: &Self) -> bool {
        self.snapshot() == other.snapshot()
    }
}

impl Eq for CopyStats {}

impl CopyStats {
    fn from_snapshot(snapshot: CopyStatsSnapshot) -> Self {
        Self {
            eligible_count: AtomicUsize::new(snapshot.eligible_count),
            lock_contention_count: AtomicUsize::new(snapshot.lock_contention_count),
            pinning_transition_count: AtomicUsize::new(snapshot.pinning_transition_count),
            zero_copy_miss_count: AtomicUsize::new(snapshot.zero_copy_miss_count),
            zero_copy_hit_count: AtomicUsize::new(snapshot.zero_copy_hit_count),
            copied_count: AtomicUsize::new(snapshot.copied_count),
            unmanaged_count: AtomicUsize::new(snapshot.unmanaged_count),
        }
    }

    pub fn reset(&self) {
        self.eligible_count.store(0, Ordering::Relaxed);
        self.lock_contention_count.store(0, Ordering::Relaxed);
        self.pinning_transition_count.store(0, Ordering::Relaxed);
        self.zero_copy_miss_count.store(0, Ordering::Relaxed);
        self.zero_copy_hit_count.store(0, Ordering::Relaxed);
        self.copied_count.store(0, Ordering::Relaxed);
        self.unmanaged_count.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> CopyStatsSnapshot {
        CopyStatsSnapshot {
            eligible_count: self.eligible_count.load(Ordering::Relaxed),
            zero_copy_hit_count: self.zero_copy_hit_count.load(Ordering::Relaxed),
            zero_copy_miss_count: self.zero_copy_miss_count.load(Ordering::Relaxed),
            copied_count: self.copied_count.load(Ordering::Relaxed),
            lock_contention_count: self.lock_contention_count.load(Ordering::Relaxed),
            pinning_transition_count: self.pinning_transition_count.load(Ordering::Relaxed),
            unmanaged_count: self.unmanaged_count.load(Ordering::Relaxed),
        }
    }

    pub fn snapshot_and_reset(&self) -> CopyStatsSnapshot {
        CopyStatsSnapshot {
            eligible_count: self.eligible_count.swap(0, Ordering::Relaxed),
            zero_copy_hit_count: self.zero_copy_hit_count.swap(0, Ordering::Relaxed),
            zero_copy_miss_count: self.zero_copy_miss_count.swap(0, Ordering::Relaxed),
            copied_count: self.copied_count.swap(0, Ordering::Relaxed),
            lock_contention_count: self.lock_contention_count.swap(0, Ordering::Relaxed),
            pinning_transition_count: self.pinning_transition_count.swap(0, Ordering::Relaxed),
            unmanaged_count: self.unmanaged_count.swap(0, Ordering::Relaxed),
        }
    }

    pub fn eligible(&self) {
        self.eligible_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn lock_contention(&self) {
        self.lock_contention_count.fetch_add(1, Ordering::Relaxed);
        self.copied_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn pinning_transition(&self) {
        self.pinning_transition_count
            .fetch_add(1, Ordering::Relaxed);
        self.copied_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn zero_copy_miss(&self) {
        self.zero_copy_miss_count.fetch_add(1, Ordering::Relaxed);
        self.copied_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn zero_copy_hit(&self) {
        self.zero_copy_hit_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn unmanaged(&self) {
        self.unmanaged_count.fetch_add(1, Ordering::Relaxed);
        self.copied_count.fetch_add(1, Ordering::Relaxed);
    }
}

/// Take a cumulative copy of the current counters without resetting them.
pub fn snapshot_copy_stats() -> CopyStatsSnapshot {
    COPY_STATS.snapshot()
}

/// Explicitly reset the current counters and return the values that were reset.
///
/// Normal consumers should prefer `snapshot_copy_stats()` and
/// `CopyStatsSnapshot::delta_since()` so logging and adaptive control can use
/// independent intervals without competing over a reset.
pub fn take_copy_stats_snapshot() -> CopyStatsSnapshot {
    COPY_STATS.snapshot_and_reset()
}

pub const PIN_UNPIN_CORE: usize = 3;

pub const DEFAULT_CACHE_SIZE: usize = 10_000;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum CacheType {
    OnDemandLru,
    TimestampLru,
    LinkedListLru,
    Mfu,
    NoAlg,
}

impl std::str::FromStr for CacheType {
    type Err = color_eyre::eyre::Error;
    fn from_str(s: &str) -> Result<CacheType> {
        Ok(match s {
            "ondemandlru" | "OnDemandLru" | "ONDEMANDLRU" => CacheType::OnDemandLru,
            "timestamplru" | "TimestampLru" | "TIMESTAMPLRU" => CacheType::TimestampLru,
            "linkedlistlru" | "LinkedListLru" | "LINKEDLISTLRU" => CacheType::LinkedListLru,
            "mfu" | "Mfu" | "MFU" => CacheType::Mfu,
            "noalg" | "NoAlg" | "NOALG" => CacheType::NoAlg,
            x => bail!("{} cache type unknown", x),
        })
    }
}

pub trait CacheBuilder<Slab>
where
    Slab: DatapathSlab,
{
    /// Returns cache builder that returns no more than limit segments.
    fn new(limit: usize) -> Self
    where
        Self: Sized;
    /// Returns the current target number of segments.
    fn limit(&self) -> usize;
    /// Changes the target number of segments returned by this policy.
    fn set_limit(&mut self, limit: usize);
    /// Returns (up to) top n segments that should be pinned.
    fn return_top_segments_to_pin(&self) -> HashSet<(Slab::SlabId, usize)>;
    /// Inserts given slab id and returns slab id to evict, if necessary.
    fn insert_and_evict(&mut self, id: (Slab::SlabId, usize)) -> Option<(Slab::SlabId, usize)>;
    /// Update access for the given segment.
    fn update_access(&mut self, id: (Slab::SlabId, usize));
    /// Resets all segments.
    fn reset(&mut self);
    /// Returns current list of pinned segments.
    fn current_pinned_segments(&self) -> &HashSet<(Slab::SlabId, usize)>;
    /// Returns number of bytes currently pinned.
    fn current_bytes_pinned(&self, segment_size: usize) -> usize {
        self.current_pinned_segments().len() * segment_size
    }
    fn set_current_pinned_list(&mut self, list: HashSet<(Slab::SlabId, usize)>);
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct NoAlgCache<Slab>
where
    Slab: DatapathSlab,
{
    limit: usize,
    current_pinned_list: HashSet<(Slab::SlabId, usize)>,
}

unsafe impl<Slab> Send for NoAlgCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}
unsafe impl<Slab> Sync for NoAlgCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}

impl<Slab> CacheBuilder<Slab> for NoAlgCache<Slab>
where
    Slab: DatapathSlab,
{
    fn new(limit: usize) -> Self
    where
        Self: Sized,
    {
        NoAlgCache {
            limit,
            current_pinned_list: HashSet::default(),
        }
    }

    fn limit(&self) -> usize {
        self.limit
    }

    fn set_limit(&mut self, limit: usize) {
        self.limit = limit;
    }

    fn return_top_segments_to_pin(&self) -> HashSet<(Slab::SlabId, usize)> {
        return self.current_pinned_list.clone();
    }

    fn insert_and_evict(&mut self, _id: (Slab::SlabId, usize)) -> Option<(Slab::SlabId, usize)> {
        unimplemented!();
    }

    fn update_access(&mut self, _id: (Slab::SlabId, usize)) {}

    fn reset(&mut self) {}

    fn current_pinned_segments(&self) -> &HashSet<(Slab::SlabId, usize)> {
        &self.current_pinned_list
    }

    fn set_current_pinned_list(&mut self, list: HashSet<(Slab::SlabId, usize)>) {
        self.current_pinned_list = list;
    }
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct OnDemandLruCache<Slab>
where
    Slab: DatapathSlab,
{
    limit: usize,
    timestamps: HashMap<(Slab::SlabId, usize), Instant>,
    current_pinned_list: HashSet<(Slab::SlabId, usize)>,
}

unsafe impl<Slab> Send for OnDemandLruCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}
unsafe impl<Slab> Sync for OnDemandLruCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}

impl<Slab> CacheBuilder<Slab> for OnDemandLruCache<Slab>
where
    Slab: DatapathSlab,
{
    fn new(limit: usize) -> Self
    where
        Self: Sized,
    {
        tracing::info!("Initializing on-demand lru cache");
        OnDemandLruCache {
            limit,
            timestamps: HashMap::default(),
            current_pinned_list: HashSet::default(),
        }
    }

    fn limit(&self) -> usize {
        self.limit
    }

    fn set_limit(&mut self, limit: usize) {
        self.limit = limit;
    }

    fn return_top_segments_to_pin(&self) -> HashSet<(Slab::SlabId, usize)> {
        unimplemented!();
    }

    fn insert_and_evict(&mut self, id: (Slab::SlabId, usize)) -> Option<(Slab::SlabId, usize)> {
        let cur_access = Instant::now();
        if self.current_pinned_list.len() < self.limit {
            self.timestamps.insert(id, cur_access);
            self.current_pinned_list.insert(id);
            return None;
        } else {
            let mut last_timestamp = cur_access;
            let mut ret = None;

            for (seg, access) in self.timestamps.iter() {
                if *access < last_timestamp {
                    last_timestamp = *access;
                    ret = Some((seg.0, seg.1));
                }
            }

            if let Some(evicted) = ret {
                self.current_pinned_list.remove(&evicted);
                self.timestamps.remove(&evicted);
                self.current_pinned_list.insert(id);
                self.timestamps.insert(id, cur_access);
                return Some(evicted);
            } else {
                unreachable!();
            }
        }
    }

    fn update_access(&mut self, id: (Slab::SlabId, usize)) {
        self.timestamps.insert(id, Instant::now());
    }

    fn reset(&mut self) {
        unimplemented!();
    }

    fn current_pinned_segments(&self) -> &HashSet<(Slab::SlabId, usize)> {
        &self.current_pinned_list
    }

    fn set_current_pinned_list(&mut self, list: HashSet<(Slab::SlabId, usize)>) {
        self.current_pinned_list = list;
    }
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct TimestampLruCache<Slab>
where
    Slab: DatapathSlab,
{
    limit: usize,
    timestamps: HashMap<(Slab::SlabId, usize), Instant>,
    current_pinned_list: HashSet<(Slab::SlabId, usize)>,
}

impl<Slab> CacheBuilder<Slab> for TimestampLruCache<Slab>
where
    Slab: DatapathSlab,
{
    fn new(limit: usize) -> Self
    where
        Self: Sized,
    {
        TimestampLruCache {
            limit,
            timestamps: HashMap::default(),
            current_pinned_list: HashSet::default(),
        }
    }

    fn limit(&self) -> usize {
        self.limit
    }

    fn set_limit(&mut self, limit: usize) {
        self.limit = limit;
    }

    fn return_top_segments_to_pin(&self) -> HashSet<(Slab::SlabId, usize)> {
        unimplemented!();
    }

    fn insert_and_evict(&mut self, _id: (Slab::SlabId, usize)) -> Option<(Slab::SlabId, usize)> {
        unimplemented!();
    }

    fn update_access(&mut self, id: (Slab::SlabId, usize)) {
        self.timestamps.insert(id, Instant::now());
    }

    fn reset(&mut self) {
        unimplemented!();
    }

    fn current_pinned_segments(&self) -> &HashSet<(Slab::SlabId, usize)> {
        &self.current_pinned_list
    }

    fn set_current_pinned_list(&mut self, list: HashSet<(Slab::SlabId, usize)>) {
        self.current_pinned_list = list;
    }
}

unsafe impl<Slab> Send for TimestampLruCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}
unsafe impl<Slab> Sync for TimestampLruCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct LinkedListLruCache<Slab>
where
    Slab: DatapathSlab,
{
    limit: usize,
    list: LinkedList<(Slab::SlabId, usize)>,
    current_pinned_list: HashSet<(Slab::SlabId, usize)>,
}

impl<Slab> CacheBuilder<Slab> for LinkedListLruCache<Slab>
where
    Slab: DatapathSlab,
{
    fn new(limit: usize) -> Self
    where
        Self: Sized,
    {
        LinkedListLruCache {
            limit,
            list: LinkedList::default(),
            current_pinned_list: HashSet::default(),
        }
    }

    fn limit(&self) -> usize {
        self.limit
    }

    fn set_limit(&mut self, limit: usize) {
        self.limit = limit;
    }

    fn return_top_segments_to_pin(&self) -> HashSet<(Slab::SlabId, usize)> {
        unimplemented!();
    }

    fn insert_and_evict(&mut self, _id: (Slab::SlabId, usize)) -> Option<(Slab::SlabId, usize)> {
        unimplemented!();
    }

    fn update_access(&mut self, _id: (Slab::SlabId, usize)) {
        unimplemented!();
    }

    fn reset(&mut self) {
        unimplemented!();
    }

    fn current_pinned_segments(&self) -> &HashSet<(Slab::SlabId, usize)> {
        &self.current_pinned_list
    }

    fn set_current_pinned_list(&mut self, list: HashSet<(Slab::SlabId, usize)>) {
        self.current_pinned_list = list;
    }
}
unsafe impl<Slab> Send for LinkedListLruCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}
unsafe impl<Slab> Sync for LinkedListLruCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct MfuCache<Slab>
where
    Slab: DatapathSlab,
{
    limit: usize,
    access_counts: HashMap<(Slab::SlabId, usize), usize>,
    current_pinned_list: HashSet<(Slab::SlabId, usize)>,
}

impl<Slab> CacheBuilder<Slab> for MfuCache<Slab>
where
    Slab: DatapathSlab,
{
    fn new(limit: usize) -> Self
    where
        Self: Sized,
    {
        MfuCache {
            limit,
            access_counts: HashMap::default(),
            current_pinned_list: HashSet::default(),
        }
    }

    fn limit(&self) -> usize {
        self.limit
    }

    fn set_limit(&mut self, limit: usize) {
        self.limit = limit;
    }

    fn return_top_segments_to_pin(&self) -> HashSet<(Slab::SlabId, usize)> {
        // TODO: is there a more efficient way to do this?
        let mut counts: Vec<((Slab::SlabId, usize), usize)> =
            self.access_counts.clone().into_iter().collect();
        counts.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        return HashSet::from_iter(
            counts
                .iter()
                .enumerate()
                .take_while(|(i, _val)| *i < self.limit)
                .map(|(_i, val)| val.0.clone())
                .collect::<Vec<(Slab::SlabId, usize)>>(),
        );
    }

    fn insert_and_evict(&mut self, _id: (Slab::SlabId, usize)) -> Option<(Slab::SlabId, usize)> {
        // should not be calling insert and evict for this method.
        unimplemented!();
    }

    fn update_access(&mut self, id: (Slab::SlabId, usize)) {
        let val = self.access_counts.get(&id).unwrap_or(&0);
        self.access_counts.insert(id, *val + 1);
    }

    fn reset(&mut self) {
        for (_k, val) in self.access_counts.iter_mut() {
            *val = 0;
        }
    }

    fn current_pinned_segments(&self) -> &HashSet<(Slab::SlabId, usize)> {
        &self.current_pinned_list
    }

    fn set_current_pinned_list(&mut self, list: HashSet<(Slab::SlabId, usize)>) {
        self.current_pinned_list = list;
    }
}

unsafe impl<Slab> Send for MfuCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}
unsafe impl<Slab> Sync for MfuCache<Slab> where Slab: DatapathSlab + std::fmt::Debug {}

pub trait DatapathSlab {
    type SlabId: Hash + PartialEq + Eq + Clone + Copy + std::fmt::Debug;
    type IOInfo: PartialEq + Eq + Clone + Copy;
    type PinningState: std::fmt::Debug + Send + Sync;
    type PrivateInfo: Clone + Send + Sync;

    fn default_pinning_state(&self) -> Self::PinningState;

    fn get_slab_id(&self) -> Self::SlabId;

    fn is_pinned(pinning_state: &Self::PinningState) -> bool;

    fn pin_segment(
        pinning_state: &mut Self::PinningState,
        private_info: &Self::PrivateInfo,
        start_address: *mut ::std::os::raw::c_void,
        len: usize,
    );

    fn unpin_segment(
        pinning_state: &mut Self::PinningState,
        start_address: *mut ::std::os::raw::c_void,
        len: usize,
    );

    fn get_io_info(pinning_state: &Self::PinningState) -> Self::IOInfo;

    fn get_total_num_pages(&self) -> usize;

    fn get_start_address(&self) -> *mut ::std::os::raw::c_void;

    fn get_page_size(&self) -> pagesizes::PageSize;

    fn get_page_size_as_num(&self) -> usize {
        match self.get_page_size() {
            pagesizes::PageSize::PG4KB => pagesizes::PGSIZE_4KB,
            pagesizes::PageSize::PG2MB => pagesizes::PGSIZE_2MB,
            pagesizes::PageSize::PG1GB => pagesizes::PGSIZE_1GB,
        }
    }
}

#[derive(Debug)]
pub struct DatapathSegment<Slab>
where
    Slab: DatapathSlab + std::fmt::Debug,
{
    start_address: *mut ::std::os::raw::c_void,
    num_pages: usize,
    page_size: pagesizes::PageSize,
    pinning_state: Slab::PinningState,
    id: (Slab::SlabId, usize),
}

unsafe impl<Slab> Send for DatapathSegment<Slab> where Slab: DatapathSlab + std::fmt::Debug {}
unsafe impl<Slab> Sync for DatapathSegment<Slab> where Slab: DatapathSlab + std::fmt::Debug {}

impl<Slab> DatapathSegment<Slab>
where
    Slab: DatapathSlab + std::fmt::Debug,
{
    pub fn new(
        start_address: *mut ::std::os::raw::c_void,
        num_pages: usize,
        page_size: pagesizes::PageSize,
        segment_id: usize,
        slab: &Slab,
    ) -> Self {
        DatapathSegment {
            start_address,
            num_pages,
            page_size,
            pinning_state: slab.default_pinning_state(),
            id: (slab.get_slab_id(), segment_id),
        }
    }

    pub fn get_id(&self) -> (Slab::SlabId, usize) {
        self.id
    }

    pub fn get_page_size_as_num(&self) -> usize {
        match self.page_size {
            pagesizes::PageSize::PG4KB => pagesizes::PGSIZE_4KB,
            pagesizes::PageSize::PG2MB => pagesizes::PGSIZE_2MB,
            pagesizes::PageSize::PG1GB => pagesizes::PGSIZE_1GB,
        }
    }

    pub fn register(&mut self, priv_info: &Slab::PrivateInfo) {
        let reglen = self.num_pages * self.get_page_size_as_num();
        Slab::pin_segment(
            &mut self.pinning_state,
            priv_info,
            self.start_address,
            reglen,
        )
    }

    pub fn unregister(&mut self) {
        let reglen = self.num_pages * self.get_page_size_as_num();
        Slab::unpin_segment(&mut self.pinning_state, self.start_address, reglen);
    }

    pub fn is_pinned(&self) -> bool {
        Slab::is_pinned(&self.pinning_state)
    }

    pub fn get_page_size(&self) -> pagesizes::PageSize {
        self.page_size.clone()
    }

    pub fn get_start_address(&self) -> *mut ::std::os::raw::c_void {
        self.start_address
    }

    pub fn get_io_info(&self) -> Slab::IOInfo {
        Slab::get_io_info(&self.pinning_state)
    }

    fn get_num_pages(&self) -> usize {
        self.num_pages
    }

    fn get_1gb_pages(&self) -> Vec<usize> {
        match self.page_size {
            pagesizes::PageSize::PG1GB => (0..self.get_num_pages())
                .map(|i| self.get_start_address() as usize + self.get_page_size_as_num() * i)
                .collect::<Vec<usize>>(),
            _ => {
                vec![]
            }
        }
    }

    fn get_2mb_pages(&self) -> Vec<usize> {
        match self.page_size {
            pagesizes::PageSize::PG2MB => (0..self.get_num_pages())
                .map(|i| self.get_start_address() as usize + self.get_page_size_as_num() * i)
                .collect::<Vec<usize>>(),
            _ => {
                vec![]
            }
        }
    }

    fn get_4kb_pages(&self) -> Vec<usize> {
        match self.page_size {
            pagesizes::PageSize::PG4KB => (0..self.get_num_pages())
                .map(|i| self.get_start_address() as usize + self.get_page_size_as_num() * i)
                .collect::<Vec<usize>>(),
            _ => {
                vec![]
            }
        }
    }
}

#[derive(Debug)]
pub struct ZeroCopyCache<Slab, CB>
where
    Slab: DatapathSlab + std::fmt::Debug,
    CB: CacheBuilder<Slab> + std::fmt::Debug + Clone + PartialEq + Eq + Send + Sync,
{
    /// Most bytes that can be pinned at once in bytes.
    pinning_limit: usize,
    /// Size of each segment that should be maintained by ZCC in bytes.
    segment_size: usize,
    /// Whether no algorithm (=vanilla cornflakes) version
    no_algorithm: bool,
    /// Whether request-path statistics are currently collected.
    collect_stats: bool,
    /// Whether to pin on demand,
    pub pin_on_demand: bool,
    /// Time to sleep between pins in pin-unpin thread.
    sleep_duration: std::time::Duration,
    /// Unlocked (initial segment) mappings, for no algorithm case
    initial_pinning_mappings: HashMap<(Slab::SlabId, usize), Option<Slab::IOInfo>>,
    /// Actual segments themselves to be pinned or unpinned, along with associated metadata.
    segments: HashMap<(Slab::SlabId, usize), Arc<Mutex<(DatapathSegment<Slab>, usize, bool)>>>,
    /// Cache module that maintains statistics on segments themselves. TODO: work on more fine
    /// grained locking.
    cache_builder: Arc<Mutex<CB>>,
    /// Cache page addresses to segment ID of size 2mb.
    page_cache_2mb: HashMap<usize, (Slab::SlabId, usize)>,
    /// Cache page addresses to segment ID for size 4kb.
    page_cache_4kb: HashMap<usize, (Slab::SlabId, usize)>,
    /// Cache page addresses to segment ID for size 1gb.
    page_cache_1gb: HashMap<usize, (Slab::SlabId, usize)>,
    /// Private (datapath-specific) info necessary for pinning/unpinning.
    priv_info: Slab::PrivateInfo,
    /// Whether to record pinning map and where to record to.
    record_pinning_map: Option<String>,
    /// Whether to record one physical pinning snapshot after each
    /// reconciliation pass and where to record it.
    record_pinned_memory_stats: Option<String>,
    /// Optional adaptive budget controller owned by the reconciliation thread.
    adaptive_controller: Option<AdaptiveController>,
    /// Cumulative statistics snapshot used as the controller's interval start.
    adaptive_last_copy_stats: CopyStatsSnapshot,
    /// Set after a target action until reconciliation and one fresh interval
    /// have completed.
    adaptive_wait_for_fresh_interval: bool,
}

impl<Slab, CB> Clone for ZeroCopyCache<Slab, CB>
where
    Slab: DatapathSlab + std::fmt::Debug,
    CB: CacheBuilder<Slab> + std::fmt::Debug + Clone + PartialEq + Eq + Send + Sync,
{
    fn clone(&self) -> Self {
        ZeroCopyCache {
            pinning_limit: self.pinning_limit.clone(),
            segment_size: self.segment_size.clone(),
            no_algorithm: self.no_algorithm,
            collect_stats: self.collect_stats,
            pin_on_demand: self.pin_on_demand,
            sleep_duration: self.sleep_duration.clone(),
            cache_builder: self.cache_builder.clone(),
            initial_pinning_mappings: self.initial_pinning_mappings.clone(),
            segments: self.segments.clone(),
            page_cache_2mb: self.page_cache_2mb.clone(),
            page_cache_4kb: self.page_cache_4kb.clone(),
            page_cache_1gb: self.page_cache_1gb.clone(),
            priv_info: self.priv_info.clone(),
            record_pinning_map: self.record_pinning_map.clone(),
            record_pinned_memory_stats: self.record_pinned_memory_stats.clone(),
            adaptive_controller: self.adaptive_controller.clone(),
            adaptive_last_copy_stats: self.adaptive_last_copy_stats,
            adaptive_wait_for_fresh_interval: self.adaptive_wait_for_fresh_interval,
        }
    }
}

impl<Slab, CB> ZeroCopyCache<Slab, CB>
where
    Slab: DatapathSlab + std::fmt::Debug,
    CB: CacheBuilder<Slab> + std::fmt::Debug + Clone + PartialEq + Eq + Send + Sync,
{
    pub fn no_alg(&self) -> bool {
        self.no_algorithm
    }

    pub fn new(
        pinning_limit: usize,
        segment_size: usize,
        pin_on_demand: bool,
        no_algorithm: bool,
        sleep_duration: std::time::Duration,
        collect_stats: bool,
        priv_info: Slab::PrivateInfo,
        record_pinning_map: Option<String>,
        record_pinned_memory_stats: Option<String>,
    ) -> Result<Self> {
        ensure!(
            segment_size <= pinning_limit,
            "Segment size cannot be larger than pinning limit."
        );

        if no_algorithm == false {
            ensure!(
                segment_size == 0 && pinning_limit == 0 || pinning_limit % segment_size == 0,
                "Pinning limit must be a multiple of segment size"
            );
        }

        tracing::info!(
            pin_on_demand = pin_on_demand,
            no_algorithm = no_algorithm,
            pinning_limit = pinning_limit,
            segment_size = segment_size,
            "Initializing zero copy cache"
        );
        Ok(ZeroCopyCache {
            pinning_limit,
            segment_size,
            pin_on_demand,
            no_algorithm,
            collect_stats,
            sleep_duration,
            cache_builder: Arc::new(Mutex::new(CacheBuilder::new(pinning_limit / segment_size))),
            initial_pinning_mappings: HashMap::default(),
            segments: HashMap::default(),
            page_cache_2mb: HashMap::default(),
            page_cache_4kb: HashMap::default(),
            page_cache_1gb: HashMap::default(),
            priv_info,
            record_pinning_map,
            record_pinned_memory_stats,
            adaptive_controller: None,
            adaptive_last_copy_stats: CopyStatsSnapshot::default(),
            adaptive_wait_for_fresh_interval: false,
        })
    }

    pub fn collect_stats(&self) -> bool {
        self.collect_stats
    }

    pub fn pin_on_demand(&self) -> bool {
        self.pin_on_demand
    }

    /// Returns the maximum target budget in whole ZCC segments.
    pub fn max_target_segments(&self) -> Result<usize> {
        ensure!(
            self.segment_size > 0,
            "Segment size must be greater than zero"
        );
        Ok(self.pinning_limit / self.segment_size)
    }

    /// Returns the total number of ZCC-managed segments in the allocated KV
    /// store, including segments that are not currently pinned.
    pub fn total_segment_count(&self) -> usize {
        self.segments.len()
    }

    /// Returns the cache algorithm's current target budget in segments.
    pub fn target_segments(&self) -> usize {
        self.cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .limit()
    }

    /// Changes the cache algorithm's target budget in whole segments.
    ///
    /// This only changes the desired set returned by the selected cache
    /// policy. The existing reconciliation path remains responsible for
    /// registering and unregistering memory, so callers must wait for that
    /// path before treating the target as physically pinned.
    pub fn set_target_segments(&self, target_segments: usize) -> Result<()> {
        let max_target_segments = self.max_target_segments()?;
        ensure!(
            target_segments <= max_target_segments,
            "Target segment budget {} exceeds configured maximum {}",
            target_segments,
            max_target_segments
        );

        self.cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .set_limit(target_segments);
        Ok(())
    }

    /// Returns a snapshot of the segments physically pinned after the last
    /// reconciliation pass.
    pub fn actual_pinned_segments(&self) -> HashSet<(Slab::SlabId, usize)> {
        self.cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .current_pinned_segments()
            .clone()
    }

    /// Returns the number of segments in the physically pinned snapshot.
    pub fn actual_pinned_segment_count(&self) -> usize {
        self.actual_pinned_segments().len()
    }

    /// Returns whether an adaptive budget controller is configured.
    pub fn adaptive_enabled(&self) -> bool {
        self.adaptive_controller.is_some()
    }

    /// Configure the adaptive controller for the existing reconciliation
    /// thread. Target changes remain owned by `update_pinned_list()`.
    pub fn enable_adaptive_controller(&mut self, config: AdaptiveControllerConfig) -> Result<()> {
        ensure!(
            !self.no_algorithm && !self.pin_on_demand,
            "Adaptive controller requires a normal cache algorithm and background reconciliation"
        );
        ensure!(
            self.collect_stats,
            "Adaptive controller requires request-path statistics collection"
        );
        let initial_budget_segments = self.target_segments();
        self.adaptive_controller = Some(AdaptiveController::new(config, initial_budget_segments)?);
        self.adaptive_last_copy_stats = snapshot_copy_stats();
        self.adaptive_wait_for_fresh_interval = true;
        tracing::info!(
            initial_budget_segments,
            "Enabled adaptive zero copy cache controller"
        );
        Ok(())
    }

    /// Run one controller step after a reconciliation pass. After a target
    /// action, the next reconciliation pass only establishes a fresh stats
    /// baseline; the following pass evaluates the new target's interval.
    fn run_adaptive_controller(&mut self, now: Instant) -> Result<()> {
        if self.adaptive_controller.is_none() {
            return Ok(());
        }

        if self.adaptive_wait_for_fresh_interval {
            self.adaptive_last_copy_stats = snapshot_copy_stats();
            self.adaptive_wait_for_fresh_interval = false;
            return Ok(());
        }

        let controller_state = self
            .adaptive_controller
            .as_ref()
            .expect("adaptive controller disappeared")
            .state();
        if matches!(
            controller_state,
            ControllerState::Settled | ControllerState::Backoff
        ) && self
            .adaptive_controller
            .as_ref()
            .and_then(|controller| controller.next_probe_at())
            .is_some_and(|next_probe_at| now < next_probe_at)
        {
            return Ok(());
        }

        let current_copy_stats = snapshot_copy_stats();
        let interval_stats = current_copy_stats.delta_since(&self.adaptive_last_copy_stats);
        let observation = ControllerObservation::new(
            now,
            interval_stats,
            self.actual_pinned_segment_count(),
            true,
        );
        let preferred_direction = self
            .adaptive_controller
            .as_ref()
            .expect("adaptive controller disappeared")
            .preferred_direction();
        let current_hit_rate_threshold = self
            .adaptive_controller
            .as_ref()
            .expect("adaptive controller disappeared")
            .current_hit_rate_threshold();
        let interval_hit_rate = if interval_stats.eligible_count == 0 {
            0.0
        } else {
            interval_stats.zero_copy_hit_count as f64 / interval_stats.eligible_count as f64
        };
        tracing::info!(
            ?controller_state,
            ?preferred_direction,
            ?interval_stats,
            interval_hit_rate,
            current_hit_rate_threshold,
            actual_pinned_segments = observation.actual_pinned_segments,
            target_segments = self.target_segments(),
            "Adaptive ZCC interval"
        );
        let action = self
            .adaptive_controller
            .as_mut()
            .expect("adaptive controller disappeared")
            .step(observation);
        self.adaptive_last_copy_stats = current_copy_stats;

        match action {
            ControllerAction::Wait => {}
            ControllerAction::Probe {
                direction,
                target_segments,
            } => {
                self.set_target_segments(target_segments)?;
                self.adaptive_wait_for_fresh_interval = true;
                tracing::info!(
                    ?direction,
                    ?preferred_direction,
                    current_hit_rate_threshold,
                    target_segments,
                    actual_pinned_segments = self.actual_pinned_segment_count(),
                    "Adaptive ZCC budget probe"
                );
            }
            ControllerAction::Rollback { target_segments } => {
                self.set_target_segments(target_segments)?;
                self.adaptive_wait_for_fresh_interval = true;
                tracing::info!(
                    ?preferred_direction,
                    current_hit_rate_threshold,
                    target_segments,
                    actual_pinned_segments = self.actual_pinned_segment_count(),
                    "Adaptive ZCC budget rollback"
                );
            }
        }
        Ok(())
    }

    /// Returns current data pinned. Assumes all segments are the same sixe.
    pub fn current_bytes_pinned(&self) -> usize {
        self.cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .current_bytes_pinned(self.segment_size)
    }

    fn pin_segment(
        &mut self,
        id: &(Slab::SlabId, usize),
        priv_info: &Slab::PrivateInfo,
    ) -> Result<Slab::IOInfo> {
        //racing::info!(id =? id, "Pinning");
        let segment = self.segments.get(id);
        match segment {
            Some(extracted_segment) => {
                let mut locked_segment = extracted_segment.lock().unwrap();
                locked_segment.0.register(priv_info);
                //tracing::debug!("Pinning segment: {:?}", locked_segment);
                return Ok(locked_segment.0.get_io_info());
            }
            None => {
                bail!("Trying to pin segment ID: {:?} Not found", id);
            }
        }
    }

    fn unpin_segment(&mut self, id: &(Slab::SlabId, usize)) -> Result<()> {
        //tracing::info!(id =? id, "Unpinning");
        let segment = self.segments.get(id);
        match segment {
            Some(extracted_segment) => loop {
                let mut locked_segment = extracted_segment.lock().unwrap();
                locked_segment.2 = true;
                if locked_segment.1 == 0 {
                    //tracing::info!(
                    //    "Drained completions and unpinning segment: {:?}",
                    //    locked_segment
                    //);
                    locked_segment.0.unregister();
                    locked_segment.2 = false;
                    break;
                }
            },
            None => {
                //tracing::error!("Segment ID: {:?} Not found", id);
            }
        }
        Ok(())
    }

    pub fn update_pinned_list(
        &mut self,
        priv_info: &Slab::PrivateInfo,
        time: std::time::Duration,
        fd: &mut Option<csv::Writer<std::fs::File>>,
    ) -> Result<()> {
        let new_pinned_list = self
            .cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .return_top_segments_to_pin();

        tracing::debug!("Pinning: {:?}", new_pinned_list);

        let current_pinned_list = self
            .cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .current_pinned_segments()
            .clone();

        tracing::debug!(
            "Current: {:?}; new: {:?}",
            current_pinned_list,
            new_pinned_list
        );
        for item in current_pinned_list.difference(&new_pinned_list) {
            self.unpin_segment(item)?;
            if let Some(ref mut csv_writer) = fd {
                csv_writer.write_record(&[
                    format!("{:?}", item.0).as_str(),
                    format!("{:?}", item.1).as_str(),
                    "false",
                    format!("{:?}", time.as_secs_f64()).as_str(),
                ])?;
                csv_writer.flush()?;
            }
        }

        for item in new_pinned_list.difference(&current_pinned_list) {
            let _ = self.pin_segment(item, priv_info)?;
            if let Some(ref mut csv_writer) = fd {
                csv_writer.write_record(&[
                    format!("{:?}", item.0).as_str(),
                    format!("{:?}", item.1).as_str(),
                    "true",
                    format!("{:?}", time.as_secs_f64()).as_str(),
                ])?;
                csv_writer.flush()?;
            }
        }

        self.cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .set_current_pinned_list(new_pinned_list);
        Ok(())
    }

    pub fn pin_and_unpin_thread(&mut self, priv_info: Slab::PrivateInfo) -> Result<()> {
        if self.pin_on_demand {
            bail!("Initialized pin and unpin thread even though pin on demand configured");
        }
        tracing::warn!("Initializing pin and unpin thread");
        let core = CoreId { id: PIN_UNPIN_CORE };
        let res = core_affinity::set_for_current(core);
        if !res {
            tracing::warn!("Could not set core affinity for pin and unpin thread");
        }
        let mut writer: Option<csv::Writer<std::fs::File>> = None;
        if let Some(f) = self.record_pinning_map.clone() {
            let mut w = csv::Writer::from_path(f)?;
            w.write_record(&["region_id", "seg_id", "pin", "time"])?;
            w.flush()?;
            writer = Some(w);
        }
        let mut memory_stats_writer: Option<csv::Writer<std::fs::File>> = None;
        let mut previous_memory_stats = CopyStatsSnapshot::default();
        if let Some(f) = self.record_pinned_memory_stats.clone() {
            let mut w = csv::Writer::from_path(f)?;
            w.write_record(&[
                "elapsed_ms",
                "actual_pinned_segments",
                "target_segments",
                "max_target_segments",
                "total_store_segments",
                "eligible_count",
                "zero_copy_hit_count",
                "zero_copy_miss_count",
                "copied_count",
                "lock_contention_count",
                "pinning_transition_count",
                "unmanaged_count",
            ])?;
            w.flush()?;
            previous_memory_stats = snapshot_copy_stats();
            memory_stats_writer = Some(w);
        }
        let start = std::time::Instant::now();
        let max_target_segments = self.max_target_segments()?;
        loop {
            self.update_pinned_list(&priv_info, start.elapsed(), &mut writer)?;
            if let Some(ref mut csv_writer) = memory_stats_writer {
                let total_store_segments = self.total_segment_count();
                let current_memory_stats = snapshot_copy_stats();
                let interval_memory_stats =
                    current_memory_stats.delta_since(&previous_memory_stats);
                let row = vec![
                    (start.elapsed().as_secs_f64() * 1000.0).to_string(),
                    self.actual_pinned_segment_count().to_string(),
                    self.target_segments().to_string(),
                    max_target_segments.to_string(),
                    total_store_segments.to_string(),
                    interval_memory_stats.eligible_count.to_string(),
                    interval_memory_stats.zero_copy_hit_count.to_string(),
                    interval_memory_stats.zero_copy_miss_count.to_string(),
                    interval_memory_stats.copied_count.to_string(),
                    interval_memory_stats.lock_contention_count.to_string(),
                    interval_memory_stats.pinning_transition_count.to_string(),
                    interval_memory_stats.unmanaged_count.to_string(),
                ];
                csv_writer.write_record(row.iter())?;
                csv_writer.flush()?;
                previous_memory_stats = current_memory_stats;
            }
            self.run_adaptive_controller(Instant::now())?;
            sleep(self.sleep_duration);
        }
    }

    pub fn initialize_slab(
        &mut self,
        slab: &Slab,
        register_at_start: bool,
        priv_info: Slab::PrivateInfo,
    ) -> Result<()> {
        let mempool_size = slab.get_total_num_pages() * slab.get_page_size_as_num();
        ensure!(
            mempool_size >= self.segment_size && mempool_size % self.segment_size == 0,
            format!(
                "Reg size not larger and multiple of segment size: {}",
                self.segment_size
            )
        );
        // mempool size is in bytes, segment size is in terms of half of 2MB pages
        let num_registrations = mempool_size / self.segment_size;
        tracing::info!(
            register_at_start,
            "Initializing slab with {} registrations",
            num_registrations
        );
        let pages_per_registration = slab.get_total_num_pages() / num_registrations;
        let reg_size = pages_per_registration * slab.get_page_size_as_num();
        let mut cur_pinned_list = self
            .cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .current_pinned_segments()
            .clone();
        let segs: Vec<Arc<Mutex<(DatapathSegment<Slab>, usize, bool)>>> = (0..num_registrations)
            .map(|reg| {
                let start_address = slab.get_start_address() as usize + reg_size * reg;
                let seg = Arc::new(Mutex::new((
                    DatapathSegment::new(
                        start_address as *mut ::std::os::raw::c_void,
                        pages_per_registration,
                        slab.get_page_size(),
                        reg,
                        slab,
                    ),
                    0usize,
                    false,
                )));
                if let Ok(ref mut s) = seg.lock() {
                    for page in s.0.get_4kb_pages() {
                        self.page_cache_4kb.insert(page, (slab.get_slab_id(), reg));
                    }
                    for page in s.0.get_2mb_pages() {
                        self.page_cache_2mb.insert(page, (slab.get_slab_id(), reg));
                    }
                    for page in s.0.get_1gb_pages() {
                        self.page_cache_1gb.insert(page, (slab.get_slab_id(), reg));
                    }
                    // if register at start, register slab
                    // for no alg case register at start should be true and pinning limit should be
                    // high
                    if register_at_start {
                        if self.current_bytes_pinned() < self.pinning_limit {
                            s.0.register(&priv_info);
                            s.2 = true;
                            cur_pinned_list.insert((slab.get_slab_id(), reg));
                        }
                    }
                }

                seg
            })
            .collect();

        // fill in initial pinning mappings
        for (i, seg) in segs.iter().enumerate() {
            let unlocked_seg = seg.lock().expect("Could not lock segment");
            let val = match unlocked_seg.2 {
                true => Some(unlocked_seg.0.get_io_info()),
                false => None,
            };
            self.initial_pinning_mappings
                .insert((slab.get_slab_id(), i), val);
        }
        for (i, seg) in segs.into_iter().enumerate() {
            self.segments.insert((slab.get_slab_id(), i), seg);
        }
        self.cache_builder
            .lock()
            .expect("Could not lock cache builder")
            .set_current_pinned_list(cur_pinned_list);
        Ok(())
    }

    /// Get segment ID for raw address.
    pub fn get_segment_id(&self, buf: &[u8]) -> Option<(Slab::SlabId, usize)> {
        match self
            .page_cache_2mb
            .get(&pagesizes::closest_2mb_page(buf.as_ptr()))
        {
            Some(m) => {
                return Some(*m);
            }
            None => {}
        }
        match self
            .page_cache_4kb
            .get(&pagesizes::closest_4k_page(buf.as_ptr()))
        {
            Some(m) => {
                return Some(*m);
            }
            None => {}
        }
        match self
            .page_cache_1gb
            .get(&pagesizes::closest_1g_page(buf.as_ptr()))
        {
            Some(m) => {
                return Some(*m);
            }
            None => {}
        }
        return None;
    }

    pub fn record_io_access(&mut self, seg_id: &(Slab::SlabId, usize)) {
        if let Some(segment_arc) = self.segments.get(seg_id) {
            segment_arc.lock().unwrap().1 += 1;
        }
    }

    pub fn record_io_completion(&mut self, addr: &[u8]) {
        //tracing::info!("Recording IO completion for address: addr: {:?}", addr.as_ptr());
        if let Some(segment_id) = self.get_segment_id(addr) {
            //tracing::info!("IO completed for segment {:?}", segment_id);
            if let Some(segment_arc) = self.segments.get(&segment_id) {
                segment_arc.lock().unwrap().1 -= 1;
                //tracing::info!("decremented active IO count");
            } else {
                //tracing::info!("unable to find segment_id:{:?}", segment_id);
            }
        } else {
            //tracing::info!("Unable to find address: addr: {:?}", addr.as_ptr());
        }
    }

    pub fn record_access_for_pin_on_demand(
        &mut self,
        segment_id: (Slab::SlabId, usize),
    ) -> Option<(Slab::SlabId, usize)> {
        let mut cache_builder = self
            .cache_builder
            .lock()
            .expect("Could not lock cache builder");
        cache_builder.update_access(segment_id);
        cache_builder.insert_and_evict(segment_id)
    }

    pub fn check_for_active_io_and_pin_on_demand(
        &mut self,
        eviction_id_option: Option<(Slab::SlabId, usize)>,
        segment_id: (Slab::SlabId, usize),
        priv_info: Slab::PrivateInfo,
    ) -> Result<Option<(Slab::SlabId, Slab::IOInfo)>> {
        //tracing::info!(eviction_id_option =? eviction_id_option, "On-Demand Unpinning");
        if let Some(eviction_id) = eviction_id_option {
            let segment = self.segments.get(&eviction_id);
            match segment {
                Some(extracted_segment) => {
                    let mut locked_segment = extracted_segment.lock().unwrap();
                    locked_segment.2 = true;
                    if locked_segment.1 == 0 {
                        //tracing::info!(
                        //    "Drained completions and unpinning segment: {:?}",
                        //    locked_segment
                        //);
                        locked_segment.0.unregister();
                        locked_segment.2 = false;
                    } else {
                        //tracing::info!("locked_segment.1 == {:?}", locked_segment.1);
                        return Ok(None);
                    }
                }
                None => {
                    tracing::error!("Segment ID: {:?} Not found", eviction_id);
                }
            }
        } else {
            //tracing::info!("Nothing to evict");
        }

        // pin new segment
        let io_info = self.pin_segment(&segment_id, &priv_info)?;
        // record access to the segment
        self.record_io_access(&segment_id);
        return Ok(Some((segment_id.0, io_info)));
    }

    pub fn get_io_info_no_alg(&self, buf: &[u8]) -> Result<Option<(Slab::SlabId, Slab::IOInfo)>> {
        // looks at initial mappings, because, presumably, mappings have not changed
        match self.get_segment_id(buf) {
            Some(segment_id) => match self.initial_pinning_mappings.get(&segment_id) {
                Some(io_info_option) => match io_info_option {
                    Some(io_info) => {
                        return Ok(Some((segment_id.0, io_info.clone())));
                    }
                    None => {
                        return Ok(None);
                    }
                },
                None => {
                    tracing::warn!("Segment id mapped but not in initial pinning mappings");
                    return Ok(None);
                }
            },
            None => {
                return Ok(None);
            }
        }
    }

    pub fn record_access_and_get_io_info_if_pinned(
        &mut self,
        buf: &[u8],
        priv_info: Slab::PrivateInfo,
    ) -> Result<Option<(Slab::SlabId, Slab::IOInfo)>> {
        if self.no_alg() {
            return self.get_io_info_no_alg(buf);
        }
        // The eligible counter is also the sampler's request-activity marker.
        // Keep it enabled for sampled fixed-budget runs even when detailed
        // hit/miss statistics are disabled.
        if self.collect_stats || self.record_pinned_memory_stats.is_some() {
            COPY_STATS.eligible();
        }
        match self.get_segment_id(buf) {
            Some(segment_id) => {
                tracing::debug!("IO was in segment: {:?}", segment_id);
                // update access to segment
                self.cache_builder
                    .lock()
                    .expect("Failed to lock cache builder")
                    .update_access(segment_id);

                // not running ondemandlru, try to get pinning info or return None
                match self.segments.get(&segment_id) {
                    Some(segment_arc) => {
                        let mut lock = segment_arc.try_lock();
                        // if we can lock
                        if let Ok(ref mut mutex) = lock {
                            if mutex.0.is_pinned() {
                                tracing::debug!("Segment {:?} pinned", segment_id);
                                // Checking for pinned segment
                                if mutex.2 {
                                    if self.collect_stats {
                                        COPY_STATS.pinning_transition();
                                    }
                                    return Ok(None);
                                }
                                // Count only requests that will use the zero-copy segment.
                                // A segment in transition falls back to copying and must not
                                // leave an active-I/O reference behind.
                                mutex.1 += 1;
                                // return segment id and io info to caller
                                let slab_id = segment_id.0;

                                if self.collect_stats {
                                    COPY_STATS.zero_copy_hit();
                                }

                                return Ok(Some((slab_id, mutex.0.get_io_info())));
                            } else {
                                tracing::debug!("Segment {:?} not pinned", segment_id);

                                if self.collect_stats {
                                    COPY_STATS.zero_copy_miss();
                                }

                                // not pinned
                                return Ok(None);
                            }
                        } else {
                            tracing::debug!("Not able to get lock for segment {:?}", segment_id);

                            if self.collect_stats {
                                COPY_STATS.lock_contention();
                            }
                            // someone else has lock
                            return Ok(None);
                        }
                    }
                    None => {
                        // memory not managed by us
                        tracing::info!("Memory not managed by us");
                        if self.collect_stats {
                            COPY_STATS.unmanaged();
                        }
                        return Ok(None);
                    }
                }
            }
            None => {
                if self.collect_stats {
                    COPY_STATS.unmanaged();
                }
                return Ok(None);
            }
        };
    }
}
