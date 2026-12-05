//! Bounded queue with the two back-pressure policies of docs/modes.md: block (Transfer, never
//! drop) and drop-oldest (Live, never fall behind). Plain `Mutex` + `Condvar`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Block,
    DropOldest,
}

pub struct Queue<T> {
    inner: Mutex<State<T>>,
    not_empty: Condvar,
    not_full: Condvar,
    capacity: usize,
    dropped: AtomicU64,
}

struct State<T> {
    items: VecDeque<T>,
    closed: bool,
}

impl<T> Queue<T> {
    pub fn new(capacity: usize) -> Queue<T> {
        Queue {
            inner: Mutex::new(State {
                items: VecDeque::with_capacity(capacity),
                closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            capacity: capacity.max(1),
            dropped: AtomicU64::new(0),
        }
    }

    /// Push with `policy`; with [`Policy::DropOldest`], `droppable` picks which queued items may
    /// be discarded (e.g. events but not replies). Returns `false` if the queue is closed.
    pub fn push_with(&self, item: T, policy: Policy, droppable: impl Fn(&T) -> bool) -> bool {
        let mut s = self.inner.lock().expect("queue lock");
        loop {
            if s.closed {
                return false;
            }
            if s.items.len() < self.capacity {
                break;
            }
            match policy {
                Policy::Block => s = self.not_full.wait(s).expect("queue lock"),
                Policy::DropOldest => {
                    if let Some(i) = s.items.iter().position(&droppable) {
                        s.items.remove(i);
                        self.dropped.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    // Nothing may be dropped: fall back to waiting.
                    s = self.not_full.wait(s).expect("queue lock");
                }
            }
        }
        s.items.push_back(item);
        self.not_empty.notify_one();
        true
    }

    pub fn push(&self, item: T, policy: Policy) -> bool {
        self.push_with(item, policy, |_| true)
    }

    /// Pop, waiting up to `timeout`. `None` on timeout or when closed and drained.
    pub fn pop_timeout(&self, timeout: Duration) -> Option<T> {
        let mut s = self.inner.lock().expect("queue lock");
        loop {
            if let Some(item) = s.items.pop_front() {
                self.not_full.notify_one();
                return Some(item);
            }
            if s.closed {
                return None;
            }
            let (guard, res) = self.not_empty.wait_timeout(s, timeout).expect("queue lock");
            s = guard;
            if res.timed_out() && s.items.is_empty() {
                return None;
            }
        }
    }

    /// Pop, waiting until an item arrives or the queue is closed and drained.
    pub fn pop(&self) -> Option<T> {
        let mut s = self.inner.lock().expect("queue lock");
        loop {
            if let Some(item) = s.items.pop_front() {
                self.not_full.notify_one();
                return Some(item);
            }
            if s.closed {
                return None;
            }
            s = self.not_empty.wait(s).expect("queue lock");
        }
    }

    pub fn close(&self) {
        let mut s = self.inner.lock().expect("queue lock");
        s.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    pub fn is_closed(&self) -> bool {
        self.inner.lock().expect("queue lock").closed
    }

    pub fn len(&self) -> usize {
        self.inner.lock().expect("queue lock").items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn drop_oldest_keeps_the_newest() {
        let q = Queue::new(3);
        for i in 0..5 {
            assert!(q.push(i, Policy::DropOldest));
        }
        assert_eq!(q.dropped(), 2);
        assert_eq!((q.pop(), q.pop(), q.pop()), (Some(2), Some(3), Some(4)));
    }

    #[test]
    fn drop_oldest_respects_droppable() {
        let q = Queue::new(2);
        q.push("reply", Policy::Block);
        q.push("event1", Policy::Block);
        q.push_with("event2", Policy::DropOldest, |s| s.starts_with("event"));
        assert_eq!((q.pop(), q.pop()), (Some("reply"), Some("event2")));
    }

    #[test]
    fn block_waits_for_space_and_close_wakes_everyone() {
        let q = Arc::new(Queue::new(1));
        q.push(1, Policy::Block);
        let q2 = q.clone();
        let t = std::thread::spawn(move || q2.push(2, Policy::Block));
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(q.pop(), Some(1));
        assert!(t.join().unwrap());
        assert_eq!(q.pop(), Some(2));
        q.close();
        assert_eq!(q.pop(), None);
        assert!(!q.push(3, Policy::Block));
        assert_eq!(q.dropped(), 0);
    }

    #[test]
    fn pop_timeout_returns_none_when_idle() {
        let q: Queue<u8> = Queue::new(1);
        assert_eq!(q.pop_timeout(Duration::from_millis(5)), None);
    }

    /// docs/modes.md, Live: *drop oldest*. The interesting point is the boundary where the queue
    /// is exactly full: the push before it must not drop, the push at it must drop exactly one,
    /// and the length must stay at the capacity rather than grow.
    #[test]
    fn live_drops_exactly_one_at_the_boundary() {
        let q = Queue::new(4);
        for i in 0..4 {
            assert!(q.push(i, Policy::DropOldest));
            assert_eq!(q.len(), i + 1);
            assert_eq!(q.dropped(), 0, "nothing may drop while there is room");
        }
        assert_eq!(q.len(), 4);
        for i in 4..8 {
            assert!(q.push(i, Policy::DropOldest));
            assert_eq!(q.len(), 4, "a full queue stays at its capacity");
            assert_eq!(q.dropped() as usize, i - 3);
        }
        // What survives is the newest window, in order.
        let got: Vec<usize> =
            std::iter::from_fn(|| q.pop_timeout(Duration::from_millis(1))).collect();
        assert_eq!(got, vec![4, 5, 6, 7]);
    }

    /// docs/modes.md, Transfer: *block, never drop*. Capacity 1 makes every push after the first
    /// block, so the count alone proves nothing was discarded.
    #[test]
    fn transfer_blocks_and_never_drops() {
        let q = Arc::new(Queue::new(2));
        let producer = {
            let q = q.clone();
            std::thread::spawn(move || {
                for i in 0..64 {
                    assert!(q.push(i, Policy::Block), "a Transfer push must not fail");
                }
            })
        };
        let mut got = vec![];
        while got.len() < 64 {
            if let Some(v) = q.pop_timeout(Duration::from_millis(500)) {
                got.push(v);
            }
        }
        producer.join().expect("producer");
        assert_eq!(
            got,
            (0..64).collect::<Vec<_>>(),
            "order and count preserved"
        );
        assert_eq!(q.dropped(), 0, "Transfer must never drop a frame");
        assert!(q.is_empty());
    }

    /// With nothing droppable the drop-oldest policy degenerates to blocking rather than
    /// discarding a reply: the session outbox relies on this (replies are not droppable).
    #[test]
    fn drop_oldest_blocks_when_nothing_may_be_dropped() {
        let q = Arc::new(Queue::new(1));
        assert!(q.push("reply", Policy::Block));
        let q2 = q.clone();
        let t = std::thread::spawn(move || {
            q2.push_with("event", Policy::DropOldest, |s: &&str| {
                s.starts_with("event")
            })
        });
        // The push cannot proceed until the undroppable item leaves.
        assert_eq!(q.pop(), Some("reply"));
        assert!(t.join().expect("pusher"));
        assert_eq!(q.pop(), Some("event"));
        assert_eq!(q.dropped(), 0);
    }

    #[test]
    fn a_zero_capacity_queue_still_holds_one_item() {
        let q = Queue::new(0);
        assert!(q.push(1, Policy::DropOldest));
        assert!(q.push(2, Policy::DropOldest));
        assert_eq!(q.dropped(), 1);
        assert_eq!(q.len(), 1);
        assert_eq!(q.pop(), Some(2));
    }

    #[test]
    fn closing_drains_what_is_queued_before_reporting_empty() {
        let q = Queue::new(4);
        q.push(1, Policy::Block);
        q.push(2, Policy::Block);
        q.close();
        assert!(q.is_closed());
        // A closed queue refuses new items but still hands out the ones already in it, so a
        // Transfer recording is not truncated by a shutdown.
        assert!(!q.push(3, Policy::Block));
        assert_eq!(q.pop(), Some(1));
        assert_eq!(q.pop_timeout(Duration::from_millis(1)), Some(2));
        assert_eq!(q.pop(), None);
        assert_eq!(q.pop_timeout(Duration::from_millis(1)), None);
    }

    #[test]
    fn pop_timeout_returns_an_item_that_arrives_late() {
        let q = Arc::new(Queue::new(1));
        let q2 = q.clone();
        let t = std::thread::spawn(move || q2.push(7, Policy::Block));
        // Generous: this waits for a thread to start, whose speed depends on machine load.
        assert_eq!(q.pop_timeout(Duration::from_secs(10)), Some(7));
        assert!(t.join().expect("pusher"));
    }
}
