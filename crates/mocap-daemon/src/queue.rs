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
}
