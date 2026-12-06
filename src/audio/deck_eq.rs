//! Per-deck 3-band transition equalizer applied before the mixer.
//!
//! Swaps low frequencies between outgoing and incoming decks during a beat-matched
//! overlap so two basslines do not clash, while gently blending mids and highs.
//! Completely bypassed when no DJ transition is active.

use std::f64::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};

const LOW_HZ: f64 = 200.0;
const MID_HZ: f64 = 1000.0;
const HIGH_HZ: f64 = 4000.0;
const SHELF_S: f64 = 0.85;
const MID_Q: f64 = 0.75;
/// Deep bass cut during swap; -18 dB avoids phase cancellation while keeping low-end punch clean.
const BASS_CUT_DB: f32 = -18.0;
const MID_CUT_DB: f32 = -4.0;
const HIGH_CUT_DB: f32 = -4.5;
const UPDATE_FRAMES: u32 = 64;

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DeckRole {
    None = 0,
    Outgoing = 1,
    Incoming = 2,
}

impl DeckRole {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Outgoing,
            2 => Self::Incoming,
            _ => Self::None,
        }
    }
}

/// Shared lock-free transition state for one deck's pre-mixer EQ.
pub struct DeckEqControl {
    role: AtomicU8,
    /// Transition progress 0.0..=1.0 (f32 bits).
    progress: AtomicU32,
}

impl Default for DeckEqControl {
    fn default() -> Self {
        Self { role: AtomicU8::new(DeckRole::None as u8), progress: AtomicU32::new(0f32.to_bits()) }
    }
}

impl DeckEqControl {
    pub fn set(&self, role: DeckRole, progress: f32) {
        self.progress.store(progress.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        self.role.store(role as u8, Ordering::Release);
    }

    pub fn set_progress(&self, progress: f32) {
        self.progress.store(progress.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    fn read(&self) -> (DeckRole, f32) {
        let role = DeckRole::from_u8(self.role.load(Ordering::Acquire));
        let p = f32::from_bits(self.progress.load(Ordering::Relaxed)).clamp(0.0, 1.0);
        (role, p)
    }
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

const IDENTITY: Biquad = Biquad { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0 };

fn low_shelf(hz: f64, db: f32, rate: f64) -> Biquad {
    if db.abs() < 0.01 || hz >= rate * 0.45 {
        return IDENTITY;
    }
    let a = 10f64.powf(db as f64 / 40.0);
    let w0 = 2.0 * PI * hz / rate;
    let (sin, cos) = w0.sin_cos();
    let alpha = sin * 0.5 * ((a + 1.0 / a) * (1.0 / SHELF_S - 1.0) + 2.0).max(0.0).sqrt();
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
    let a0 = (a + 1.0) + (a - 1.0) * cos + two_sqrt_a_alpha;
    Biquad {
        b0: (a * ((a + 1.0) - (a - 1.0) * cos + two_sqrt_a_alpha)) / a0,
        b1: (2.0 * a * ((a - 1.0) - (a + 1.0) * cos)) / a0,
        b2: (a * ((a + 1.0) - (a - 1.0) * cos - two_sqrt_a_alpha)) / a0,
        a1: (-2.0 * ((a - 1.0) + (a + 1.0) * cos)) / a0,
        a2: ((a + 1.0) + (a - 1.0) * cos - two_sqrt_a_alpha) / a0,
    }
}

fn high_shelf(hz: f64, db: f32, rate: f64) -> Biquad {
    if db.abs() < 0.01 || hz >= rate * 0.45 {
        return IDENTITY;
    }
    let a = 10f64.powf(db as f64 / 40.0);
    let w0 = 2.0 * PI * hz / rate;
    let (sin, cos) = w0.sin_cos();
    let alpha = sin * 0.5 * ((a + 1.0 / a) * (1.0 / SHELF_S - 1.0) + 2.0).max(0.0).sqrt();
    let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
    let a0 = (a + 1.0) - (a - 1.0) * cos + two_sqrt_a_alpha;
    Biquad {
        b0: (a * ((a + 1.0) + (a - 1.0) * cos + two_sqrt_a_alpha)) / a0,
        b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos)) / a0,
        b2: (a * ((a + 1.0) + (a - 1.0) * cos - two_sqrt_a_alpha)) / a0,
        a1: (2.0 * ((a - 1.0) - (a + 1.0) * cos)) / a0,
        a2: ((a + 1.0) - (a - 1.0) * cos - two_sqrt_a_alpha) / a0,
    }
}

fn peaking(hz: f64, db: f32, rate: f64) -> Biquad {
    if db.abs() < 0.01 || hz >= rate * 0.45 {
        return IDENTITY;
    }
    let a = 10f64.powf(db as f64 / 40.0);
    let w0 = 2.0 * PI * hz / rate;
    let (sin, cos) = w0.sin_cos();
    let alpha = sin / (2.0 * MID_Q);
    let a0 = 1.0 + alpha / a;
    Biquad {
        b0: (1.0 + alpha * a) / a0,
        b1: (-2.0 * cos) / a0,
        b2: (1.0 - alpha * a) / a0,
        a1: (-2.0 * cos) / a0,
        a2: (1.0 - alpha / a) / a0,
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Target `(low_db, mid_db, high_db)` for `role` at overlap progress `p` (`0.0..=1.0`).
fn curve(role: DeckRole, p: f32) -> [f32; 3] {
    match role {
        DeckRole::None => [0.0, 0.0, 0.0],
        // Outgoing holds full bass until p=0.25, swaps bass down across 0.25..0.65,
        // and eases mids/highs gently so vocals stay clear until handoff.
        DeckRole::Outgoing => {
            let low = BASS_CUT_DB * smoothstep(0.25, 0.65, p);
            let mid = MID_CUT_DB * smoothstep(0.35, 0.90, p);
            let high = HIGH_CUT_DB * smoothstep(0.20, 0.85, p);
            [low, mid, high]
        }
        // Incoming enters with bass cut, swaps bass up across 0.25..0.65 as outgoing drops,
        // while highs/mids open early for rhythmic presence.
        DeckRole::Incoming => {
            let low = BASS_CUT_DB * (1.0 - smoothstep(0.25, 0.65, p));
            let mid = MID_CUT_DB * (1.0 - smoothstep(0.10, 0.65, p));
            let high = HIGH_CUT_DB * (1.0 - smoothstep(0.0, 0.50, p));
            [low, mid, high]
        }
    }
}

pub struct DeckEq {
    control: Arc<DeckEqControl>,
    rate: f64,
    coefs: [Biquad; 3],
    state: Vec<[[f64; 2]; 3]>,
    gains: [f32; 3],
    frame: u32,
    active: bool,
}

impl DeckEq {
    pub fn new(control: Arc<DeckEqControl>, rate: u32, channels: u16) -> Self {
        let mut eq = Self {
            control,
            rate: rate.max(1) as f64,
            coefs: [IDENTITY; 3],
            state: vec![[[0.0; 2]; 3]; channels.max(1) as usize],
            gains: [0.0; 3],
            frame: 0,
            active: false,
        };
        eq.refresh();
        eq
    }

    fn refresh(&mut self) {
        let (role, p) = self.control.read();
        let target = curve(role, p);
        if (target[0] - self.gains[0]).abs() > 0.01
            || (target[1] - self.gains[1]).abs() > 0.01
            || (target[2] - self.gains[2]).abs() > 0.01
        {
            self.gains = target;
            self.coefs = [
                low_shelf(LOW_HZ, target[0], self.rate),
                peaking(MID_HZ, target[1], self.rate),
                high_shelf(HIGH_HZ, target[2], self.rate),
            ];
        }
        let flat = self.gains.iter().all(|g| g.abs() < 0.01);
        if flat && self.active {
            // Once back at 0 dB (incoming transition finished), reset delay lines once quiet
            // enough or leave identity biquads to ring out; since identity has a1=a2=0, we
            // can bypass immediately without a step.
            self.state.iter_mut().flatten().for_each(|s| *s = [0.0; 2]);
            self.active = false;
        } else if !flat {
            self.active = true;
        }
    }

    #[inline]
    pub fn process(&mut self, sample: f32, channel: usize) -> f32 {
        if channel == 0 {
            if self.frame == 0 {
                self.refresh();
            }
            self.frame = (self.frame + 1) % UPDATE_FRAMES;
        }
        if !self.active {
            return sample;
        }
        let Some(st) = self.state.get_mut(channel) else {
            return sample;
        };
        let mut x = sample as f64;
        for (band, c) in self.coefs.iter().enumerate() {
            let y = c.b0 * x + st[band][0];
            st[band][0] = c.b1 * x - c.a1 * y + st[band][1];
            st[band][1] = c.b2 * x - c.a2 * y;
            x = y;
        }
        x as f32
    }
}
