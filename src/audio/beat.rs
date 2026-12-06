//! Local BPM, beat-grid, and DJ transition planner using `realfft`.
//!
//! Runs off the audio thread on decoded mono PCM from `stream::Shared`. Returns an
//! explicit confidence score so low-confidence, ambient, or mismatched tracks fall back
//! cleanly to the app's existing crossfade or gapless playback.

use std::sync::Arc;
use std::time::Duration;

use realfft::RealFftPlanner;
use rodio::Source;

use crate::stream::{self, Shared};

const OUTRO_WINDOW: Duration = Duration::from_secs(45);
const INTRO_WINDOW: Duration = Duration::from_secs(32);
const MAX_LEAD: Duration = Duration::from_secs(8);
const SILENT_DB: f32 = -60.0;
const FRAME: usize = 1024;
const HOP: usize = 512;
const MIN_BPM: f32 = 60.0;
const MAX_BPM: f32 = 180.0;
const MIN_CONFIDENCE: f32 = 0.42;
const MIN_LEAD_TIME_MS: u64 = 1_500;
const MIN_OVERLAP_MS: f64 = 3_500.0;
const MAX_OVERLAP_MS: f64 = 12_000.0;

#[derive(Clone, Debug)]
pub struct BeatGrid {
    pub bpm: f32,
    pub beat_period_ms: f64,
    /// Detected beat timestamps in the song's own timeline (ms).
    pub beats_ms: Vec<f64>,
    /// 0.0..=1.0 reliability score.
    pub confidence: f32,
    /// Non-silent music end in the song's timeline (ms), for outro grids.
    pub music_end_ms: Option<f64>,
    /// Leading silence skipped at start (ms), for intro grids.
    pub lead_ms: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct MixPlan {
    /// Track 1 position (ms) where Track 2 starts on an aligned beat.
    pub mix_out_ms: u64,
    /// Track 2 position (ms) to seek/start from on its aligned beat.
    pub mix_in_ms: u64,
    /// Overlap duration in real playback time (ms).
    pub overlap_ms: u32,
    /// Track 2 tempo multiplier (`outro_bpm / matched_intro_bpm`), pitch-preserving.
    pub tempo_ratio: f32,
    pub outro_bpm: f32,
    pub intro_bpm: f32,
}

/// Analyze the last `OUTRO_WINDOW` of a fully buffered track on a blocking thread.
pub fn analyze_outro(shared: Arc<Shared>, length: Duration) -> Option<BeatGrid> {
    if shared.feed || shared.is_windowed() || length < Duration::from_secs(30) {
        return None;
    }
    let mut decoder = stream::decoder(shared, true).ok()?;
    let from = length.saturating_sub(OUTRO_WINDOW);
    if !from.is_zero() {
        decoder.try_seek(from).ok()?;
    }
    let ch = decoder.channels().get().max(1) as usize;
    let rate = decoder.sample_rate().get().max(1);
    let max_frames = (OUTRO_WINDOW.as_secs_f64() * rate as f64) as usize;
    let mono = read_mono(&mut decoder, ch, max_frames);
    let active_frames = trim_trailing_silence(&mono, rate);
    if active_frames < rate as usize * 10 {
        return None;
    }
    let music_end_ms = from.as_secs_f64() * 1000.0 + active_frames as f64 * 1000.0 / rate as f64;
    let mut grid = estimate_grid(&mono[..active_frames], rate, from.as_secs_f64() * 1000.0)?;
    grid.music_end_ms = Some(music_end_ms);
    Some(grid)
}

/// Analyze the first `INTRO_WINDOW` after leading silence of Track 2 on a blocking thread.
pub fn analyze_intro(shared: Arc<Shared>) -> Option<BeatGrid> {
    if shared.feed || shared.is_windowed() {
        return None;
    }
    let mut decoder = stream::decoder(shared, false).ok()?;
    let ch = decoder.channels().get().max(1) as usize;
    let rate = decoder.sample_rate().get().max(1);
    let lead_frames = skip_leading_silence(&mut decoder, ch, rate, MAX_LEAD);
    let lead_ms = lead_frames as f64 * 1000.0 / rate as f64;
    let max_frames = (INTRO_WINDOW.as_secs_f64() * rate as f64) as usize;
    let mono = read_mono(&mut decoder, ch, max_frames);
    if mono.len() < rate as usize * 8 {
        return None;
    }
    let mut grid = estimate_grid(&mono, rate, lead_ms)?;
    grid.lead_ms = lead_ms;
    Some(grid)
}

/// Compute a beat-aligned transition plan if both grids are reliable and tempos are compatible.
pub fn plan_transition(outro: &BeatGrid, intro: &BeatGrid, current_pos_ms: u64, max_stretch: f32) -> Option<MixPlan> {
    if outro.confidence < MIN_CONFIDENCE || intro.confidence < MIN_CONFIDENCE {
        return None;
    }
    if outro.beats_ms.len() < 8 || intro.beats_ms.len() < 8 {
        return None;
    }
    // Resolve half/double-time octave ambiguity against Track 1's BPM.
    let matched_intro_bpm = [0.5f32, 1.0, 2.0]
        .into_iter()
        .map(|m| intro.bpm * m)
        .min_by(|a, b| (a - outro.bpm).abs().total_cmp(&(b - outro.bpm).abs()))?;
    let tempo_ratio = outro.bpm / matched_intro_bpm;
    if !tempo_ratio.is_finite() || (tempo_ratio - 1.0).abs() > max_stretch {
        return None;
    }

    // Track 1 determines the real-time beat period during the beat-locked overlap.
    let period_ms = outro.beat_period_ms;
    let mut overlap_beats = 16u32;
    if overlap_beats as f64 * period_ms > MAX_OVERLAP_MS {
        overlap_beats = 8;
    }
    let overlap_ms = (overlap_beats as f64 * period_ms).clamp(MIN_OVERLAP_MS, MAX_OVERLAP_MS);

    let music_end_ms = outro.music_end_ms?;
    let min_trigger_ms = current_pos_ms as f64 + MIN_LEAD_TIME_MS as f64;
    let mix_out_ms = outro
        .beats_ms
        .iter()
        .copied()
        .rfind(|&b| b >= min_trigger_ms && b + overlap_ms <= music_end_ms)?;

    // Start Track 2 on an early beat after any leading silence (preferring within first 10 s).
    let mix_in_ms = intro
        .beats_ms
        .iter()
        .copied()
        .find(|&b| b >= intro.lead_ms)
        .filter(|&b| b <= intro.lead_ms + 10_000.0)
        .unwrap_or(intro.beats_ms[0]);

    Some(MixPlan {
        mix_out_ms: mix_out_ms.round() as u64,
        mix_in_ms: mix_in_ms.round() as u64,
        overlap_ms: overlap_ms.round() as u32,
        tempo_ratio,
        outro_bpm: outro.bpm,
        intro_bpm: matched_intro_bpm,
    })
}

fn read_mono(src: &mut impl Iterator<Item = f32>, ch: usize, max_frames: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(max_frames.min(48_000 * 45));
    let inv_ch = 1.0 / ch as f32;
    for _ in 0..max_frames {
        let mut sum = 0.0f32;
        for _ in 0..ch {
            let Some(s) = src.next() else {
                return out;
            };
            sum += s;
        }
        out.push(sum * inv_ch);
    }
    out
}

fn skip_leading_silence(src: &mut impl Iterator<Item = f32>, ch: usize, rate: u32, max: Duration) -> usize {
    let step_frames = (rate as usize / 100).max(1);
    let max_frames = (max.as_secs_f64() * rate as f64) as usize;
    let mut skipped = 0;
    while skipped < max_frames {
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for s in src.take(step_frames * ch) {
            sum += s * s;
            count += 1;
        }
        if count == 0 {
            break;
        }
        skipped += count / ch;
        let db = 10.0 * (sum / count as f32).max(1e-12).log10();
        if db > SILENT_DB {
            break;
        }
    }
    skipped
}

fn trim_trailing_silence(mono: &[f32], rate: u32) -> usize {
    let win = (rate as usize / 20).max(1); // 50 ms
    let mut levels = Vec::with_capacity(mono.len() / win + 1);
    for chunk in mono.chunks(win) {
        let rms_sq = chunk.iter().map(|&s| s * s).sum::<f32>() / chunk.len() as f32;
        levels.push(10.0 * rms_sq.max(1e-12).log10());
    }
    let mut sorted = levels.clone();
    sorted.sort_by(f32::total_cmp);
    let Some(&loud) = sorted.get(sorted.len() * 95 / 100) else {
        return mono.len();
    };
    let quiet = (loud - 45.0).min(SILENT_DB);
    let end_windows = levels.iter().rposition(|&l| l > quiet).map_or(0, |i| i + 1);
    (end_windows * win).min(mono.len())
}

fn estimate_grid(mono: &[f32], rate: u32, base_ms: f64) -> Option<BeatGrid> {
    if mono.len() < FRAME * 4 {
        return None;
    }
    // Reject near-silent passages before doing FFT work.
    let rms = (mono.iter().map(|&s| s * s).sum::<f32>() / mono.len() as f32).sqrt();
    if rms < 0.003 {
        return None;
    }

    let onset = spectral_flux(mono, rate);
    if onset.len() < 64 {
        return None;
    }

    let hop_ms = HOP as f64 * 1000.0 / rate as f64;
    let frames_per_sec = rate as f64 / HOP as f64;
    let min_lag = ((60.0 / MAX_BPM as f64) * frames_per_sec).floor().max(2.0) as usize;
    let max_lag = ((60.0 / MIN_BPM as f64) * frames_per_sec).ceil() as usize;
    if max_lag >= onset.len() / 2 || min_lag >= max_lag {
        return None;
    }

    // Autocorrelation of onset envelope.
    let mut acf = vec![0.0f32; max_lag + 1];
    for (lag, slot) in acf.iter_mut().enumerate().take(max_lag + 1).skip(min_lag / 2) {
        let n = onset.len() - lag;
        let mut s = 0.0f32;
        for i in 0..n {
            s += onset[i] * onset[i + lag];
        }
        *slot = s / n as f32;
    }

    // Score each candidate lag with harmonic reinforcement and a gentle tempo prior at 120 BPM.
    let mut best_lag = min_lag;
    let mut best_score = f32::MIN;
    let mut scores = Vec::with_capacity(max_lag - min_lag + 1);
    for lag in min_lag..=max_lag {
        let bpm = 60.0 * frames_per_sec / lag as f64;
        let oct = (bpm / 120.0).log2();
        let prior = (-0.5 * (oct / 0.65).powi(2)).exp() as f32;
        let dbl = acf.get(lag * 2).copied().unwrap_or(0.0);
        let half = acf.get(lag / 2).copied().unwrap_or(0.0);
        let score = (acf[lag] + 0.45 * dbl + 0.25 * half) * prior;
        scores.push(score);
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }
    if best_score <= 0.0 {
        return None;
    }

    // Parabolic interpolation around best_lag on raw acf for sub-frame BPM precision.
    let refined_lag = if best_lag > min_lag && best_lag < max_lag {
        let y0 = acf[best_lag - 1];
        let y1 = acf[best_lag];
        let y2 = acf[best_lag + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-9 {
            best_lag as f64 + 0.5 * ((y0 - y2) / denom) as f64
        } else {
            best_lag as f64
        }
    } else {
        best_lag as f64
    };
    let period_frames = refined_lag.clamp(min_lag as f64, max_lag as f64);
    let bpm = (60.0 * frames_per_sec / period_frames) as f32;
    let beat_period_ms = period_frames * hop_ms;

    // Tempo clarity: ratio of winning score to median score.
    let mut sorted_scores = scores;
    sorted_scores.sort_by(f32::total_cmp);
    let median_score = sorted_scores[sorted_scores.len() / 2].max(1e-9);
    let tempo_clarity = ((best_score / median_score - 1.0) / 3.0).clamp(0.0, 1.0);

    // Phase sweep at quarter-frame resolution to align the beat grid to actual onsets.
    let steps = (period_frames * 4.0).round().max(8.0) as usize;
    let sigma = (0.08 * period_frames).max(1.2);
    let radius = (sigma * 2.5).ceil() as isize;
    let mut phase_scores = Vec::with_capacity(steps);
    let mut best_phi = 0.0f64;
    let mut best_phase_score = f32::MIN;
    let mut phase_sum = 0.0f32;

    for s in 0..steps {
        let phi = (s as f64 / steps as f64) * period_frames;
        let mut total = 0.0f32;
        let mut beats = 0usize;
        let mut b = phi;
        while b < onset.len() as f64 {
            let center = b.round() as isize;
            let mut local = 0.0f32;
            for d in -radius..=radius {
                let idx = center + d;
                if idx >= 0 && (idx as usize) < onset.len() {
                    let dist = (idx as f64 - b) / sigma;
                    let w = (-0.5 * dist * dist).exp() as f32;
                    local = local.max(onset[idx as usize] * w);
                }
            }
            total += local;
            beats += 1;
            b += period_frames;
        }
        let avg = if beats > 0 { total / beats as f32 } else { 0.0 };
        phase_scores.push(avg);
        phase_sum += avg;
        if avg > best_phase_score {
            best_phase_score = avg;
            best_phi = phi;
        }
    }

    let mean_phase = (phase_sum / steps as f32).max(1e-9);
    let phase_sharpness = ((best_phase_score / mean_phase - 1.0) / 1.5).clamp(0.0, 1.0);

    let mean_onset = (onset.iter().sum::<f32>() / onset.len() as f32).max(1e-9);
    let tol = (35.0 / hop_ms).round().max(1.0) as isize;
    let mut beats_ms = Vec::new();
    let mut hits = 0usize;
    let mut b = best_phi;
    while b < onset.len() as f64 {
        let center = b.round() as isize;
        let peak = (-tol..=tol)
            .filter_map(|d| usize::try_from(center + d).ok().and_then(|i| onset.get(i).copied()))
            .fold(0.0f32, f32::max);
        if peak >= mean_onset * 1.15 {
            hits += 1;
        }
        beats_ms.push(base_ms + b * hop_ms);
        b += period_frames;
    }

    let hit_rate = if beats_ms.is_empty() { 0.0 } else { hits as f32 / beats_ms.len() as f32 };
    let confidence = (0.40 * hit_rate + 0.35 * tempo_clarity + 0.25 * phase_sharpness).clamp(0.0, 1.0);

    Some(BeatGrid {
        bpm,
        beat_period_ms,
        beats_ms,
        confidence,
        music_end_ms: None,
        lead_ms: 0.0,
    })
}

fn spectral_flux(mono: &[f32], rate: u32) -> Vec<f32> {
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FRAME);
    let mut scratch = fft.make_scratch_vec();
    let mut input = fft.make_input_vec();
    let mut spectrum = fft.make_output_vec();

    let hann: Vec<f32> = (0..FRAME)
        .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / FRAME as f32).cos())
        .collect();
    let bin_hz = rate as f32 / FRAME as f32;
    let weights: Vec<f32> = (0..spectrum.len())
        .map(|k| {
            let hz = k as f32 * bin_hz;
            if hz < 250.0 { 1.6 } else if hz < 4000.0 { 1.0 } else { 0.5 }
        })
        .collect();

    let mut prev_mag = vec![0.0f32; spectrum.len()];
    let n_frames = (mono.len().saturating_sub(FRAME)) / HOP + 1;
    let mut raw = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let start = f * HOP;
        for (dst, (&s, &w)) in input.iter_mut().zip(mono[start..start + FRAME].iter().zip(&hann)) {
            *dst = s * w;
        }
        if fft.process_with_scratch(&mut input, &mut spectrum, &mut scratch).is_err() {
            raw.push(0.0);
            continue;
        }
        let mut flux = 0.0f32;
        for ((c, prev), &w) in spectrum.iter().zip(prev_mag.iter_mut()).zip(&weights) {
            let mag = (1.0 + 10.0 * (c.re * c.re + c.im * c.im).sqrt()).ln();
            let diff = mag - *prev;
            if diff > 0.0 {
                flux += diff * w;
            }
            *prev = mag;
        }
        raw.push(flux);
    }

    // Adaptive local mean subtraction (~0.4 s half-width) + normalization.
    let half_win = ((0.4 * rate as f32 / HOP as f32).round() as usize).max(4);
    let mut out = Vec::with_capacity(raw.len());
    let mut max_val = 0.0f32;
    for i in 0..raw.len() {
        let lo = i.saturating_sub(half_win);
        let hi = (i + half_win + 1).min(raw.len());
        let mean = raw[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
        let v = (raw[i] - mean * 1.1).max(0.0);
        max_val = max_val.max(v);
        out.push(v);
    }
    if max_val > 1e-6 {
        let inv = 1.0 / max_val;
        out.iter_mut().for_each(|v| *v *= inv);
    }
    out
}
