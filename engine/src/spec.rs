//! Track 4 — lossless prompt-lookup speculative decoding helpers.
//!
//! `PromptLookupMatcher` maintains an incremental open-addressed table of
//! n-grams (n = 3..=8) in the token history (prompt + generated) and returns
//! up to K continuation tokens for the longest exact suffix match.  It uses
//! zero model weights and ~O(1) work per generated step (~100–200 ns).
//!
//! The acceptance helpers implement exact greedy and lossless temperature
//! speculative acceptance for deterministic (prompt-lookup) drafts.

const TABLE_BITS: usize = 20;
const TABLE_SIZE: usize = 1 << TABLE_BITS;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const MIN_N: usize = 3;
const MAX_N: usize = 8;
const PROBE: usize = 4;

#[derive(Clone, Copy, Default)]
struct Slot {
    key: u64,
    pos: u32,
    used: bool,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn ngram_key(tokens: &[u32], start: usize, n: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for i in 0..n {
        h ^= tokens[start + i] as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    mix64(h)
}

/// Incremental rolling n-gram suffix matcher.
pub struct PromptLookupMatcher {
    table: Vec<Slot>,
    history: Vec<u32>,
    /// Next end index (inclusive) whose n-grams are eligible to be inserted:
    /// only occurrences ending at `e <= len - 2` have a known continuation.
    next_end: usize,
}

impl Default for PromptLookupMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptLookupMatcher {
    pub fn new() -> Self {
        Self {
            table: vec![Slot::default(); TABLE_SIZE],
            history: Vec::new(),
            next_end: 0,
        }
    }

    pub fn reset(&mut self) {
        self.table.fill(Slot::default());
        self.history.clear();
        self.next_end = 0;
    }

    #[inline]
    fn insert(table: &mut [Slot], tokens: &[u32], end: usize) {
        let len = end + 1;
        let max_n = MAX_N.min(len);
        for n in MIN_N..=max_n {
            let start = len - n;
            let key = ngram_key(tokens, start, n);
            let h = (key as usize) & TABLE_MASK;
            let mut placed = false;
            for probe in 0..PROBE {
                let idx = (h + probe) & TABLE_MASK;
                let slot = &mut table[idx];
                if !slot.used || slot.key == key {
                    slot.key = key;
                    slot.pos = end as u32;
                    slot.used = true;
                    placed = true;
                    break;
                }
            }
            if !placed {
                // Overwrite the direct-mapped slot with the most recent end.
                let slot = &mut table[h];
                slot.key = key;
                slot.pos = end as u32;
                slot.used = true;
            }
        }
    }

    #[inline]
    fn find(&self, tokens: &[u32], start: usize, n: usize) -> Option<usize> {
        let key = ngram_key(tokens, start, n);
        let h = (key as usize) & TABLE_MASK;
        let len = tokens.len();
        for probe in 0..PROBE {
            let slot = &self.table[(h + probe) & TABLE_MASK];
            if !slot.used {
                return None;
            }
            if slot.key == key {
                let e = slot.pos as usize;
                if e + 1 >= n && e < len {
                    let occ_start = e + 1 - n;
                    // Exact match guard against hash collisions and stale
                    // positions beyond a truncated history.
                    if tokens[occ_start..occ_start + n] == tokens[start..start + n] {
                        return Some(e);
                    }
                }
            }
        }
        None
    }

    /// Find the longest exact suffix match (length 3..=8) of `tokens` in the
    /// token history excluding the current last token, and propose up to
    /// `max_draft` continuation tokens.
    pub fn lookup(&mut self, tokens: &[u32], max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || tokens.len() < MIN_N + 1 {
            return Vec::new();
        }
        // Keep incremental state aligned with the caller's growing history.
        let compatible = tokens.len() >= self.history.len()
            && tokens[..self.history.len()] == self.history[..];
        if !compatible {
            self.reset();
            self.history.extend_from_slice(tokens);
        } else {
            self.history.extend_from_slice(&tokens[self.history.len()..]);
        }
        let len = tokens.len();
        if len >= MIN_N + 1 {
            // All occurrences ending at e <= len - 2 have at least one known
            // continuation token inside history.
            while self.next_end + 2 <= len {
                let end = self.next_end;
                if end + 1 >= MIN_N {
                    Self::insert(&mut self.table, &self.history, end);
                }
                self.next_end += 1;
            }
        }
        for n in (MIN_N..=MAX_N.min(len)).rev() {
            let start = len - n;
            if let Some(e) = self.find(tokens, start, n) {
                let available = len - 1 - e;
                if available > 0 {
                    let k = max_draft.min(available);
                    let mut out = Vec::with_capacity(k);
                    out.extend_from_slice(&tokens[e + 1..e + 1 + k]);
                    return out;
                }
            }
        }
        Vec::new()
    }
}

// ---------------------------------------------------------------------------
// Acceptance / sampling helpers
// ---------------------------------------------------------------------------

use crate::cpu_ops::argmax_f32;

/// Exact greedy draft acceptance length for `logits[i]` predicting `draft[i]`.
pub fn greedy_accept_len(logits: &[Vec<f32>], draft: &[u32]) -> usize {
    let n = draft.len().min(logits.len());
    let mut l = 0usize;
    while l < n && argmax_f32(&logits[l]) == draft[l] {
        l += 1;
    }
    l
}

/// Build the exact truncated distribution used by `sample_logits` for
/// temperature > 0: `[(token_id, probability)]` sorted by logit descending,
/// already cut by top_k and nucleus top_p and normalized.
pub fn truncated_distribution(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
) -> Vec<(u32, f32)> {
    let n = logits.len();
    let inv_t = 1.0 / temperature;
    let mut idx: Vec<u32> = (0..n as u32).collect();
    idx.sort_by(|&a, &b| {
        logits[b as usize]
            .partial_cmp(&logits[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let k = if top_k == 0 || top_k >= n { n } else { top_k };
    let maxl = logits[idx[0] as usize];
    let mut probs: Vec<f64> = Vec::with_capacity(k);
    let mut sum = 0f64;
    for &i in &idx[..k] {
        let p = ((logits[i as usize] - maxl) as f64 * inv_t as f64).exp();
        probs.push(p);
        sum += p;
    }
    let mut cutoff = k;
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0f64;
        for j in 0..k {
            cum += probs[j] / sum;
            if cum >= top_p as f64 {
                cutoff = j + 1;
                break;
            }
        }
    }
    let total: f64 = probs[..cutoff].iter().sum();
    let mut out = Vec::with_capacity(cutoff);
    for j in 0..cutoff {
        out.push((idx[j], (probs[j] / total) as f32));
    }
    out
}

#[inline]
pub fn rand_f32(rng: &mut u64) -> f32 {
    let mut x = *rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng = x;
    ((x >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Lossless acceptance test for a deterministic draft token `d` at a target
/// distribution `dist`: accept with probability p(d).  Greedy (temperature<=0)
/// is the special case p(d) = 1[argmax == d].
pub fn accept_draft_greedy(logits: &[f32], draft: u32) -> bool {
    argmax_f32(logits) == draft
}

pub fn accept_draft_dist(dist: &[(u32, f32)], draft: u32, rng: &mut u64) -> bool {
    let p = dist
        .iter()
        .find(|&&(t, _)| t == draft)
        .map(|&(_, p)| p)
        .unwrap_or(0.0);
    if p >= 1.0 {
        return true;
    }
    rand_f32(rng) < p
}

/// Sample the residual correction token: target distribution conditioned on
/// `x != rejected` (normalized).  Used only after rejecting a deterministic
/// prompt-lookup draft so the overall output distribution is exactly lossless.
pub fn sample_residual(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rejected: u32,
    rng: &mut u64,
) -> u32 {
    if !(temperature > 0.0) {
        return argmax_f32(logits);
    }
    let dist = truncated_distribution(logits, temperature, top_k, top_p);
    let mut total = 0f64;
    for &(t, p) in &dist {
        if t != rejected {
            total += p as f64;
        }
    }
    if total <= 0.0 {
        return argmax_f32(logits);
    }
    let r = rand_f32(rng) as f64 * total;
    let mut cum = 0f64;
    for &(t, p) in &dist {
        if t == rejected {
            continue;
        }
        cum += p as f64;
        if r <= cum {
            return t;
        }
    }
    dist.iter()
        .rev()
        .find(|&&(t, _)| t != rejected)
        .map(|&(t, _)| t)
        .unwrap_or_else(|| argmax_f32(logits))
}

/// Standard (non-residual) sampling from the same truncated distribution.
pub fn sample_distribution(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut u64,
) -> u32 {
    if !(temperature > 0.0) {
        return argmax_f32(logits);
    }
    let dist = truncated_distribution(logits, temperature, top_k, top_p);
    let r = rand_f32(rng) as f64;
    let mut cum = 0f64;
    for &(t, p) in &dist {
        cum += p as f64;
        if r <= cum {
            return t;
        }
    }
    dist.last().map(|&(t, _)| t).unwrap_or(0)
}


// ---------------------------------------------------------------------------
// Variable-length confidence-scheduled prompt-lookup + cross-request index
// ---------------------------------------------------------------------------

/// Result of a prompt-lookup query with exact suffix n-gram length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LookupResult {
    /// Exact suffix n-gram match length (3..=8), or 0 when no match.
    pub match_len: usize,
    /// Continuation tokens available in history (up to requested max_draft).
    pub tokens: Vec<u32>,
}

/// Rolling n-gram suffix matcher that additionally reports the exact suffix
/// match length so the confidence scheduler can choose the draft length K.
pub struct VarlenMatcher {
    table: Vec<Slot>,
    history: Vec<u32>,
    next_end: usize,
}

impl Default for VarlenMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl VarlenMatcher {
    pub fn new() -> Self {
        Self {
            table: vec![Slot::default(); TABLE_SIZE],
            history: Vec::new(),
            next_end: 0,
        }
    }

    pub fn reset(&mut self) {
        self.table.fill(Slot::default());
        self.history.clear();
        self.next_end = 0;
    }

    #[inline]
    fn insert(table: &mut [Slot], tokens: &[u32], end: usize) {
        let len = end + 1;
        let max_n = MAX_N.min(len);
        for n in MIN_N..=max_n {
            let start = len - n;
            let key = ngram_key(tokens, start, n);
            let h = (key as usize) & TABLE_MASK;
            let mut placed = false;
            for probe in 0..PROBE {
                let idx = (h + probe) & TABLE_MASK;
                let slot = &mut table[idx];
                if !slot.used || slot.key == key {
                    slot.key = key;
                    slot.pos = end as u32;
                    slot.used = true;
                    placed = true;
                    break;
                }
            }
            if !placed {
                let slot = &mut table[h];
                slot.key = key;
                slot.pos = end as u32;
                slot.used = true;
            }
        }
    }

    #[inline]
    fn find(&self, tokens: &[u32], start: usize, n: usize) -> Option<usize> {
        let key = ngram_key(tokens, start, n);
        let h = (key as usize) & TABLE_MASK;
        let len = tokens.len();
        for probe in 0..PROBE {
            let slot = &self.table[(h + probe) & TABLE_MASK];
            if !slot.used {
                return None;
            }
            if slot.key == key {
                let e = slot.pos as usize;
                if e + 1 >= n && e < len {
                    let occ_start = e + 1 - n;
                    if tokens[occ_start..occ_start + n] == tokens[start..start + n] {
                        return Some(e);
                    }
                }
            }
        }
        None
    }

    /// Find the longest exact suffix match and return up to `max_draft`
    /// continuation tokens together with the match length.
    pub fn lookup(&mut self, tokens: &[u32], max_draft: usize) -> LookupResult {
        let no_match = LookupResult {
            match_len: 0,
            tokens: Vec::new(),
        };
        if tokens.len() < MIN_N + 1 {
            return no_match;
        }
        let compatible = tokens.len() >= self.history.len()
            && tokens[..self.history.len()] == self.history[..];
        if !compatible {
            self.reset();
            self.history.extend_from_slice(tokens);
        } else {
            self.history.extend_from_slice(&tokens[self.history.len()..]);
        }
        let len = tokens.len();
        if len >= MIN_N + 1 {
            while self.next_end + 2 <= len {
                let end = self.next_end;
                if end + 1 >= MIN_N {
                    Self::insert(&mut self.table, &self.history, end);
                }
                self.next_end += 1;
            }
        }
        if max_draft == 0 {
            return no_match;
        }
        for n in (MIN_N..=MAX_N.min(len)).rev() {
            let start = len - n;
            if let Some(e) = self.find(tokens, start, n) {
                let available = len - 1 - e;
                if available > 0 {
                    let k = max_draft.min(available);
                    let mut out = Vec::with_capacity(k);
                    out.extend_from_slice(&tokens[e + 1..e + 1 + k]);
                    return LookupResult {
                        match_len: n,
                        tokens: out,
                    };
                }
            }
        }
        no_match
    }
}

/// Bounded rolling cross-request token history (last 64K tokens) consulted
/// alongside the per-request matcher so tool-call XML boilerplate, file paths
/// and code idioms from previous requests can seed speculative drafts.
pub struct GlobalSuffixIndex {
    table: Vec<Slot>,
    history: Vec<u32>,
    next_end: usize,
    pub max_tokens: usize,
}

impl Default for GlobalSuffixIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalSuffixIndex {
    pub const DEFAULT_MAX_TOKENS: usize = 65_536;

    pub fn new() -> Self {
        Self {
            table: vec![Slot::default(); TABLE_SIZE],
            history: Vec::new(),
            next_end: 0,
            max_tokens: Self::DEFAULT_MAX_TOKENS,
        }
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    pub fn clear(&mut self) {
        self.table.fill(Slot::default());
        self.history.clear();
        self.next_end = 0;
    }

    fn rebuild(&mut self) {
        self.table.fill(Slot::default());
        self.next_end = 0;
        let len = self.history.len();
        while self.next_end + 2 <= len {
            let end = self.next_end;
            if end + 1 >= MIN_N {
                VarlenMatcher::insert(&mut self.table, &self.history, end);
            }
            self.next_end += 1;
        }
    }

    /// Append recent request tokens (typically prompt+completion), trimming the
    /// oldest history in chunks when the rolling 64K budget is exceeded.
    pub fn append(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        if self.history.len() + tokens.len() > self.max_tokens {
            let keep = self.max_tokens / 2;
            let mut start = 0usize;
            if self.history.len() > keep {
                start = self.history.len() - keep;
            } else if tokens.len() > keep {
                // Keep only the newest `keep` tokens from this append.
                let tstart = tokens.len() - keep;
                self.history.clear();
                self.history.extend_from_slice(&tokens[tstart..]);
                self.rebuild();
                return;
            }
            self.history.drain(..start);
            self.rebuild();
        }
        let base = self.history.len();
        self.history.extend_from_slice(tokens);
        let len = self.history.len();
        while self.next_end + 2 <= len {
            let end = self.next_end;
            if end + 1 >= MIN_N && end >= base.saturating_sub(MAX_N) {
                VarlenMatcher::insert(&mut self.table, &self.history, end);
            } else if end + 1 >= MIN_N && self.next_end == base {
                VarlenMatcher::insert(&mut self.table, &self.history, end);
            }
            self.next_end += 1;
        }
    }

    /// Read-only lookup of the longest suffix of `query` found in global
    /// history (does not mutate history or table).
    pub fn lookup(&self, query: &[u32], max_draft: usize) -> LookupResult {
        let no_match = LookupResult {
            match_len: 0,
            tokens: Vec::new(),
        };
        let qlen = query.len();
        if max_draft == 0 || qlen < MIN_N + 1 || self.history.is_empty() {
            return no_match;
        }
        let hlen = self.history.len();
        for n in (MIN_N..=MAX_N.min(qlen)).rev() {
            let qstart = qlen - n;
            let key = ngram_key(query, qstart, n);
            let h = (key as usize) & TABLE_MASK;
            for probe in 0..PROBE {
                let slot = &self.table[(h + probe) & TABLE_MASK];
                if !slot.used {
                    break;
                }
                if slot.key == key {
                    let e = slot.pos as usize;
                    if e + 1 >= n && e + 1 < hlen {
                        let occ_start = e + 1 - n;
                        if self.history[occ_start..occ_start + n]
                            == query[qstart..qstart + n]
                        {
                            let available = hlen - 1 - e;
                            if available > 0 {
                                let k = max_draft.min(available);
                                return LookupResult {
                                    match_len: n,
                                    tokens: self.history[e + 1..e + 1 + k].to_vec(),
                                };
                            }
                        }
                    }
                }
            }
        }
        no_match
    }
}

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub min_match_len: usize,
    pub min_ewma: f32,
    pub low_cap_ewma: f32,
    pub low_cap_k: usize,
    pub high_cap_ewma: f32,
    pub high_cap_k: usize,
    pub max_k: usize,
    pub ewma_alpha: f32,
    pub initial_ewma: f32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            min_match_len: 3,
            min_ewma: 0.20,
            low_cap_ewma: 0.35,
            low_cap_k: 3,
            high_cap_ewma: 0.60,
            high_cap_k: 4,
            max_k: 5,
            ewma_alpha: 0.20,
            initial_ewma: 0.75,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SchedulerStats {
    pub queries: u64,
    pub verifies: u64,
    pub skipped_low_match: u64,
    pub skipped_low_ewma: u64,
    pub skipped_short_continuation: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub skipped_repeat: u64,
    pub k_hist: [u64; 6],
}

impl SchedulerStats {
    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

pub struct ConfidenceScheduler {
    pub cfg: SchedulerConfig,
    ewma: f32,
    pub stats: SchedulerStats,
}

impl Default for ConfidenceScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl ConfidenceScheduler {
    pub fn new(cfg: SchedulerConfig) -> Self {
        let ewma = cfg.initial_ewma;
        Self {
            cfg,
            ewma,
            stats: SchedulerStats::default(),
        }
    }

    pub fn ewma(&self) -> f32 {
        self.ewma
    }

    pub fn reset(&mut self) {
        self.ewma = self.cfg.initial_ewma;
        self.stats = SchedulerStats::default();
    }

    /// Choose draft length K in {0, 2, 3, 4, 5}.
    pub fn choose_k(&mut self, match_len: usize, available: usize) -> usize {
        self.stats.queries += 1;
        let min_n = self.cfg.min_match_len;
        if match_len < min_n {
            self.stats.skipped_low_match += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        if self.ewma < self.cfg.min_ewma {
            self.stats.skipped_low_ewma += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        let base = match_len
            .saturating_sub(1)
            .clamp(2, self.cfg.max_k.max(2));
        let cap = if self.ewma >= self.cfg.high_cap_ewma {
            self.cfg.max_k
        } else if self.ewma >= self.cfg.low_cap_ewma {
            self.cfg.high_cap_k.min(self.cfg.max_k)
        } else {
            self.cfg.low_cap_k.min(self.cfg.max_k)
        };
        let mut k = base.min(cap).min(available);
        if k < 2 {
            self.stats.skipped_short_continuation += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        if !(2..=5).contains(&k) {
            k = 2;
        }
        self.stats.k_hist[k] += 1;
        k
    }

    pub fn propose(
        &mut self,
        matcher: &mut VarlenMatcher,
        hist: &[u32],
        max_lookup: usize,
    ) -> (Vec<u32>, usize) {
        let r = matcher.lookup(hist, max_lookup);
        let k = self.choose_k(r.match_len, r.tokens.len());
        if k == 0 {
            (Vec::new(), 0)
        } else {
            (r.tokens[..k].to_vec(), k)
        }
    }

    pub fn on_verify_result(&mut self, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let acc = accepted.min(drafted) as f32 / drafted as f32;
        let a = self.cfg.ewma_alpha.clamp(0.01, 1.0);
        self.ewma = (1.0 - a) * self.ewma + a * acc;
        self.stats.verifies += 1;
        self.stats.drafted += drafted as u64;
        self.stats.accepted += accepted.min(drafted) as u64;
    }
}


// ---------------------------------------------------------------------------
// Adaptive tokens/ms speculation bandit (neuralsplice #1)
// ---------------------------------------------------------------------------

/// Detect a short-period repetition loop at the tail of generated tokens.
/// Returns true when the last `3*p` tokens repeat a period `p` in `1..=8`.
pub fn repetition_loop_veto(tail: &[u32]) -> bool {
    let len = tail.len();
    let max_p = 8usize.min(len / 3);
    for p in 1..=max_p {
        let start = len - 3 * p;
        let mut ok = true;
        for i in 0..p {
            let a = tail[start + i];
            if tail[start + p + i] != a || tail[start + 2 * p + i] != a {
                ok = false;
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

/// Maximum allowed draft length K for an exact suffix match length.
#[inline]
pub fn cap_for_match(match_len: usize) -> usize {
    match match_len {
        0..=2 => 0,
        3 => 3,
        4..=5 => 4,
        _ => 5,
    }
}

/// Adaptive `tokens/ms` speculative bandit with exponential backoff,
/// repetition-loop veto and JSON calibration persistence.
pub struct SpecBandit {
    pub cfg: SchedulerConfig,
    /// Discounted EWMA round wall time in milliseconds for K = 0..=5.
    pub round_ms: [f32; 6],
    /// Discounted EWMA useful tokens emitted per millisecond for K = 0..=5.
    pub tok_per_ms: [f32; 6],
    pub stats: SchedulerStats,
    alpha: f32,
    consecutive_zero: u32,
    backoff_remaining: u64,
    backoff_next: u32,
    calib_path: Option<std::path::PathBuf>,
    dirty: bool,
    last_save: Option<std::time::Instant>,
    updates_since_save: u32,
}

impl SpecBandit {
    pub fn new(max_k: usize) -> Self {
        let cfg = SchedulerConfig {
            max_k: max_k.clamp(1, 5),
            ..Default::default()
        };
        let mut s = Self {
            cfg,
            round_ms: [30.0; 6],
            tok_per_ms: [0.0; 6],
            stats: SchedulerStats::default(),
            alpha: 0.25,
            consecutive_zero: 0,
            backoff_remaining: 0,
            backoff_next: 1,
            calib_path: None,
            dirty: false,
            last_save: None,
            updates_since_save: 0,
        };
        s.init_priors();
        s
    }

    fn init_priors(&mut self) {
        // Fresh prior: verify with K drafts costs ~6% more per draft, and
        // draft acceptance is assumed high until measured otherwise.
        if !self.round_ms[0].is_finite() || self.round_ms[0] <= 0.0 {
            self.round_ms[0] = 30.0;
        }
        let base_ms = self.round_ms[0];
        for k in 1..=5 {
            self.round_ms[k] = base_ms * (1.0 + 0.06 * k as f32);
        }
        self.tok_per_ms_from_round_ms();
    }

    fn tok_per_ms_from_round_ms(&mut self) {
        let ms0 = self.round_ms[0].max(0.001);
        self.tok_per_ms[0] = 1.0 / ms0;
        for k in 1..=5 {
            let ms = self.round_ms[k].max(0.001);
            self.tok_per_ms[k] = (1.0 + 0.75 * k as f32) / ms;
        }
    }

    /// Default persistence path: `$HOME/.cache/nemotron-npu/spec_calib.json`.
    pub fn default_calib_path() -> Option<std::path::PathBuf> {
        let home = std::env::var_os("HOME")?;
        Some(
            std::path::PathBuf::from(home)
                .join(".cache")
                .join("nemotron-npu")
                .join("spec_calib.json"),
        )
    }

    pub fn with_calib_path(mut self, path: std::path::PathBuf) -> Self {
        self.calib_path = Some(path);
        self
    }

    /// Load `round_ms[0..=5]` JSON calibration; errors are ignored.
    pub fn load_calibration(&mut self) -> bool {
        let path = match &self.calib_path {
            Some(p) => p.clone(),
            None => return false,
        };
        let txt = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(_) => return false,
        };
        let v = match crate::json::parse_str(&txt) {
            Ok(v) => v,
            Err(_) => return false,
        };
        let arr = match v.get("round_ms").and_then(|x| x.as_arr()) {
            Some(a) => a,
            None => return false,
        };
        let mut loaded = [0f32; 6];
        let mut n = 0usize;
        for x in arr.iter().take(6) {
            match x.as_f64() {
                Some(f) if f.is_finite() && f > 0.0 && f < 1e6 => {
                    loaded[n] = f as f32;
                    n += 1;
                }
                _ => return false,
            }
        }
        if n != 6 {
            return false;
        }
        self.round_ms = loaded;
        self.tok_per_ms_from_round_ms();
        self.dirty = false;
        true
    }

    /// Persist `round_ms[0..=5]` as plain JSON; errors are ignored.
    pub fn save_calibration(&mut self) -> bool {
        let path = match &self.calib_path {
            Some(p) => p.clone(),
            None => return false,
        };
        if let Some(parent) = path.parent() {
            if std::fs::create_dir_all(parent).is_err() {
                return false;
            }
        }
        let arr = self
            .round_ms
            .iter()
            .map(|&x| crate::json::JsonValue::Number(if x.is_finite() && x > 0.0 { x as f64 } else { 0.0 }))
            .collect();
        let obj = crate::json::JsonValue::Object(vec![
            ("version".into(), crate::json::JsonValue::Number(1.0)),
            ("round_ms".into(), crate::json::JsonValue::Array(arr)),
        ]);
        let mut txt = obj.to_json_string();
        txt.push('\n');
        let tmp = path.with_extension("json.tmp");
        let ok = std::fs::write(&tmp, txt.as_bytes()).is_ok()
            && std::fs::rename(&tmp, &path).is_ok();
        if ok {
            self.dirty = false;
            self.updates_since_save = 0;
            self.last_save = Some(std::time::Instant::now());
        }
        ok
    }

    fn maybe_save(&mut self) {
        if !self.dirty || self.calib_path.is_none() {
            return;
        }
        let due = self.updates_since_save >= 16
            || self
                .last_save
                .map_or(true, |t| t.elapsed().as_secs_f32() >= 1.0);
        if due {
            self.save_calibration();
        }
    }

    fn reset_backoff(&mut self) {
        self.consecutive_zero = 0;
        self.backoff_remaining = 0;
        self.backoff_next = 1;
    }

    /// Choose speculative draft length K in 0..=5.
    pub fn choose_k(&mut self, match_len: usize, available: usize, generated_tail: &[u32]) -> usize {
        self.stats.queries += 1;
        if repetition_loop_veto(generated_tail) {
            self.stats.skipped_repeat += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        if match_len < self.cfg.min_match_len || available == 0 {
            self.stats.skipped_low_match += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        if match_len >= 6 {
            // Strong suffix match: clear any backoff and probe immediately.
            self.reset_backoff();
        }
        if self.backoff_remaining > 0 {
            self.backoff_remaining -= 1;
            self.stats.skipped_low_ewma += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        let cap = cap_for_match(match_len).min(self.cfg.max_k).min(5);
        let limit = cap.min(available);
        if limit == 0 {
            self.stats.skipped_short_continuation += 1;
            self.stats.k_hist[0] += 1;
            return 0;
        }
        let base_rate = self.tok_per_ms[0];
        let mut best_k = 0usize;
        let mut best_rate = base_rate;
        for k in 1..=limit {
            let r = self.tok_per_ms[k];
            if r > best_rate {
                best_rate = r;
                best_k = k;
            }
        }
        if best_k == 0 {
            self.stats.k_hist[0] += 1;
            return 0;
        }
        self.stats.k_hist[best_k] += 1;
        best_k
    }

    /// Record a plain M=1 decode step (baseline K=0 observation).
    pub fn on_decode(&mut self, secs: f64) {
        let ms = (secs * 1000.0).max(0.001) as f32;
        let a = self.alpha;
        self.round_ms[0] = (1.0 - a) * self.round_ms[0] + a * ms;
        self.tok_per_ms[0] = (1.0 - a) * self.tok_per_ms[0] + a * (1.0 / ms);
        self.updates_since_save += 1;
        self.dirty = true;
        self.maybe_save();
    }

    /// Record one verify round with draft length `k`, `accepted` draft tokens
    /// and wall time `ms`.
    pub fn on_verify(&mut self, k: usize, accepted: usize, ms: f64) {
        if k == 0 || k > 5 {
            return;
        }
        let dur = ms.max(0.001) as f32;
        let acc = accepted.min(k);
        let emitted = 1.0 + acc as f32;
        let a = self.alpha;
        self.round_ms[k] = (1.0 - a) * self.round_ms[k] + a * dur;
        self.tok_per_ms[k] = (1.0 - a) * self.tok_per_ms[k] + a * (emitted / dur);
        self.stats.verifies += 1;
        self.stats.drafted += k as u64;
        self.stats.accepted += acc as u64;
        if acc > 0 {
            self.reset_backoff();
        } else {
            self.consecutive_zero += 1;
            if self.consecutive_zero >= 2 {
                self.backoff_remaining = self.backoff_next as u64;
                self.backoff_next = (self.backoff_next * 2).min(32);
                self.consecutive_zero = 0;
            }
        }
        self.updates_since_save += 1;
        self.dirty = true;
        self.maybe_save();
    }
}

impl Drop for SpecBandit {
    fn drop(&mut self) {
        if self.dirty && self.calib_path.is_some() {
            self.save_calibration();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matcher_finds_longest_suffix_continuation() {
        let mut m = PromptLookupMatcher::new();
        // Repeated snippet "1 2 3 4 5 6 7 8" followed by "9 10".
        let mut hist: Vec<u32> = vec![11, 12, 13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        // Current suffix "1..8" at end; history already contains the full
        // 8-gram occurrence with 9,10 continuation.
        hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let draft = m.lookup(&hist, 3);
        // Overlapping occurrence continuation: after 9,10 the repeated
        // pattern continues into the suffix start (1).
        assert_eq!(draft, vec![9, 10, 1]);
        let draft2 = m.lookup(&hist, 2);
        assert_eq!(draft2, vec![9, 10]);
    }

    #[test]
    fn matcher_incremental_matches_rebuild() {
        let seq: Vec<u32> = (0..40).map(|i| (i % 7) as u32).collect();
        let mut m = PromptLookupMatcher::new();
        let mut d1 = Vec::new();
        for end in 4..=seq.len() {
            d1 = m.lookup(&seq[..end], 3);
        }
        let mut fresh = PromptLookupMatcher::new();
        let d2 = fresh.lookup(&seq, 3);
        assert_eq!(d1, d2);
    }

    #[test]
    fn matcher_respects_max_draft_and_available() {
        let mut m = PromptLookupMatcher::new();
        let hist = vec![5, 6, 7, 5, 6, 7, 5, 6, 7];
        // For suffix 5,6,7 at end, the stored occurrence ending at index 5
        // has continuation [5,6,7] (available 3).
        let d = m.lookup(&hist, 2);
        assert_eq!(d.len(), 2);
        assert_eq!(d, vec![5, 6]);
    }

    #[test]
    fn greedy_accept_prefix() {
        let mk = |best: usize| {
            let mut v = vec![-1.0f32; 8];
            v[best] = 1.0;
            v
        };
        let logits = vec![mk(3), mk(4), mk(2)];
        assert_eq!(greedy_accept_len(&logits, &[3, 4, 5]), 2);
        assert_eq!(greedy_accept_len(&logits, &[3, 4, 2]), 3);
    }

    #[test]
    fn varlen_matcher_and_scheduler_ramp_to_k5() {
        let mut m = VarlenMatcher::new();
        let mut hist: Vec<u32> = vec![11, 12, 13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        hist.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let r = m.lookup(&hist, 5);
        assert_eq!(r.match_len, 8);
        assert_eq!(r.tokens, vec![9, 10, 1, 2, 3]);
        let mut s = ConfidenceScheduler::default();
        assert_eq!(s.choose_k(0, 0), 0);
        assert_eq!(s.choose_k(2, 5), 0);
        assert_eq!(s.choose_k(3, 5), 2);
        assert_eq!(s.choose_k(4, 5), 3);
        assert_eq!(s.choose_k(5, 5), 4);
        assert_eq!(s.choose_k(6, 5), 5);
        for _ in 0..40 {
            s.on_verify_result(5, 0);
        }
        assert_eq!(s.choose_k(8, 5), 0);
    }

    #[test]
    fn global_suffix_index_cross_request_lookup_and_bound() {
        let mut idx = GlobalSuffixIndex::new();
        let prev = vec![14u32, 90, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15];
        idx.append(&prev);
        let query = vec![100, 1, 2, 3, 4, 5, 6, 7, 8];
        let r = idx.lookup(&query, 3);
        assert_eq!(r.match_len, 8);
        assert_eq!(r.tokens, vec![9, 10, 15]);
        // Rolling history stays bounded.
        let big: Vec<u32> = (0..idx.max_tokens + 10_000).map(|i| (i % 7919) as u32 + 100).collect();
        idx.append(&big);
        assert!(idx.len() <= idx.max_tokens);
        let _ = idx.lookup(&query, 3);
    }

    #[test]
    fn residual_sampling_distribution_sums_properly() {
        let mut logits = vec![0.0f32; 6];
        logits[2] = 2.0;
        let mut rng = 12345u64;
        for _ in 0..64 {
            let t = sample_residual(&logits, 1.0, 0, 1.0, 2, &mut rng);
            assert_ne!(t, 2);
        }
        let mut rng2 = 99u64;
        let mut counts = [0usize; 6];
        for _ in 0..6000 {
            let t = sample_distribution(&logits, 1.0, 0, 1.0, &mut rng2) as usize;
            counts[t] += 1;
        }
        // token 2 has highest probability (e^2 / (e^2 + 5)).
        assert!(counts[2] > 3500 && counts[2] < 5000);
    }
    #[test]
    fn spec_bandit_caps_respect_match_len_and_available() {
        let mut b = SpecBandit::new(5);
        let tail = [10u32, 11, 12, 13, 14, 15];
        assert_eq!(b.choose_k(0, 5, &tail), 0);
        assert_eq!(b.choose_k(2, 5, &tail), 0);
        let k3 = b.choose_k(3, 5, &tail);
        assert!((1..=3).contains(&k3), "match_len=3 k={k3}");
        let k4 = b.choose_k(4, 5, &tail);
        assert!((1..=4).contains(&k4), "match_len=4 k={k4}");
        let k5 = b.choose_k(5, 5, &tail);
        assert!((1..=4).contains(&k5), "match_len=5 k={k5}");
        let k6 = b.choose_k(8, 5, &tail);
        assert!((1..=5).contains(&k6), "match_len=8 k={k6}");
        assert_eq!(b.choose_k(8, 2, &tail), 2);
        assert_eq!(b.choose_k(8, 0, &tail), 0);
    }

    #[test]
    fn spec_bandit_exponential_backoff_and_reset() {
        let mut b = SpecBandit::new(5);
        let tail = [1u32, 2, 3, 4, 5, 6];
        // Force a low-cost K=5 prior so the bandit wants to speculate.
        b.tok_per_ms[0] = 0.03;
        b.tok_per_ms[5] = 0.12;
        let mut gaps = Vec::new();
        // Probe rounds with medium (match_len=4) matches; observe 1,2,4,8,16,32
        // consecutive skipped choices in each exponential backoff stage.
        for cycle in 0..6u32 {
            let k = b.choose_k(4, 5, &tail);
            assert!(k > 0, "expected probe after backoff cycle {cycle}");
            b.on_verify(k, 0, 30.0);
            let k2 = b.choose_k(4, 5, &tail);
            assert!(k2 > 0, "expected second probe cycle {cycle}");
            b.on_verify(k2, 0, 30.0);
            let mut skipped = 0usize;
            loop {
                let kk = b.choose_k(4, 5, &tail);
                if kk == 0 {
                    skipped += 1;
                    if skipped > 40 {
                        break;
                    }
                } else {
                    break;
                }
            }
            gaps.push(skipped);
            assert_eq!(skipped, 1usize << cycle, "backoff cycle {cycle}");
        }
        // An accept resets backoff immediately.
        let mut b2 = SpecBandit::new(5);
        b2.tok_per_ms[0] = 0.03;
        b2.tok_per_ms[5] = 0.12;
        for _ in 0..2 {
            let k = b2.choose_k(4, 5, &tail);
            b2.on_verify(k.max(1), 0, 30.0);
        }
        assert_eq!(b2.choose_k(4, 5, &tail), 0);
        assert!(b2.choose_k(4, 5, &tail) > 0);
        let k = b2.choose_k(4, 5, &tail).max(1);
        b2.on_verify(k, k, 30.0);
        assert!(b2.choose_k(4, 5, &tail) > 0);
        // Strong match (>=6) clears backoff immediately.
        let mut b3 = SpecBandit::new(5);
        b3.tok_per_ms[0] = 0.03;
        b3.tok_per_ms[5] = 0.12;
        for _ in 0..2 {
            let k = b3.choose_k(4, 5, &tail);
            b3.on_verify(k.max(1), 0, 30.0);
        }
        assert_eq!(b3.choose_k(4, 5, &tail), 0);
        assert!(b3.choose_k(8, 5, &tail) > 0);
    }

    #[test]
    fn spec_bandit_repetition_loop_veto() {
        assert!(repetition_loop_veto(&[1, 2, 3, 1, 2, 3, 1, 2, 3]));
        assert!(repetition_loop_veto(&[9, 7, 7, 7, 7]));
        assert!(repetition_loop_veto(&[0, 5, 4, 3, 5, 4, 3, 5, 4, 3]));
        assert!(!repetition_loop_veto(&[1, 2, 3, 4, 5, 6]));
        assert!(!repetition_loop_veto(&[1, 2, 1, 2, 3, 4]));
        let mut b = SpecBandit::new(5);
        assert_eq!(b.choose_k(8, 5, &[1, 2, 3, 1, 2, 3, 1, 2, 3]), 0);
        assert_eq!(b.stats.skipped_repeat, 1);
    }

    #[test]
    fn spec_bandit_calibration_persists_round_ms_json() {
        let mut p = std::env::temp_dir();
        p.push(format!("nemotron_spec_calib_test_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let mut b = SpecBandit::new(5).with_calib_path(p.clone());
        b.round_ms = [12.5, 14.0, 15.5, 17.0, 18.5, 20.0];
        assert!(b.save_calibration());
        let txt = std::fs::read_to_string(&p).unwrap();
        assert!(txt.contains("\"round_ms\""));
        let mut b2 = SpecBandit::new(5).with_calib_path(p.clone());
        assert!(b2.load_calibration());
        for k in 0..=5 {
            assert!((b2.round_ms[k] - b.round_ms[k]).abs() < 1e-4, "k={k}");
        }
        assert!(b2.tok_per_ms[0] > 0.0);
        // Corrupted calibration is ignored gracefully.
        std::fs::write(&p, b"not json").unwrap();
        let mut b3 = SpecBandit::new(5).with_calib_path(p.clone());
        assert!(!b3.load_calibration());
        assert_eq!(b3.round_ms[0], 30.0);
        let _ = std::fs::remove_file(&p);
    }

}
