// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Token selection. Temperature sampling reproduces `std::mt19937_64` and the libstdc++
//! `std::discrete_distribution` algorithm, so seeded runs match the C++ runtime.

use crate::kernels::argmax;

/// 64-bit Mersenne Twister (MT19937-64).
#[derive(Clone, Debug)]
pub struct Mt19937_64 {
    mt: Box<[u64; 312]>,
    index: usize,
}

const N: usize = 312;
const M: usize = 156;
const UPPER: u64 = !0u64 << 31;
const LOWER: u64 = !UPPER;
const MATRIX: u64 = 0xb502_6f5a_a966_19e9;

impl Mt19937_64 {
    pub fn new(seed: u64) -> Self {
        let mut mt = Box::new([0u64; N]);
        mt[0] = seed;
        for i in 1..N {
            mt[i] = 6_364_136_223_846_793_005u64.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 62)).wrapping_add(i as u64);
        }
        Self { mt, index: N }
    }

    fn twist(&mut self) {
        let mt = &mut self.mt;
        let mix = |y: u64| (y >> 1) ^ if y & 1 != 0 { MATRIX } else { 0 };
        for k in 0..N - M {
            let y = (mt[k] & UPPER) | (mt[k + 1] & LOWER);
            mt[k] = mt[k + M] ^ mix(y);
        }
        for k in N - M..N - 1 {
            let y = (mt[k] & UPPER) | (mt[k + 1] & LOWER);
            mt[k] = mt[k + M - N] ^ mix(y);
        }
        let y = (mt[N - 1] & UPPER) | (mt[0] & LOWER);
        mt[N - 1] = mt[M - 1] ^ mix(y);
        self.index = 0;
    }

    pub fn next_u64(&mut self) -> u64 {
        if self.index >= N {
            self.twist();
        }
        let mut z = self.mt[self.index];
        self.index += 1;
        z ^= (z >> 29) & 0x5555_5555_5555_5555;
        z ^= (z << 17) & 0x71d6_7fff_eda6_0000;
        z ^= (z << 37) & 0xfff7_eee0_0000_0000;
        z ^ (z >> 43)
    }

    /// `std::generate_canonical<double, 53>`: one draw scaled by 2^-64, kept below one.
    pub fn canonical(&mut self) -> f64 {
        let r = self.next_u64() as f64 / 18_446_744_073_709_551_616.0;
        if r >= 1.0 { 1.0f64.next_down() } else { r }
    }
}

std::thread_local! {
    /// Sampling weights, reused across tokens (a vocabulary of f64 per draw).
    static WEIGHTS: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Greedy for `temperature == 0`, else a draw from `softmax(logits / temperature)`.
pub fn sample(logits: &[f32], temperature: f32, rng: &mut Mt19937_64) -> usize {
    let best = argmax(logits);
    if temperature == 0.0 {
        return best;
    }
    let high = f64::from(logits[best]);
    let t = f64::from(temperature);
    WEIGHTS.with_borrow_mut(|weights| {
        weights.clear();
        weights.extend(logits.iter().map(|&x| ((f64::from(x) - high) / t).exp()));
        discrete(weights, rng)
    })
}

/// libstdc++ `discrete_distribution<int>(weights)(rng)`: cumulative probabilities
/// `w[i] / total` summed in order, the last forced to 1, and the first index whose
/// cumulative value is not below one canonical draw. The scan stops at that index.
pub fn discrete(weights: &[f64], rng: &mut Mt19937_64) -> usize {
    if weights.len() < 2 {
        return 0;
    }
    let total = weights.iter().fold(0.0f64, |s, &w| s + w);
    let u = rng.canonical();
    let last = weights.len() - 1;
    let mut running = 0.0f64;
    for (i, &w) in weights.iter().enumerate() {
        let p = w / total;
        running = if i == 0 { p } else { running + p };
        if i == last || running >= u {
            return i;
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_64_reference_output() {
        // C++11 [rand.predef]: the 10000th output of a default-constructed mt19937_64.
        let mut rng = Mt19937_64::new(5489);
        for _ in 0..9999 {
            rng.next_u64();
        }
        assert_eq!(rng.next_u64(), 9_981_545_732_273_789_042);
    }

    #[test]
    fn streaming_draws_equal_the_cumulative_table() {
        // The table form of libstdc++: build every cumulative value, then binary search.
        fn table(weights: &[f64], rng: &mut Mt19937_64) -> usize {
            let total = weights.iter().fold(0.0f64, |s, &w| s + w);
            let mut cumulative = Vec::new();
            let mut running = 0.0f64;
            for (i, &w) in weights.iter().enumerate() {
                running = if i == 0 { w / total } else { running + w / total };
                cumulative.push(running);
            }
            *cumulative.last_mut().unwrap() = 1.0;
            let u = rng.canonical();
            cumulative.partition_point(|&c| c < u)
        }
        let weights: Vec<f64> = (0..5000).map(|i| ((i * 7919 % 1000) as f64 / 97.0).exp()).collect();
        let (mut a, mut b) = (Mt19937_64::new(7), Mt19937_64::new(7));
        for _ in 0..2000 {
            assert_eq!(discrete(&weights, &mut a), table(&weights, &mut b));
        }
    }

    #[test]
    fn greedy_and_degenerate_draws() {
        let mut rng = Mt19937_64::new(0);
        assert_eq!(sample(&[0.0, 2.0, 2.0], 0.0, &mut rng), 1);
        assert_eq!(discrete(&[1.0], &mut rng), 0);
        assert_eq!(discrete(&[0.0, 1.0, 0.0], &mut rng), 1);
    }
}
