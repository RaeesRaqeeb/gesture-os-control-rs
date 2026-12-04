//! 1€ (One-Euro) filter — Casiez, Roussel & Vogel, CHI 2012.

fn smoothing_factor(time_elapsed: f64, cutoff_hz: f64) -> f64 {
    let r = 2.0 * std::f64::consts::PI * cutoff_hz * time_elapsed;
    r / (r + 1.0)
}

#[derive(Debug, Clone)]
struct LowPassFilter {
    alpha: f64,
    filtered: Option<f64>,
}

impl LowPassFilter {
    fn new() -> Self {
        Self {
            alpha: 1.0,
            filtered: None,
        }
    }

    fn set_alpha(&mut self, alpha: f64) {
        self.alpha = alpha.clamp(f64::EPSILON, 1.0);
    }

    fn filter(&mut self, value: f64, alpha: Option<f64>) -> f64 {
        if let Some(a) = alpha {
            self.set_alpha(a);
        }
        let out = match self.filtered {
            None => value,
            Some(prev) => self.alpha * value + (1.0 - self.alpha) * prev,
        };
        self.filtered = Some(out);
        out
    }

    fn reset(&mut self) {
        self.filtered = None;
    }
}

#[derive(Debug, Clone)]
pub struct OneEuroFilter {
    pub min_cutoff: f64,
    pub beta: f64,
    pub d_cutoff: f64,
    freq: f64,
    x: LowPassFilter,
    dx: LowPassFilter,
    t_prev: Option<f64>,
}

impl OneEuroFilter {
    pub fn new(min_cutoff: f64, beta: f64, d_cutoff: f64) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            freq: 30.0,
            x: LowPassFilter::new(),
            dx: LowPassFilter::new(),
            t_prev: None,
        }
    }

    pub fn reset(&mut self) {
        self.x.reset();
        self.dx.reset();
        self.t_prev = None;
        self.freq = 30.0;
    }

    pub fn filter(&mut self, value: f64, timestamp: f64) -> f64 {
        if let Some(t0) = self.t_prev {
            let te = (timestamp - t0).max(1e-6);
            self.freq = 1.0 / te;
            let ed = if self.x.filtered.is_some() {
                (value - self.x.filtered.unwrap()) * self.freq
            } else {
                0.0
            };
            let ted = te;
            let ad = smoothing_factor(ted, self.d_cutoff);
            let filtered_dx = self.dx.filter(ed, Some(ad));
            let cutoff = self.min_cutoff + self.beta * filtered_dx.abs();
            let a = smoothing_factor(te, cutoff);
            let out = self.x.filter(value, Some(a));
            self.t_prev = Some(timestamp);
            out
        } else {
            self.t_prev = Some(timestamp);
            self.x.filter(value, Some(1.0))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_euro_passes_constant() {
        let mut f = OneEuroFilter::new(1.0, 0.0, 1.0);
        let a = f.filter(10.0, 0.0);
        let b = f.filter(10.0, 1.0 / 30.0);
        assert!((a - 10.0).abs() < 1e-9);
        assert!((b - 10.0).abs() < 1e-6);
    }
}
