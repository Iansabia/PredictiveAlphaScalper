use pyo3::prelude::*;
use std::collections::VecDeque;
use std::sync::Mutex;

/// Rust-based HFT Engine for Microsecond Latency
#[pyclass]
struct RustEngine {
    window_size: usize,
    ofi_history: Mutex<VecDeque<f64>>,
    z_threshold: f64,
}

#[pymethods]
impl RustEngine {
    #[new]
    fn new(window_size: usize, z_threshold: f64) -> Self {
        RustEngine {
            window_size,
            ofi_history: Mutex::new(VecDeque::with_capacity(window_size)),
            z_threshold,
        }
    }

    /// Process a new Quote tick and return a trading signal
    /// Returns: 0 (No Signal), 1 (Buy), -1 (Sell)
    fn process_quote(&self, bid_size: f64, ask_size: f64) -> i32 {
        let total_size = bid_size + ask_size;
        if total_size <= 0.0 {
            return 0;
        }

        // 1. Calculate Imbalance (Microsecond operation)
        let imbalance = (bid_size - ask_size) / total_size;

        // 2. Update History (Thread-safe)
        let mut history = self.ofi_history.lock().unwrap();
        if history.len() >= self.window_size {
            history.pop_front();
        }
        history.push_back(imbalance);

        // 3. Calculate Z-Score Manually (O(N) but N=50 is tiny)
        if history.len() >= self.window_size {
            let n = history.len() as f64;
            let sum: f64 = history.iter().sum();
            let mean = sum / n;

            let variance: f64 = history.iter().map(|&x| {
                let diff = mean - x;
                diff * diff
            }).sum::<f64>() / n;
            
            let std = variance.sqrt();

            if std > 0.0001 {
                let current_ofi = history.back().unwrap();
                let z_score = (current_ofi - mean) / std;

                if z_score > self.z_threshold {
                    return 1; // Signal BUY
                } else if z_score < -self.z_threshold {
                    return -1; // Signal SELL
                }
            }
        }

        0 // No Signal
    }

    /// Get current Z-Score for dashboard display
    fn get_metrics(&self) -> (f64, f64) {
        let history = self.ofi_history.lock().unwrap();
         if history.len() >= self.window_size {
            let n = history.len() as f64;
            let sum: f64 = history.iter().sum();
            let mean = sum / n;
            let variance: f64 = history.iter().map(|&x| (mean - x).powi(2)).sum::<f64>() / n;
            let std = variance.sqrt();

            if std > 0.0001 {
                let current = history.back().unwrap_or(&0.0);
                let z = (current - mean) / std;
                return (*current, z);
            }
         }
         (0.0, 0.0)
    }
}

/// A Python module implemented in Rust.
#[pymodule]
fn alpha_core(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustEngine>()?;
    Ok(())
}
