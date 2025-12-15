use pyo3::prelude::*;
use std::collections::VecDeque;
use std::sync::Mutex;

// ============================================================================
// VPIN CALCULATOR
// Volume-Synchronized Probability of Informed Trading
//
// VPIN measures the imbalance between buy and sell volume, normalized by total
// volume. It predicts large price movements and flash crashes.
//
// Key insight: When VPIN > 0.7, informed traders are likely active
// Reference: Easley, Lopez de Prado, O'Hara (2011)
// ============================================================================

#[pyclass]
struct VPINCalculator {
    bucket_size: f64,          // Volume per bucket (e.g., 1000 contracts)
    num_buckets: usize,        // Number of buckets for calculation (typically 50)
    buy_volume: Mutex<VecDeque<f64>>,   // Buy volume per bucket
    sell_volume: Mutex<VecDeque<f64>>,  // Sell volume per bucket
    current_buy: Mutex<f64>,   // Accumulating buy volume in current bucket
    current_sell: Mutex<f64>,  // Accumulating sell volume in current bucket
    current_volume: Mutex<f64>, // Total volume in current bucket
}

#[pymethods]
impl VPINCalculator {
    #[new]
    fn new(bucket_size: f64, num_buckets: usize) -> Self {
        VPINCalculator {
            bucket_size,
            num_buckets,
            buy_volume: Mutex::new(VecDeque::with_capacity(num_buckets)),
            sell_volume: Mutex::new(VecDeque::with_capacity(num_buckets)),
            current_buy: Mutex::new(0.0),
            current_sell: Mutex::new(0.0),
            current_volume: Mutex::new(0.0),
        }
    }

    /// Process a trade and update VPIN calculation
    ///
    /// Args:
    ///     price: Trade price
    ///     volume: Trade volume
    ///     is_buy: True if buyer-initiated (trade at ask), False if seller-initiated
    ///
    /// Returns:
    ///     Current VPIN value (0.0 to 1.0), or -1.0 if not enough data
    fn process_trade(&self, _price: f64, volume: f64, is_buy: bool) -> f64 {
        let mut buy_vol = self.buy_volume.lock().unwrap();
        let mut sell_vol = self.sell_volume.lock().unwrap();
        let mut cur_buy = self.current_buy.lock().unwrap();
        let mut cur_sell = self.current_sell.lock().unwrap();
        let mut cur_vol = self.current_volume.lock().unwrap();

        // Classify trade direction and accumulate
        if is_buy {
            *cur_buy += volume;
        } else {
            *cur_sell += volume;
        }
        *cur_vol += volume;

        // Check if bucket is full
        if *cur_vol >= self.bucket_size {
            // Store bucket and start new one
            if buy_vol.len() >= self.num_buckets {
                buy_vol.pop_front();
                sell_vol.pop_front();
            }
            buy_vol.push_back(*cur_buy);
            sell_vol.push_back(*cur_sell);

            // Reset current bucket
            *cur_buy = 0.0;
            *cur_sell = 0.0;
            *cur_vol = 0.0;
        }

        // Calculate VPIN if we have enough buckets
        if buy_vol.len() >= self.num_buckets {
            let total_buy: f64 = buy_vol.iter().sum();
            let total_sell: f64 = sell_vol.iter().sum();
            let total_volume = total_buy + total_sell;

            if total_volume > 0.0 {
                // VPIN = |Buy - Sell| / Total
                let vpin = (total_buy - total_sell).abs() / total_volume;
                return vpin;
            }
        }

        -1.0  // Not enough data
    }

    /// Get current VPIN value
    fn get_vpin(&self) -> f64 {
        let buy_vol = self.buy_volume.lock().unwrap();
        let sell_vol = self.sell_volume.lock().unwrap();

        if buy_vol.len() >= self.num_buckets {
            let total_buy: f64 = buy_vol.iter().sum();
            let total_sell: f64 = sell_vol.iter().sum();
            let total = total_buy + total_sell;

            if total > 0.0 {
                return (total_buy - total_sell).abs() / total;
            }
        }
        -1.0
    }

    /// Get VPIN signal
    /// Returns: 0 (normal), 1 (high informed trading), -1 (not enough data)
    fn get_signal(&self, threshold: f64) -> i32 {
        let vpin = self.get_vpin();
        if vpin < 0.0 {
            return -1;  // Not enough data
        }
        if vpin > threshold {
            return 1;   // High informed trading - caution!
        }
        0  // Normal
    }

    /// Get buy/sell imbalance direction
    /// Returns: 1 (buy pressure), -1 (sell pressure), 0 (neutral)
    fn get_flow_direction(&self) -> i32 {
        let buy_vol = self.buy_volume.lock().unwrap();
        let sell_vol = self.sell_volume.lock().unwrap();

        if buy_vol.len() < self.num_buckets {
            return 0;
        }

        let total_buy: f64 = buy_vol.iter().sum();
        let total_sell: f64 = sell_vol.iter().sum();

        if total_buy > total_sell * 1.1 {
            return 1;  // Buy pressure
        } else if total_sell > total_buy * 1.1 {
            return -1;  // Sell pressure
        }
        0  // Neutral
    }
}


// ============================================================================
// KYLE'S LAMBDA CALCULATOR
// Market Impact Measurement
//
// Lambda measures how much price moves per unit of order flow imbalance.
// High Lambda = illiquid market, trades have big impact
// Low Lambda = liquid market, can trade larger size
//
// Reference: Kyle (1985) - Continuous Auctions and Insider Trading
// ============================================================================

#[pyclass]
struct KyleLambdaCalculator {
    window_size: usize,
    price_changes: Mutex<VecDeque<f64>>,
    order_imbalances: Mutex<VecDeque<f64>>,
    last_price: Mutex<f64>,
}

// Private implementation for KyleLambdaCalculator
impl KyleLambdaCalculator {
    fn calculate_lambda_internal(prices: &VecDeque<f64>, imbalances: &VecDeque<f64>) -> f64 {
        if prices.len() < 10 {
            return 0.0;
        }

        let n = prices.len() as f64;

        // Calculate means
        let mean_p: f64 = prices.iter().sum::<f64>() / n;
        let mean_oi: f64 = imbalances.iter().sum::<f64>() / n;

        // Calculate covariance and variance
        let mut cov = 0.0;
        let mut var_oi = 0.0;

        for i in 0..prices.len() {
            let dp = prices[i] - mean_p;
            let doi = imbalances[i] - mean_oi;
            cov += dp * doi;
            var_oi += doi * doi;
        }

        // Lambda = Cov(ΔP, OI) / Var(OI)
        if var_oi > 1e-10 {
            cov / var_oi
        } else {
            0.0
        }
    }
}

#[pymethods]
impl KyleLambdaCalculator {
    #[new]
    fn new(window_size: usize) -> Self {
        KyleLambdaCalculator {
            window_size,
            price_changes: Mutex::new(VecDeque::with_capacity(window_size)),
            order_imbalances: Mutex::new(VecDeque::with_capacity(window_size)),
            last_price: Mutex::new(0.0),
        }
    }

    /// Process a quote update
    ///
    /// Args:
    ///     mid_price: Current mid price
    ///     buy_volume: Volume at bid (or buyer-initiated)
    ///     sell_volume: Volume at ask (or seller-initiated)
    ///
    /// Returns:
    ///     Current Kyle's Lambda estimate
    fn process_quote(&self, mid_price: f64, buy_volume: f64, sell_volume: f64) -> f64 {
        let mut price_changes = self.price_changes.lock().unwrap();
        let mut imbalances = self.order_imbalances.lock().unwrap();
        let mut last = self.last_price.lock().unwrap();

        // Calculate price change
        let price_change = if *last > 0.0 {
            (mid_price - *last) / *last
        } else {
            0.0
        };
        *last = mid_price;

        // Calculate order imbalance
        let total = buy_volume + sell_volume;
        let imbalance = if total > 0.0 {
            (buy_volume - sell_volume) / total
        } else {
            0.0
        };

        // Store in history
        if price_changes.len() >= self.window_size {
            price_changes.pop_front();
            imbalances.pop_front();
        }
        price_changes.push_back(price_change);
        imbalances.push_back(imbalance);

        // Calculate Lambda using OLS regression: ΔP = λ * OI + ε
        Self::calculate_lambda_internal(&price_changes, &imbalances)
    }

    /// Get current Lambda value
    fn get_lambda(&self) -> f64 {
        let prices = self.price_changes.lock().unwrap();
        let imbalances = self.order_imbalances.lock().unwrap();
        Self::calculate_lambda_internal(&prices, &imbalances)
    }

    /// Get position size adjustment based on Lambda
    /// High Lambda = reduce size, Low Lambda = can increase size
    /// Returns: multiplier (0.5 to 1.5)
    fn get_size_multiplier(&self, base_lambda: f64) -> f64 {
        let current_lambda = self.get_lambda();

        if current_lambda <= 0.0 || base_lambda <= 0.0 {
            return 1.0;
        }

        // If current Lambda is 2x the baseline, reduce size by 50%
        // If current Lambda is 0.5x baseline, can increase by 25%
        let ratio = current_lambda / base_lambda;

        if ratio > 2.0 {
            0.5
        } else if ratio > 1.5 {
            0.7
        } else if ratio > 1.0 {
            0.85
        } else if ratio < 0.5 {
            1.25
        } else {
            1.0
        }
    }

    /// Check if market is suitable for trading
    /// Returns: True if Lambda is within acceptable range
    fn is_liquid(&self, max_lambda: f64) -> bool {
        self.get_lambda().abs() < max_lambda
    }
}


// ============================================================================
// ORIGINAL OFI ENGINE (Enhanced)
// ============================================================================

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
    m.add_class::<VPINCalculator>()?;
    m.add_class::<KyleLambdaCalculator>()?;
    Ok(())
}
