//! Scalar, constant-coefficient specialization of BayesFilter's linear Gaussian filter.

use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub initial_mean: f64,
    pub initial_variance: f64,
    pub transition: f64,
    pub process_variance: f64,
    pub loading: f64,
    pub observation_variance: f64,
    #[serde(default)]
    pub jitter: f64,
}

#[derive(Serialize)]
pub struct FilterResult {
    pub log_likelihood: f64,
    /// Derivatives with respect to the transition and observation offsets, in that order.
    pub gradient: [f64; 2],
    pub filtered_mean: Vec<f64>,
    pub filtered_variance: Vec<f64>,
}

impl Model {
    // The likelihood and posterior use exactly the same predict/update recursion.
    // HMC can discard the filtered path as it goes.
    fn evaluate(
        &self,
        offsets: [f64; 2],
        observations: &[Option<f64>],
        mut record: impl FnMut(f64, f64),
    ) -> Result<(f64, [f64; 2]), &'static str> {
        let [c, d] = offsets;
        let a = self.transition;
        let h = self.loading;
        let mut mean = self.initial_mean;
        let mut variance = self.initial_variance;
        if ![a, h, c, d, mean].iter().all(|x| x.is_finite()) {
            return Err("model coefficients and offsets must be finite");
        }
        if ![
            variance,
            self.process_variance,
            self.observation_variance,
            self.jitter,
        ]
        .iter()
        .all(|x| x.is_finite() && *x >= 0.0)
        {
            return Err("variances and jitter must be finite and nonnegative");
        }
        let noise = self.observation_variance + self.jitter;
        let mut mean_gradient = [0.0; 2];
        let mut score = [0.0; 2];
        let mut log_likelihood = 0.0;
        for observation in observations {
            mean = c + a * mean;
            variance = a * variance * a + self.process_variance;
            mean_gradient = [1.0 + a * mean_gradient[0], a * mean_gradient[1]];
            if let Some(y) = observation {
                let innovation = y - (d + h * mean);
                let s = h * variance * h + noise;
                if !s.is_finite() || s <= 0.0 {
                    return Err("innovation variance must be finite and positive");
                }
                let gain = variance * h / s;
                let observation_gradient = [h * mean_gradient[0], 1.0 + h * mean_gradient[1]];
                log_likelihood -= 0.5 * (TAU.ln() + s.ln() + (innovation / s.sqrt()).powi(2));
                for i in 0..2 {
                    score[i] += (innovation / s) * observation_gradient[i];
                    mean_gradient[i] -= gain * observation_gradient[i];
                }
                mean += gain * innovation;
                // BayesFilter uses the Joseph covariance update, including jitter in the noise.
                variance = (1.0 - gain * h).powi(2) * variance + gain.powi(2) * noise;
            }
            if ![
                mean,
                variance,
                log_likelihood,
                score[0],
                score[1],
                mean_gradient[0],
                mean_gradient[1],
            ]
            .iter()
            .all(|x| x.is_finite())
            {
                return Err("nonfinite filter state or likelihood");
            }
            record(mean, variance);
        }
        Ok((log_likelihood, score))
    }

    pub fn filter(
        &self,
        offsets: [f64; 2],
        observations: &[Option<f64>],
    ) -> Result<FilterResult, &'static str> {
        let mut filtered_mean = Vec::with_capacity(observations.len());
        let mut filtered_variance = Vec::with_capacity(observations.len());
        let (log_likelihood, gradient) = self.evaluate(offsets, observations, |m, p| {
            filtered_mean.push(m);
            filtered_variance.push(p);
        })?;
        Ok(FilterResult {
            log_likelihood,
            gradient,
            filtered_mean,
            filtered_variance,
        })
    }

    /// Unnormalized log posterior with independent standard normal priors on both offsets.
    pub fn log_posterior(
        &self,
        offsets: [f64; 2],
        observations: &[Option<f64>],
    ) -> Result<(f64, [f64; 2]), &'static str> {
        let (ll, score) = self.evaluate(offsets, observations, |_, _| {})?;
        let [c, d] = offsets;
        Ok((ll - 0.5 * (c * c + d * d), [score[0] - c, score[1] - d]))
    }
}
