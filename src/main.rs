#![forbid(unsafe_code)]

use rand::Rng;
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use tfrust::{hmc, kalman::Model};

#[derive(Deserialize)]
struct Request {
    v: u8,
    model: Model,
    observations: Vec<Option<f64>>,
    #[serde(flatten)]
    operation: Operation,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Operation {
    Kalman {
        offsets: [f64; 2],
    },
    Hmc {
        state: [f64; 2],
        step_size: f64,
        steps: usize,
        draws: Option<Draws>,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Draws {
    momentum: [f64; 2],
    uniform: f64,
}

fn answer(frame: &[u8]) -> Result<Value, String> {
    let Request {
        v,
        model,
        observations,
        operation,
    } = serde_json::from_slice(frame).map_err(|e| e.to_string())?;
    if v != 1 {
        return Err("unsupported protocol version".into());
    }
    match operation {
        Operation::Kalman { offsets } => Ok(json!(model.filter(offsets, &observations)?)),
        Operation::Hmc {
            state,
            step_size,
            steps,
            draws,
        } => {
            let draws = draws.unwrap_or_else(|| {
                let mut rng = rand::thread_rng();
                Draws {
                    momentum: [rng.sample(StandardNormal), rng.sample(StandardNormal)],
                    uniform: rng.gen(),
                }
            });
            let result = hmc::step(
                state,
                draws.momentum,
                draws.uniform,
                step_size,
                steps,
                |q| model.log_posterior(q, &observations),
            )?;
            let mut reply = json!(result);
            reply["draws"] = json!(draws);
            Ok(reply)
        }
    }
}

fn main() -> io::Result<()> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for frame in io::stdin().lock().split(b'\n') {
        let reply = match answer(&frame?) {
            Ok(result) => json!({"v": 1, "ok": result}),
            Err(error) => json!({"v": 1, "error": error}),
        };
        serde_json::to_writer(&mut output, &reply)?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_gaussian_step_matches_one_step_by_hand() {
        // q=0, p=1, eps=1 gives q'=1, p'=1/2 and H'-H=1/8.
        for (uniform, expected_state) in [(0.5, 1.0), (0.99, 0.0)] {
            let result = hmc::step([0.0], [1.0], uniform, 1.0, 1, |[x]| {
                Ok((-0.5 * x * x, [-x]))
            })
            .unwrap();
            assert_eq!(result.proposal, [1.0]);
            assert_eq!(result.final_momentum, [0.5]);
            assert_eq!(result.log_accept_ratio, -0.125);
            assert_eq!(result.state, [expected_state]);
        }
    }

    #[test]
    fn filter_advances_across_missing_date() {
        let model = Model {
            initial_mean: 1.0,
            initial_variance: 2.0,
            transition: 0.5,
            process_variance: 0.5,
            loading: 1.0,
            observation_variance: 1.0,
            jitter: 0.0,
        };
        let result = model.filter([0.5, -1.0], &[Some(1.0), None]).unwrap();
        assert_eq!(result.filtered_mean, [1.5, 1.25]);
        assert_eq!(result.filtered_variance, [0.5, 0.625]);
        assert_eq!(result.gradient, [0.5, 0.5]);
    }
}
