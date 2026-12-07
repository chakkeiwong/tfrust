//! One Euclidean HMC transition with identity mass, a fixed step size and supplied draws.

use serde::Serialize;

#[derive(Serialize)]
#[serde(bound(serialize = "[f64; D]: Serialize"))]
pub struct Transition<const D: usize> {
    pub proposal: [f64; D],
    pub final_momentum: [f64; D],
    pub proposal_log_prob: f64,
    pub proposal_gradient: [f64; D],
    pub log_accept_ratio: f64,
    pub accepted: bool,
    pub state: [f64; D],
}

pub fn step<const D: usize>(
    state: [f64; D],
    initial_momentum: [f64; D],
    uniform: f64,
    step_size: f64,
    steps: usize,
    log_prob_and_grad: impl Fn([f64; D]) -> Result<(f64, [f64; D]), &'static str>,
) -> Result<Transition<D>, &'static str> {
    if steps == 0 || !step_size.is_finite() || step_size <= 0.0 {
        return Err("supply a positive leapfrog count and finite positive step size");
    }
    if !(0.0..1.0).contains(&uniform) || !initial_momentum.iter().all(|p| p.is_finite()) {
        return Err("supply finite momentum and a uniform variate in [0, 1)");
    }
    let evaluate = |position: [f64; D]| {
        if !position.iter().all(|q| q.is_finite()) {
            return Err("nonfinite HMC position");
        }
        let (value, grad) = log_prob_and_grad(position)?;
        if !value.is_finite() || !grad.iter().all(|g| g.is_finite()) {
            return Err("nonfinite target log density or gradient");
        }
        Ok((value, grad))
    };
    let mut q = state;
    let mut p = initial_momentum;
    let (initial_log_prob, mut grad) = evaluate(q)?;
    let mut value = initial_log_prob;
    for _ in 0..steps {
        for i in 0..D {
            p[i] += 0.5 * step_size * grad[i];
            q[i] += step_size * p[i];
        }
        (value, grad) = evaluate(q)?;
        for i in 0..D {
            p[i] += 0.5 * step_size * grad[i];
        }
    }
    let kinetic = |momentum: &[f64; D]| 0.5 * momentum.iter().map(|x| x * x).sum::<f64>();
    let log_accept_ratio = (value - initial_log_prob) + (kinetic(&initial_momentum) - kinetic(&p));
    if !log_accept_ratio.is_finite() {
        return Err("nonfinite Hamiltonian difference");
    }
    let accepted = uniform.ln() < log_accept_ratio;
    Ok(Transition {
        proposal: q,
        final_momentum: p,
        proposal_log_prob: value,
        proposal_gradient: grad,
        log_accept_ratio,
        accepted,
        state: if accepted { q } else { state },
    })
}
