use tch::{Kind, Tensor};

fn main() {
    let input = Tensor::from_slice(&[1.0f64, -2.0, 0.5]).set_requires_grad(true);
    let energy = input.square().sum(Kind::Double);
    energy.backward();
    assert_eq!(energy.double_value(&[]), 5.25);
    let gradient: Vec<f64> = input.grad().try_into().expect("expected a 3-vector");
    assert_eq!(gradient, [2.0, -4.0, 1.0]);
    println!("Rust tch reproduced the sum of squares and its gradient");
}
