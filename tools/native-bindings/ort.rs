use ort::{session::Session, value::Tensor};
use std::{env, error::Error};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let runtime = args.next().ok_or("expected a path to libonnxruntime")?;
    let model = args.next().ok_or("expected an ONNX model")?;
    let environment = ort::init_from(runtime)?.build()?;
    let mut session = Session::builder(&environment)?.commit_from_file(model)?;
    let input = Tensor::from_array(([2, 3], vec![1.0f32, -2.0, 0.5, 0.25, 3.0, -1.0]))?;
    let outputs = session.run(ort::inputs!["x" => input])?;
    let (shape, result) = outputs["result"].try_extract_tensor::<f32>()?;
    assert_eq!(&shape[..], &[2, 2]);
    assert_eq!(result, &[5.25, -6.25, -6.25, 10.0625]);
    println!("Rust ort reproduced all four matrix entries");
    Ok(())
}
