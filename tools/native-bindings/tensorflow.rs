use std::{env, error::Error};
use tensorflow::{Graph, SavedModelBundle, SessionOptions, SessionRunArgs, Tensor};

fn main() -> Result<(), Box<dyn Error>> {
    let model = env::args_os()
        .nth(1)
        .ok_or("expected a SavedModel directory")?;
    tensorflow::library::load()?;
    let mut graph = Graph::new();
    let bundle = SavedModelBundle::load(&SessionOptions::new(), ["serve"], &mut graph, model)?;
    let signature = bundle.meta_graph_def().get_signature("serving_default")?;
    let input = signature.get_input("x")?.name();
    let output = signature.get_output("result")?.name();
    let feed = graph.operation_by_name_required(&input.name)?;
    let fetch = graph.operation_by_name_required(&output.name)?;
    let values = Tensor::new(&[2, 3]).with_values(&[1.0f32, -2.0, 0.5, 0.25, 3.0, -1.0])?;
    let mut args = SessionRunArgs::new();
    args.add_feed(&feed, input.index, &values);
    let token = args.request_fetch(&fetch, output.index);
    bundle.session.run(&mut args)?;
    let result = args.fetch::<f32>(token)?;
    assert_eq!(result.dims(), &[2, 2]);
    assert_eq!(&result[..], &[5.25, -6.25, -6.25, 10.0625]);
    println!(
        "Rust TensorFlow {} reproduced all four SavedModel outputs",
        tensorflow::version()?
    );
    Ok(())
}
