import tensorflow as tf


def predict_mean(transition: tf.Tensor, mean: tf.Tensor, offset: tf.Tensor) -> tf.Tensor:
    return offset + tf.linalg.matvec(transition, mean)
