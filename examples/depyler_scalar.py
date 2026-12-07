def predict_mean(transition: float, mean: float, offset: float) -> float:
    return offset + transition * mean
