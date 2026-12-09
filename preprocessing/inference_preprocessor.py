"""Inference preprocessing using the same RGB pipeline as training."""
from preprocessing.image_processor import preprocess_rgb
def preprocess_rgb_for_inference(image, target_size=(448, 336)):
    """Preprocess one RGB image using the shared training pipeline."""
    return preprocess_rgb(image, target_size=target_size)
