"""tinyexpert: distill, adapt and quantize tiny text classifiers for the CPU."""
from .model import Net
from .quantize import TinyModel, quantize

__version__ = "0.1.0"
__all__ = ["Net", "TinyModel", "quantize"]
