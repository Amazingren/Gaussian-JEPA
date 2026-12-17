"""Model registry for the current probabilistic Gaussian-JEPA release."""
from .build import MODELS, build_model_from_cfg
from .probabilistic import GaussianJEPA, GaussianJEPAClassifier

MODELS.register_module(name="GaussianJEPA", module=GaussianJEPA)
MODELS.register_module(name="PointTransformer_GaussianJEPA", module=GaussianJEPAClassifier)
# Explicit aliases identify the same current method.
MODELS.register_module(name="GaussianJEPAProbabilistic", module=GaussianJEPA)
MODELS.register_module(name="PointTransformer_GaussianJEPAProbabilistic", module=GaussianJEPAClassifier)
