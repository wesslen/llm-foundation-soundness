"""API module for interacting with Neuronpedia and processing features."""

from .neuronpedia_client import NeuronpediaClient, FeatureActivation, FeatureData
from .feature_utils import (
    compute_feature_overlap,
    compute_activation_similarity,
    compute_feature_alignment,
    extract_top_k_features
)

__all__ = [
    'NeuronpediaClient',
    'FeatureActivation',
    'FeatureData',
    'compute_feature_overlap',
    'compute_activation_similarity',
    'compute_feature_alignment',
    'extract_top_k_features'
]
