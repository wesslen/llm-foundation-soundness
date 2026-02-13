"""
SAE Registry - Configuration for Neuronpedia SAEs

This module defines the available Sparse Autoencoders (SAEs) for different models
and provides utilities for accessing SAE configurations.
"""

from typing import Dict, List, Optional, TypedDict
from dataclasses import dataclass


class SAEConfig(TypedDict):
    """Configuration for a Sparse Autoencoder."""
    model_id: str
    source: str  # e.g., "llamascope", "gemmascope", "eleuther"
    site: str  # e.g., "res" (residual), "mlp", "attn"
    width: int  # SAE width (e.g., 32k, 128k, 262k)
    layers: List[int]  # Available layers
    architecture: str  # SAE architecture type
    description: str


@dataclass
class LayerSAE:
    """Represents a specific SAE at a specific layer."""
    model_id: str
    sae_id: str  # Full SAE ID for Neuronpedia API
    layer: int
    width: int
    site: str
    source: str

    def __str__(self) -> str:
        return f"{self.model_id}/{self.sae_id}"


# SAE Registry for supported models
SAE_REGISTRY: Dict[str, Dict[str, SAEConfig]] = {
    "llama3.1-8b": {
        "llamascope-res-32k": {
            "model_id": "llama3.1-8b",
            "source": "llamascope",
            "site": "res",
            "width": 32000,
            "layers": list(range(32)),  # All 32 layers
            "architecture": "Standard SAE",
            "description": "Llama Scope 32K width residual stream SAE (OpenMOSS/Fudan)"
        },
        "llamascope-mlp-32k": {
            "model_id": "llama3.1-8b",
            "source": "llamascope",
            "site": "mlp",
            "width": 32000,
            "layers": list(range(32)),
            "architecture": "Standard SAE",
            "description": "Llama Scope 32K width MLP SAE"
        },
        "llamascope-res-128k": {
            "model_id": "llama3.1-8b",
            "source": "llamascope",
            "site": "res",
            "width": 128000,
            "layers": list(range(32)),
            "architecture": "Standard SAE",
            "description": "Llama Scope 128K width residual stream SAE"
        },
        "eleuther-mlp-262k": {
            "model_id": "llama3.1-8b",
            "source": "eleuther_gp",
            "site": "mlp",
            "width": 262000,
            "layers": list(range(32)),
            "architecture": "Multi-TopK SAE",
            "description": "EleutherAI 262K width MLP SAE"
        },
        "goodfire-res-layer19": {
            "model_id": "llama3.1-8b",
            "source": "goodfire",
            "site": "res",
            "width": 32000,  # Approximate
            "layers": [19],
            "architecture": "Standard SAE",
            "description": "Goodfire SAE for Layer 19 (trained on LMSYS-Chat-1M, L0 ~91)"
        }
    },
    "gemma-3-4b-it": {
        "gemmascope-res-16k": {
            "model_id": "gemma-3-4b-it",
            "source": "gemmascope",
            "site": "res",
            "width": 16000,
            "layers": list(range(28)),  # Gemma 3 4B has 28 layers
            "architecture": "JumpReLU",
            "description": "Gemma Scope 2 16K width residual stream SAE"
        },
        "gemmascope-res-65k": {
            "model_id": "gemma-3-4b-it",
            "source": "gemmascope",
            "site": "res",
            "width": 65000,
            "layers": list(range(28)),
            "architecture": "JumpReLU",
            "description": "Gemma Scope 2 65K width residual stream SAE"
        },
        "gemmascope-res-262k": {
            "model_id": "gemma-3-4b-it",
            "source": "gemmascope",
            "site": "res",
            "width": 262000,
            "layers": list(range(28)),
            "architecture": "JumpReLU",
            "description": "Gemma Scope 2 262K width residual stream SAE (medium L0)"
        },
        "gemmascope-mlp-65k": {
            "model_id": "gemma-3-4b-it",
            "source": "gemmascope",
            "site": "mlp",
            "width": 65000,
            "layers": list(range(28)),
            "architecture": "JumpReLU",
            "description": "Gemma Scope 2 65K width MLP SAE"
        },
        "gemmascope-attn-65k": {
            "model_id": "gemma-3-4b-it",
            "source": "gemmascope",
            "site": "attn",
            "width": 65000,
            "layers": list(range(28)),
            "architecture": "JumpReLU",
            "description": "Gemma Scope 2 65K width attention output SAE"
        }
    }
}


# Recommended SAE configurations for different use cases
RECOMMENDED_SAES = {
    "llama3.1-8b": {
        "default": "llamascope-res-32k",
        "high_coverage": "llamascope-res-128k",
        "semantic_features": "llamascope-res-32k",
        "mlp_analysis": "llamascope-mlp-32k"
    },
    "gemma-3-4b-it": {
        "default": "gemmascope-res-65k",
        "high_coverage": "gemmascope-res-262k",
        "semantic_features": "gemmascope-res-65k",
        "mlp_analysis": "gemmascope-mlp-65k"
    }
}


# Default layers for testing (focusing on middle layers where semantic features emerge)
DEFAULT_TEST_LAYERS = {
    "llama3.1-8b": [12, 14, 16, 18, 20],  # Middle to upper-middle layers
    "gemma-3-4b-it": [7, 14, 21]  # 25%, 50%, 75% depth
}


def get_sae_config(model_id: str, sae_name: str) -> Optional[SAEConfig]:
    """
    Get SAE configuration for a specific model and SAE name.

    Args:
        model_id: Model identifier (e.g., "llama3.1-8b")
        sae_name: SAE name (e.g., "llamascope-res-32k")

    Returns:
        SAE configuration or None if not found
    """
    return SAE_REGISTRY.get(model_id, {}).get(sae_name)


def get_layer_sae(model_id: str, sae_name: str, layer: int) -> Optional[LayerSAE]:
    """
    Get a LayerSAE object for a specific model, SAE, and layer.

    Args:
        model_id: Model identifier
        sae_name: SAE name
        layer: Layer number

    Returns:
        LayerSAE object or None if invalid configuration
    """
    config = get_sae_config(model_id, sae_name)
    if not config:
        return None

    if layer not in config["layers"]:
        return None

    # Construct Neuronpedia SAE ID: {layer}-{source}-{site}-{width}
    width_str = f"{config['width'] // 1000}k"
    sae_id = f"{layer}-{config['source']}-{config['site']}-{width_str}"

    return LayerSAE(
        model_id=model_id,
        sae_id=sae_id,
        layer=layer,
        width=config["width"],
        site=config["site"],
        source=config["source"]
    )


def get_recommended_sae(model_id: str, use_case: str = "default") -> Optional[str]:
    """
    Get recommended SAE for a specific model and use case.

    Args:
        model_id: Model identifier
        use_case: Use case ("default", "high_coverage", "semantic_features", "mlp_analysis")

    Returns:
        SAE name or None if not found
    """
    return RECOMMENDED_SAES.get(model_id, {}).get(use_case)


def get_default_test_layers(model_id: str) -> List[int]:
    """
    Get default test layers for a model.

    Args:
        model_id: Model identifier

    Returns:
        List of layer numbers
    """
    return DEFAULT_TEST_LAYERS.get(model_id, [])


def list_available_models() -> List[str]:
    """List all available models in the registry."""
    return list(SAE_REGISTRY.keys())


def list_available_saes(model_id: str) -> List[str]:
    """List all available SAEs for a specific model."""
    return list(SAE_REGISTRY.get(model_id, {}).keys())


# API Configuration
NEURONPEDIA_API_BASE = "https://neuronpedia.org/api"
NEURONPEDIA_INFERENCE_BASE = "https://neuronpedia.org"  # For inference server endpoints


# SR 11-7 Documentation Notes
SR11_7_NOTES = {
    "gemma_proxy_caveat": (
        "Gemma 3 SAEs are used as an architectural proxy to demonstrate MI testing methodology. "
        "Gemini 2.5 Flash has different architecture; production validation would require "
        "Gemini-specific SAEs or direct access to model internals."
    ),
    "sae_selection_rationale": {
        "llama3.1-8b": (
            "32K width SAEs selected for balance between feature coverage and computational cost. "
            "Residual stream SAEs chosen for capturing semantic representations. "
            "Middle layers (12-20) targeted as research shows semantic features emerge here."
        ),
        "gemma-3-4b-it": (
            "65K-262K width SAEs selected for adequate coverage on instruction-tuned model. "
            "JumpReLU architecture provides state-of-the-art SAE performance. "
            "Layers at 25%, 50%, 75% depth chosen for comprehensive validation."
        )
    },
    "limitations": [
        "SAE quality depends on training data distribution; may not capture all model capabilities",
        "Interpretability via SAEs is active research area; techniques evolve",
        "Feature activation patterns validated on static dataset; real-world distribution may differ",
        "Autointerp explanations are LLM-generated and require human validation for critical features"
    ]
}
