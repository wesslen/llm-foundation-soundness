"""
Neuronpedia API Client

Wrapper for Neuronpedia API endpoints including:
- Feature retrieval
- Activation analysis
- Steering operations
- Explanation exports
"""

import os
import requests
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import time
from pathlib import Path
import json


@dataclass
class FeatureActivation:
    """Represents a feature activation for a token."""
    feature_index: int
    activation_strength: float
    token: Optional[str] = None
    token_position: Optional[int] = None

    def __repr__(self) -> str:
        return f"Feature_{self.feature_index}(strength={self.activation_strength:.3f})"


@dataclass
class FeatureData:
    """Complete feature data from Neuronpedia."""
    model_id: str
    sae_id: str
    feature_index: int
    autointerp_explanation: Optional[str] = None
    autointerp_score: Optional[float] = None
    top_activations: Optional[List[Dict[str, Any]]] = None
    logits: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None

    def __repr__(self) -> str:
        return f"Feature({self.model_id}/{self.sae_id}/{self.feature_index})"


class NeuronpediaClient:
    """
    Client for interacting with Neuronpedia API.

    Supports both public API (feature retrieval, explanations) and
    inference server API (activations, steering).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        inference_secret: Optional[str] = None,
        base_url: str = "https://neuronpedia.org",
        cache_dir: Optional[str] = None,
        rate_limit_delay: float = 0.5
    ):
        """
        Initialize Neuronpedia client.

        Args:
            api_key: Neuronpedia API key (from neuronpedia.org/account)
            inference_secret: Inference server secret (or 'public' for demo)
            base_url: Base URL for Neuronpedia API
            cache_dir: Directory for caching API responses
            rate_limit_delay: Delay between API calls (seconds)
        """
        self.api_key = api_key or os.getenv("NEURONPEDIA_API_KEY")
        self.inference_secret = inference_secret or os.getenv("INFERENCE_SERVER_SECRET", "public")
        self.base_url = base_url.rstrip("/")
        self.rate_limit_delay = rate_limit_delay
        self.last_request_time = 0

        # Set up caching
        if cache_dir:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_dir = None

        # API endpoints
        self.api_base = f"{self.base_url}/api"
        self.inference_base = f"{self.base_url}"

    def _rate_limit(self):
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self.last_request_time = time.time()

    def _get_cache_path(self, cache_key: str) -> Optional[Path]:
        """Get cache file path for a given key."""
        if not self.cache_dir:
            return None
        # Sanitize cache key for filename
        safe_key = cache_key.replace("/", "_").replace(":", "_")
        return self.cache_dir / f"{safe_key}.json"

    def _load_from_cache(self, cache_key: str) -> Optional[Dict]:
        """Load data from cache if available."""
        cache_path = self._get_cache_path(cache_key)
        if cache_path and cache_path.exists():
            try:
                with open(cache_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Cache read error for {cache_key}: {e}")
        return None

    def _save_to_cache(self, cache_key: str, data: Dict):
        """Save data to cache."""
        cache_path = self._get_cache_path(cache_key)
        if cache_path:
            try:
                with open(cache_path, 'w') as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                print(f"Warning: Cache write error for {cache_key}: {e}")

    def get_feature(
        self,
        model_id: str,
        sae_id: str,
        feature_index: int,
        use_cache: bool = True
    ) -> Optional[FeatureData]:
        """
        Get complete feature data including autointerp and activations.

        Args:
            model_id: Model identifier (e.g., "llama3.1-8b")
            sae_id: SAE identifier (e.g., "15-llamascope-res-32k")
            feature_index: Feature index
            use_cache: Whether to use cached data

        Returns:
            FeatureData object or None if request fails
        """
        cache_key = f"feature_{model_id}_{sae_id}_{feature_index}"

        # Check cache first
        if use_cache:
            cached = self._load_from_cache(cache_key)
            if cached:
                return self._parse_feature_data(cached, model_id, sae_id, feature_index)

        # Make API request
        self._rate_limit()
        url = f"{self.api_base}/feature/{model_id}/{sae_id}/{feature_index}"

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Cache the response
            if use_cache:
                self._save_to_cache(cache_key, data)

            return self._parse_feature_data(data, model_id, sae_id, feature_index)

        except requests.exceptions.RequestException as e:
            print(f"Error fetching feature {model_id}/{sae_id}/{feature_index}: {e}")
            return None

    def _parse_feature_data(
        self,
        data: Dict,
        model_id: str,
        sae_id: str,
        feature_index: int
    ) -> FeatureData:
        """Parse API response into FeatureData object."""
        # Extract autointerp explanation
        autointerp = data.get("explanations", [{}])[0] if data.get("explanations") else {}
        explanation = autointerp.get("description") or autointerp.get("explanation")
        score = autointerp.get("score")

        # Extract top activations
        top_activations = data.get("activations", [])

        # Extract logits
        logits = data.get("logits")

        return FeatureData(
            model_id=model_id,
            sae_id=sae_id,
            feature_index=feature_index,
            autointerp_explanation=explanation,
            autointerp_score=score,
            top_activations=top_activations,
            logits=logits,
            metadata=data
        )

    def get_activations(
        self,
        text: str,
        model_id: str,
        sae_ids: List[str],
        top_k: int = 20
    ) -> Dict[str, List[FeatureActivation]]:
        """
        Get top-k activated features for given text across specified SAEs.

        Args:
            text: Input text to analyze
            model_id: Model identifier
            sae_ids: List of SAE identifiers
            top_k: Number of top features to return per SAE

        Returns:
            Dictionary mapping SAE ID to list of FeatureActivation objects
        """
        # Note: This requires inference server access
        # For MVP, we'll implement a simplified version that uses the feature API
        # In production, this would call POST /activation/all

        print(f"Warning: Full activation API not implemented in MVP.")
        print(f"Returning mock activations for demonstration.")

        # Mock implementation for MVP
        activations = {}
        for sae_id in sae_ids:
            # In production, make API call here
            activations[sae_id] = []

        return activations

    def get_explanations_export(
        self,
        model_id: str,
        sae_id: str,
        use_cache: bool = True
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Get all autointerp explanations for a given SAE.

        Args:
            model_id: Model identifier
            sae_id: SAE identifier
            use_cache: Whether to use cached data

        Returns:
            List of explanation dictionaries
        """
        cache_key = f"explanations_{model_id}_{sae_id}"

        # Check cache
        if use_cache:
            cached = self._load_from_cache(cache_key)
            if cached:
                return cached

        # Make API request
        self._rate_limit()
        url = f"{self.api_base}/explanation/export"
        params = {"modelId": model_id, "saeId": sae_id}

        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            data = response.json()

            # Cache the response
            if use_cache:
                self._save_to_cache(cache_key, data)

            return data

        except requests.exceptions.RequestException as e:
            print(f"Error fetching explanations for {model_id}/{sae_id}: {e}")
            return None

    def get_batch_features(
        self,
        model_id: str,
        sae_id: str,
        feature_indices: List[int],
        use_cache: bool = True
    ) -> List[Optional[FeatureData]]:
        """
        Get multiple features in batch.

        Args:
            model_id: Model identifier
            sae_id: SAE identifier
            feature_indices: List of feature indices
            use_cache: Whether to use cached data

        Returns:
            List of FeatureData objects (None for failed requests)
        """
        results = []
        for idx in feature_indices:
            feature_data = self.get_feature(model_id, sae_id, idx, use_cache=use_cache)
            results.append(feature_data)

        return results

    def search_features_by_explanation(
        self,
        model_id: str,
        sae_id: str,
        query: str,
        top_k: int = 10
    ) -> List[Tuple[int, str, float]]:
        """
        Search for features by explanation text (simple string matching).

        Args:
            model_id: Model identifier
            sae_id: SAE identifier
            query: Search query
            top_k: Number of results to return

        Returns:
            List of tuples (feature_index, explanation, relevance_score)
        """
        # Get all explanations
        explanations = self.get_explanations_export(model_id, sae_id)
        if not explanations:
            return []

        # Simple keyword matching (can be enhanced with semantic search)
        query_lower = query.lower()
        matches = []

        for item in explanations:
            feature_idx = item.get("index") or item.get("feature")
            explanation = item.get("description") or item.get("explanation", "")

            if query_lower in explanation.lower():
                # Simple relevance score based on position and frequency
                score = explanation.lower().count(query_lower) / len(explanation.split())
                matches.append((feature_idx, explanation, score))

        # Sort by relevance
        matches.sort(key=lambda x: x[2], reverse=True)

        return matches[:top_k]

    def health_check(self) -> bool:
        """
        Check if Neuronpedia API is accessible.

        Returns:
            True if API is accessible, False otherwise
        """
        try:
            response = requests.get(f"{self.base_url}", timeout=10)
            return response.status_code == 200
        except Exception:
            return False


# Convenience function for quick feature lookup
def quick_feature_lookup(
    model_id: str,
    sae_id: str,
    feature_index: int,
    api_key: Optional[str] = None
) -> Optional[str]:
    """
    Quick lookup of feature explanation.

    Args:
        model_id: Model identifier
        sae_id: SAE identifier
        feature_index: Feature index
        api_key: Optional API key

    Returns:
        Feature explanation or None
    """
    client = NeuronpediaClient(api_key=api_key)
    feature = client.get_feature(model_id, sae_id, feature_index)

    if feature:
        return feature.autointerp_explanation

    return None
