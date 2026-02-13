"""
Feature Utilities

Functions for processing and comparing feature activations,
computing similarity metrics, and analyzing feature representations.
"""

import numpy as np
from typing import List, Dict, Set, Tuple, Optional, Any
from collections import Counter
from dataclasses import dataclass
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class FeatureComparisonResult:
    """Results from comparing feature activations."""
    jaccard_similarity: float
    cosine_similarity: float
    overlap_count: int
    total_unique_features: int
    shared_features: List[int]
    variant1_only: List[int]
    variant2_only: List[int]


def extract_top_k_features(
    activations: Dict[str, Any],
    k: int = 20
) -> List[Tuple[int, float]]:
    """
    Extract top-k activated features from activation data.

    Args:
        activations: Dictionary containing activation data
        k: Number of top features to extract

    Returns:
        List of tuples (feature_index, activation_strength)
    """
    # Handle different activation data formats
    if isinstance(activations, dict):
        if "features" in activations:
            features = activations["features"]
        elif "activations" in activations:
            features = activations["activations"]
        else:
            # Assume dict maps feature_index -> strength
            features = activations
    elif isinstance(activations, list):
        # Assume list of (index, strength) tuples or dicts
        features = activations
    else:
        return []

    # Convert to list of (index, strength) tuples
    if isinstance(features, dict):
        feature_list = [(int(idx), float(strength)) for idx, strength in features.items()]
    elif isinstance(features, list) and len(features) > 0:
        if isinstance(features[0], dict):
            feature_list = [
                (f.get("index", f.get("feature")), f.get("activation", f.get("strength")))
                for f in features
            ]
        else:
            feature_list = features
    else:
        return []

    # Sort by strength and take top-k
    feature_list.sort(key=lambda x: x[1], reverse=True)
    return feature_list[:k]


def compute_feature_overlap(
    features1: List[Tuple[int, float]],
    features2: List[Tuple[int, float]]
) -> float:
    """
    Compute Jaccard similarity between two sets of feature activations.

    Args:
        features1: List of (feature_index, strength) tuples
        features2: List of (feature_index, strength) tuples

    Returns:
        Jaccard similarity score [0, 1]
    """
    # Extract feature indices
    set1 = set(idx for idx, _ in features1)
    set2 = set(idx for idx, _ in features2)

    # Compute Jaccard similarity
    intersection = len(set1 & set2)
    union = len(set1 | set2)

    if union == 0:
        return 0.0

    return intersection / union


def compute_activation_similarity(
    features1: List[Tuple[int, float]],
    features2: List[Tuple[int, float]]
) -> float:
    """
    Compute cosine similarity of activation strength vectors.

    Args:
        features1: List of (feature_index, strength) tuples
        features2: List of (feature_index, strength) tuples

    Returns:
        Cosine similarity score [-1, 1]
    """
    # Create dictionaries for easy lookup
    dict1 = {idx: strength for idx, strength in features1}
    dict2 = {idx: strength for idx, strength in features2}

    # Get all feature indices
    all_features = sorted(set(dict1.keys()) | set(dict2.keys()))

    if len(all_features) == 0:
        return 0.0

    # Create activation vectors
    vec1 = np.array([dict1.get(idx, 0.0) for idx in all_features])
    vec2 = np.array([dict2.get(idx, 0.0) for idx in all_features])

    # Compute cosine similarity
    if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
        return 0.0

    similarity = cosine_similarity(vec1.reshape(1, -1), vec2.reshape(1, -1))[0, 0]

    return float(similarity)


def compute_feature_alignment(
    activations_dict: Dict[str, List[Tuple[int, float]]],
    method: str = "average"
) -> float:
    """
    Compute overall alignment across multiple variants of the same concept.

    Args:
        activations_dict: Dictionary mapping variant -> list of (feature_index, strength)
        method: Aggregation method ("average", "min", "max")

    Returns:
        Overall alignment score [0, 1]
    """
    variants = list(activations_dict.keys())
    if len(variants) < 2:
        return 1.0  # Perfect alignment with only one variant

    # Compute pairwise similarities
    similarities = []

    for i in range(len(variants)):
        for j in range(i + 1, len(variants)):
            feat1 = activations_dict[variants[i]]
            feat2 = activations_dict[variants[j]]

            # Use combined Jaccard and cosine similarity
            jaccard = compute_feature_overlap(feat1, feat2)
            cosine = compute_activation_similarity(feat1, feat2)

            # Weighted average (Jaccard for feature sets, cosine for strengths)
            combined = 0.5 * jaccard + 0.5 * max(0, cosine)
            similarities.append(combined)

    # Aggregate similarities
    if method == "average":
        return np.mean(similarities)
    elif method == "min":
        return np.min(similarities)
    elif method == "max":
        return np.max(similarities)
    else:
        return np.mean(similarities)


def compare_features_detailed(
    features1: List[Tuple[int, float]],
    features2: List[Tuple[int, float]],
    label1: str = "variant1",
    label2: str = "variant2"
) -> FeatureComparisonResult:
    """
    Perform detailed comparison of two feature activation sets.

    Args:
        features1: List of (feature_index, strength) tuples
        features2: List of (feature_index, strength) tuples
        label1: Label for first variant
        label2: Label for second variant

    Returns:
        FeatureComparisonResult with detailed metrics
    """
    # Extract feature sets
    set1 = set(idx for idx, _ in features1)
    set2 = set(idx for idx, _ in features2)

    # Compute metrics
    jaccard = compute_feature_overlap(features1, features2)
    cosine = compute_activation_similarity(features1, features2)

    # Find shared and unique features
    shared = sorted(set1 & set2)
    only1 = sorted(set1 - set2)
    only2 = sorted(set2 - set1)

    return FeatureComparisonResult(
        jaccard_similarity=jaccard,
        cosine_similarity=cosine,
        overlap_count=len(shared),
        total_unique_features=len(set1 | set2),
        shared_features=shared,
        variant1_only=only1,
        variant2_only=only2
    )


def compute_feature_stability(
    activation_history: List[List[Tuple[int, float]]],
    window_size: int = 10
) -> float:
    """
    Compute temporal stability of feature activations.

    Args:
        activation_history: List of activation snapshots over time
        window_size: Window size for computing stability

    Returns:
        Stability score [0, 1] (higher = more stable)
    """
    if len(activation_history) < 2:
        return 1.0

    # Compute pairwise similarities in sliding windows
    stabilities = []

    for i in range(len(activation_history) - 1):
        similarity = compute_activation_similarity(
            activation_history[i],
            activation_history[i + 1]
        )
        stabilities.append(max(0, similarity))  # Clamp to [0, 1]

    return np.mean(stabilities)


def identify_consistent_features(
    activations_dict: Dict[str, List[Tuple[int, float]]],
    min_occurrence_ratio: float = 0.7
) -> List[int]:
    """
    Identify features that consistently activate across variants.

    Args:
        activations_dict: Dictionary mapping variant -> activations
        min_occurrence_ratio: Minimum ratio of variants that must activate feature

    Returns:
        List of consistently activated feature indices
    """
    if not activations_dict:
        return []

    # Count feature occurrences
    feature_counts = Counter()
    total_variants = len(activations_dict)

    for activations in activations_dict.values():
        feature_indices = set(idx for idx, _ in activations)
        for idx in feature_indices:
            feature_counts[idx] += 1

    # Filter by minimum occurrence ratio
    min_count = int(total_variants * min_occurrence_ratio)
    consistent_features = [
        idx for idx, count in feature_counts.items()
        if count >= min_count
    ]

    return sorted(consistent_features)


def compute_polysemanticity_score(
    feature_explanation: str,
    target_concept: str,
    max_activating_contexts: List[str],
    method: str = "simple"
) -> float:
    """
    Estimate polysemanticity of a feature.

    Args:
        feature_explanation: Autointerp explanation of the feature
        target_concept: Target concept the feature should represent
        max_activating_contexts: List of contexts where feature maximally activates
        method: Scoring method ("simple", "semantic")

    Returns:
        Polysemanticity score [0, 1] (0 = monosemantic, 1 = highly polysemantic)
    """
    if method == "simple":
        # Simple keyword-based approach
        target_lower = target_concept.lower()
        explanation_lower = feature_explanation.lower()

        # Check if target concept appears in explanation
        if target_lower not in explanation_lower:
            return 1.0  # Completely unrelated

        # Check if explanation mentions other unrelated concepts
        # (This is a simplified heuristic - would need semantic analysis for production)
        unrelated_keywords = [
            "also", "additionally", "or", "alternatively",
            "sometimes", "other", "various", "multiple"
        ]

        polysemanticity_indicators = sum(
            1 for keyword in unrelated_keywords
            if keyword in explanation_lower
        )

        # Normalize by number of indicators checked
        return min(1.0, polysemanticity_indicators / len(unrelated_keywords))

    elif method == "semantic":
        # Placeholder for semantic similarity approach
        # Would use sentence embeddings to compare target concept with explanation
        # and contexts
        print("Warning: Semantic polysemanticity scoring not yet implemented")
        return 0.5

    return 0.5  # Default uncertain score


def aggregate_activation_statistics(
    activations_list: List[List[Tuple[int, float]]]
) -> Dict[str, Any]:
    """
    Compute aggregate statistics over multiple activation sets.

    Args:
        activations_list: List of activation sets

    Returns:
        Dictionary of statistics
    """
    if not activations_list:
        return {}

    # Collect all feature activations
    all_features = {}
    for activations in activations_list:
        for idx, strength in activations:
            if idx not in all_features:
                all_features[idx] = []
            all_features[idx].append(strength)

    # Compute statistics per feature
    feature_stats = {}
    for idx, strengths in all_features.items():
        feature_stats[idx] = {
            "mean": np.mean(strengths),
            "std": np.std(strengths),
            "min": np.min(strengths),
            "max": np.max(strengths),
            "count": len(strengths)
        }

    # Overall statistics
    total_activations = sum(len(act) for act in activations_list)
    unique_features = len(all_features)

    return {
        "feature_statistics": feature_stats,
        "total_activations": total_activations,
        "unique_features": unique_features,
        "average_activations_per_set": total_activations / len(activations_list),
        "feature_coverage": unique_features / max(1, total_activations)
    }


def rank_features_by_importance(
    activations_list: List[List[Tuple[int, float]]],
    method: str = "frequency_weighted"
) -> List[Tuple[int, float]]:
    """
    Rank features by importance across multiple activations.

    Args:
        activations_list: List of activation sets
        method: Ranking method ("frequency", "strength", "frequency_weighted")

    Returns:
        List of (feature_index, importance_score) sorted by importance
    """
    if not activations_list:
        return []

    # Collect feature data
    feature_data = {}
    for activations in activations_list:
        for idx, strength in activations:
            if idx not in feature_data:
                feature_data[idx] = {"count": 0, "total_strength": 0.0, "strengths": []}
            feature_data[idx]["count"] += 1
            feature_data[idx]["total_strength"] += strength
            feature_data[idx]["strengths"].append(strength)

    # Compute importance scores
    importance_scores = []

    for idx, data in feature_data.items():
        if method == "frequency":
            score = data["count"]
        elif method == "strength":
            score = data["total_strength"] / data["count"]  # Average strength
        elif method == "frequency_weighted":
            # Combine frequency and strength
            frequency_norm = data["count"] / len(activations_list)
            avg_strength = data["total_strength"] / data["count"]
            score = frequency_norm * avg_strength
        else:
            score = data["count"]

        importance_scores.append((idx, score))

    # Sort by importance
    importance_scores.sort(key=lambda x: x[1], reverse=True)

    return importance_scores
