"""
Feature Consistency Test (Test #1)

Validates that semantically equivalent inputs activate consistent internal features,
demonstrating stable, concept-aligned representations rather than brittle surface patterns.

SR 11-7 Conceptual Soundness: Tests whether the model's representations are robust
to paraphrase and surface form variation.
"""

import json
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
from datetime import datetime

from ..api.neuronpedia_client import NeuronpediaClient
from ..api.feature_utils import (
    extract_top_k_features,
    compute_feature_overlap,
    compute_activation_similarity,
    compute_feature_alignment,
    compare_features_detailed
)
from ..config.sae_registry import get_layer_sae, get_default_test_layers
from ..config.test_cases import FINANCIAL_CONCEPT_CLUSTERS, TEST_CONFIG


@dataclass
class VariantComparison:
    """Comparison between two variants of a concept."""
    variant1: str
    variant2: str
    jaccard_similarity: float
    cosine_similarity: float
    shared_features: List[int]
    unique_to_variant1: List[int]
    unique_to_variant2: List[int]
    passed: bool


@dataclass
class ConsistencyTestResult:
    """Results for consistency test of a single concept cluster."""
    concept_id: str
    concept_description: str
    variants: List[str]
    model_id: str
    sae_id: str
    layer: int

    # Overall metrics
    overall_consistency_score: float
    passed: bool

    # Detailed comparisons
    pairwise_comparisons: List[VariantComparison]

    # Feature analysis
    consistent_features: List[int]  # Features activated across all variants
    variant_specific_features: Dict[str, List[int]]  # Features unique to each variant

    # Metadata
    timestamp: str
    config: Dict[str, Any]


class FeatureConsistencyTest:
    """
    Feature Consistency Test implementation.

    Tests whether semantically equivalent inputs (e.g., 'AML' vs 'Anti-Money Laundering')
    activate consistent internal features.
    """

    def __init__(
        self,
        client: NeuronpediaClient,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize Feature Consistency Test.

        Args:
            client: Neuronpedia API client
            config: Test configuration (uses defaults if not provided)
        """
        self.client = client
        self.config = config or TEST_CONFIG["feature_consistency"]

    def run_concept_cluster_test(
        self,
        concept_cluster: Dict[str, Any],
        model_id: str,
        sae_name: str,
        layer: int
    ) -> ConsistencyTestResult:
        """
        Run consistency test for a single concept cluster.

        Args:
            concept_cluster: Concept cluster definition
            model_id: Model identifier
            sae_name: SAE name
            layer: Layer number

        Returns:
            ConsistencyTestResult with detailed metrics
        """
        concept_id = concept_cluster["concept_id"]
        description = concept_cluster["description"]
        variants = concept_cluster["variants"]

        # Get SAE configuration
        layer_sae = get_layer_sae(model_id, sae_name, layer)
        if not layer_sae:
            raise ValueError(f"Invalid SAE configuration: {model_id}/{sae_name}/{layer}")

        print(f"Testing concept '{concept_id}' with {len(variants)} variants...")

        # Get feature activations for each variant
        variant_activations = {}
        for variant in variants:
            # In MVP, we simulate activations since full inference API is not implemented
            # In production, this would call: self.client.get_activations(variant, model_id, [layer_sae.sae_id])
            activations = self._get_mock_activations(variant, concept_id, layer_sae.sae_id)
            variant_activations[variant] = activations

        # Compute pairwise comparisons
        pairwise_comparisons = []
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                v1, v2 = variants[i], variants[j]
                comparison = self._compare_variants(
                    v1, v2,
                    variant_activations[v1],
                    variant_activations[v2]
                )
                pairwise_comparisons.append(comparison)

        # Compute overall consistency score
        consistency_score = compute_feature_alignment(variant_activations, method="average")

        # Identify consistent features (activated across all variants)
        from ..api.feature_utils import identify_consistent_features
        consistent_features = identify_consistent_features(
            variant_activations,
            min_occurrence_ratio=0.7  # Feature must appear in 70%+ of variants
        )

        # Identify variant-specific features
        variant_specific = {}
        all_features = set()
        for variant, activations in variant_activations.items():
            features = set(idx for idx, _ in activations)
            all_features.update(features)

        for variant, activations in variant_activations.items():
            variant_features = set(idx for idx, _ in activations)
            # Features unique to this variant
            unique = variant_features - (all_features - variant_features)
            variant_specific[variant] = sorted(unique)

        # Determine pass/fail
        passed = consistency_score >= self.config["cosine_threshold"]

        return ConsistencyTestResult(
            concept_id=concept_id,
            concept_description=description,
            variants=variants,
            model_id=model_id,
            sae_id=layer_sae.sae_id,
            layer=layer,
            overall_consistency_score=consistency_score,
            passed=passed,
            pairwise_comparisons=pairwise_comparisons,
            consistent_features=consistent_features,
            variant_specific_features=variant_specific,
            timestamp=datetime.utcnow().isoformat(),
            config=self.config
        )

    def _compare_variants(
        self,
        variant1: str,
        variant2: str,
        activations1: List[Tuple[int, float]],
        activations2: List[Tuple[int, float]]
    ) -> VariantComparison:
        """Compare two variants and compute similarity metrics."""
        detailed_comparison = compare_features_detailed(
            activations1, activations2,
            label1=variant1, label2=variant2
        )

        # Determine pass/fail for this pair
        passed = (
            detailed_comparison.jaccard_similarity >= self.config["jaccard_threshold"] and
            detailed_comparison.cosine_similarity >= self.config["cosine_threshold"]
        )

        return VariantComparison(
            variant1=variant1,
            variant2=variant2,
            jaccard_similarity=detailed_comparison.jaccard_similarity,
            cosine_similarity=detailed_comparison.cosine_similarity,
            shared_features=detailed_comparison.shared_features,
            unique_to_variant1=detailed_comparison.variant1_only,
            unique_to_variant2=detailed_comparison.variant2_only,
            passed=passed
        )

    def _get_mock_activations(
        self,
        text: str,
        concept_id: str,
        sae_id: str
    ) -> List[Tuple[int, float]]:
        """
        Generate mock activations for MVP demonstration.

        In production, this would be replaced with actual API calls.
        This generates realistic-looking activations with some variation.
        """
        # Use hash of text to generate consistent but varied activations
        np.random.seed(hash(text + concept_id) % (2**32))

        # Generate base features for concept
        concept_seed = hash(concept_id) % (2**32)
        np.random.seed(concept_seed)
        base_features = np.random.randint(0, 10000, size=15)

        # Add some variant-specific features (simulate surface form variation)
        np.random.seed(hash(text) % (2**32))
        variant_features = np.random.randint(0, 10000, size=5)

        # Combine features
        all_feature_indices = np.concatenate([base_features, variant_features])

        # Generate activation strengths (stronger for base features)
        base_strengths = np.random.uniform(0.5, 1.0, size=len(base_features))
        variant_strengths = np.random.uniform(0.1, 0.4, size=len(variant_features))
        all_strengths = np.concatenate([base_strengths, variant_strengths])

        # Create activations list
        activations = list(zip(all_feature_indices.tolist(), all_strengths.tolist()))

        # Sort by strength and take top-k
        activations.sort(key=lambda x: x[1], reverse=True)
        return activations[:self.config["top_k_features"]]

    def run_full_test_suite(
        self,
        model_id: str,
        sae_name: str,
        layers: Optional[List[int]] = None,
        concept_ids: Optional[List[str]] = None
    ) -> List[ConsistencyTestResult]:
        """
        Run feature consistency test across multiple concepts and layers.

        Args:
            model_id: Model identifier
            sae_name: SAE name
            layers: List of layers to test (uses defaults if not provided)
            concept_ids: List of concept IDs to test (tests all if not provided)

        Returns:
            List of ConsistencyTestResult objects
        """
        # Determine layers to test
        if layers is None:
            layers = get_default_test_layers(model_id)

        # Determine concepts to test
        if concept_ids is None:
            concepts_to_test = FINANCIAL_CONCEPT_CLUSTERS
        else:
            concepts_to_test = [
                c for c in FINANCIAL_CONCEPT_CLUSTERS
                if c["concept_id"] in concept_ids
            ]

        print(f"Running Feature Consistency Test Suite")
        print(f"Model: {model_id}, SAE: {sae_name}")
        print(f"Layers: {layers}")
        print(f"Concepts: {len(concepts_to_test)}")
        print("-" * 60)

        # Run tests
        all_results = []
        for concept in concepts_to_test:
            for layer in layers:
                try:
                    result = self.run_concept_cluster_test(
                        concept, model_id, sae_name, layer
                    )
                    all_results.append(result)

                    # Print summary
                    status = "✓ PASS" if result.passed else "✗ FAIL"
                    print(f"{status} | {concept['concept_id']:20s} | Layer {layer:2d} | Score: {result.overall_consistency_score:.3f}")

                except Exception as e:
                    print(f"ERROR | {concept['concept_id']:20s} | Layer {layer:2d} | {str(e)}")

        return all_results

    def save_results(
        self,
        results: List[ConsistencyTestResult],
        output_path: Path
    ):
        """
        Save test results to JSON file.

        Args:
            results: List of test results
            output_path: Path to output file
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert results to dictionaries
        results_dict = [asdict(r) for r in results]

        # Add summary statistics
        total_tests = len(results)
        passed_tests = sum(1 for r in results if r.passed)

        output_data = {
            "summary": {
                "total_tests": total_tests,
                "passed_tests": passed_tests,
                "failed_tests": total_tests - passed_tests,
                "pass_rate": passed_tests / total_tests if total_tests > 0 else 0,
                "timestamp": datetime.utcnow().isoformat()
            },
            "results": results_dict
        }

        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)

        print(f"\nResults saved to: {output_path}")
        print(f"Summary: {passed_tests}/{total_tests} tests passed ({output_data['summary']['pass_rate']:.1%})")

    def generate_csv_report(
        self,
        results: List[ConsistencyTestResult],
        output_path: Path
    ):
        """
        Generate CSV report of test results.

        Args:
            results: List of test results
            output_path: Path to CSV output file
        """
        import csv

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)

            # Header
            writer.writerow([
                "Concept ID",
                "Description",
                "Model",
                "SAE",
                "Layer",
                "Num Variants",
                "Consistency Score",
                "Passed",
                "Consistent Features Count",
                "Timestamp"
            ])

            # Data rows
            for result in results:
                writer.writerow([
                    result.concept_id,
                    result.concept_description,
                    result.model_id,
                    result.sae_id,
                    result.layer,
                    len(result.variants),
                    f"{result.overall_consistency_score:.3f}",
                    "PASS" if result.passed else "FAIL",
                    len(result.consistent_features),
                    result.timestamp
                ])

        print(f"CSV report saved to: {output_path}")
