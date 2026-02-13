#!/usr/bin/env python3
"""
SR 11-7 Mechanistic Interpretability Testing Framework
Main Orchestration Script

This script runs the complete MI testing suite including:
1. Feature Consistency Testing (Test #1)
2. Monosemanticity Audit (Test #6)
3. SR 11-7 Report Generation
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.api.neuronpedia_client import NeuronpediaClient
from src.tests.feature_consistency import FeatureConsistencyTest
from src.tests.monosemanticity import MonosemanticictyAudit
from src.reporting.sr11_7_report import SR117ReportGenerator
from src.config.sae_registry import (
    get_recommended_sae,
    get_default_test_layers,
    list_available_models
)
from src.config.test_cases import FINANCIAL_CONCEPT_CLUSTERS, CRITICAL_CONCEPTS


def setup_client(api_key: Optional[str] = None, cache_dir: Optional[str] = None) -> NeuronpediaClient:
    """
    Set up Neuronpedia API client.

    Args:
        api_key: Neuronpedia API key
        cache_dir: Cache directory for API responses

    Returns:
        Configured NeuronpediaClient
    """
    client = NeuronpediaClient(
        api_key=api_key,
        cache_dir=cache_dir or "data/cache",
        rate_limit_delay=0.5
    )

    # Test connection
    print("Testing Neuronpedia API connection...")
    if client.health_check():
        print("✓ Connected to Neuronpedia API")
    else:
        print("⚠ Warning: Could not reach Neuronpedia API")
        print("  Running in offline/mock mode")

    return client


def run_feature_consistency_tests(
    client: NeuronpediaClient,
    model_id: str,
    sae_name: Optional[str] = None,
    layers: Optional[List[int]] = None,
    concept_ids: Optional[List[str]] = None,
    output_dir: Path = Path("data/results")
) -> List:
    """
    Run Feature Consistency Test suite.

    Args:
        client: Neuronpedia API client
        model_id: Model identifier
        sae_name: SAE name (uses recommended if not provided)
        layers: Layers to test (uses defaults if not provided)
        concept_ids: Concept IDs to test (tests all if not provided)
        output_dir: Output directory for results

    Returns:
        List of test results
    """
    print("\n" + "=" * 70)
    print("FEATURE CONSISTENCY TEST (Test #1)")
    print("=" * 70)

    # Use recommended SAE if not specified
    if sae_name is None:
        sae_name = get_recommended_sae(model_id, "default")
        print(f"Using recommended SAE: {sae_name}")

    # Create test instance
    test = FeatureConsistencyTest(client)

    # Run tests
    results = test.run_full_test_suite(
        model_id=model_id,
        sae_name=sae_name,
        layers=layers,
        concept_ids=concept_ids
    )

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    test.save_results(
        results,
        output_dir / f"feature_consistency_{model_id}.json"
    )
    test.generate_csv_report(
        results,
        output_dir / f"feature_consistency_{model_id}.csv"
    )

    return results


def run_monosemanticity_audit(
    client: NeuronpediaClient,
    model_id: str,
    sae_name: Optional[str] = None,
    layer: int = None,
    concept_ids: Optional[List[str]] = None,
    output_dir: Path = Path("data/results")
) -> List:
    """
    Run Monosemanticity Audit.

    Args:
        client: Neuronpedia API client
        model_id: Model identifier
        sae_name: SAE name (uses recommended if not provided)
        layer: Layer to audit (uses middle layer if not provided)
        concept_ids: Concept IDs to audit (audits all if not provided)
        output_dir: Output directory for results

    Returns:
        List of audit results
    """
    print("\n" + "=" * 70)
    print("MONOSEMANTICITY AUDIT (Test #6)")
    print("=" * 70)

    # Use recommended SAE if not specified
    if sae_name is None:
        sae_name = get_recommended_sae(model_id, "default")
        print(f"Using recommended SAE: {sae_name}")

    # Use middle layer if not specified
    if layer is None:
        default_layers = get_default_test_layers(model_id)
        layer = default_layers[len(default_layers) // 2] if default_layers else 15
        print(f"Using layer: {layer}")

    # Create audit instance
    audit = MonosemanticictyAudit(client)

    # Run audit
    results = audit.run_full_audit(
        model_id=model_id,
        sae_name=sae_name,
        layer=layer,
        concept_ids=concept_ids
    )

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    audit.save_results(
        results,
        output_dir / f"monosemanticity_{model_id}.json"
    )
    audit.generate_csv_report(
        results,
        output_dir / f"monosemanticity_{model_id}.csv"
    )

    return results


def generate_sr11_7_report(
    consistency_results: List,
    monosemanticity_results: List,
    model_id: str,
    output_dir: Path = Path("data/reports")
):
    """
    Generate SR 11-7 compliance report.

    Args:
        consistency_results: Feature consistency test results
        monosemanticity_results: Monosemanticity audit results
        model_id: Model identifier
        output_dir: Output directory for report
    """
    print("\n" + "=" * 70)
    print("GENERATING SR 11-7 COMPLIANCE REPORT")
    print("=" * 70)

    generator = SR117ReportGenerator(output_dir)

    report_path = generator.generate_full_report(
        consistency_results=consistency_results,
        monosemanticity_results=monosemanticity_results,
        model_id=model_id,
        report_metadata={
            "framework_version": "0.1.0",
            "test_suite": ["Feature Consistency", "Monosemanticity Audit"]
        }
    )

    print(f"\n✓ SR 11-7 report generated: {report_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="SR 11-7 Mechanistic Interpretability Testing Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full test suite for Llama 3.1 8B
  python main.py --model llama3.1-8b

  # Run tests for specific concepts
  python main.py --model llama3.1-8b --concepts aml pii kyc

  # Run with specific SAE and layers
  python main.py --model llama3.1-8b --sae llamascope-res-32k --layers 12 14 16

  # Run only consistency tests
  python main.py --model llama3.1-8b --test consistency

  # List available models
  python main.py --list-models
        """
    )

    parser.add_argument(
        "--model",
        type=str,
        help="Model ID to test (e.g., llama3.1-8b, gemma-3-4b-it)"
    )
    parser.add_argument(
        "--sae",
        type=str,
        help="SAE name to use (uses recommended if not specified)"
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        help="Layers to test (uses defaults if not specified)"
    )
    parser.add_argument(
        "--layer",
        type=int,
        help="Single layer for monosemanticity audit"
    )
    parser.add_argument(
        "--concepts",
        type=str,
        nargs="+",
        help="Specific concept IDs to test (tests all if not specified)"
    )
    parser.add_argument(
        "--test",
        type=str,
        choices=["consistency", "monosemanticity", "all"],
        default="all",
        help="Which tests to run (default: all)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/results"),
        help="Output directory for results (default: data/results)"
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("data/reports"),
        help="Output directory for SR 11-7 reports (default: data/reports)"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        help="Neuronpedia API key (can also set NEURONPEDIA_API_KEY env var)"
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="data/cache",
        help="Cache directory for API responses (default: data/cache)"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available models and exit"
    )

    args = parser.parse_args()

    # Handle --list-models
    if args.list_models:
        print("Available Models:")
        for model in list_available_models():
            print(f"  - {model}")
        return 0

    # Validate required arguments
    if not args.model:
        parser.error("--model is required (use --list-models to see available models)")

    print("=" * 70)
    print("SR 11-7 MECHANISTIC INTERPRETABILITY TESTING FRAMEWORK")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"SAE: {args.sae or 'auto (recommended)'}")
    print(f"Tests: {args.test}")
    print(f"Output: {args.output_dir}")
    print()

    # Set up client
    client = setup_client(
        api_key=args.api_key or os.getenv("NEURONPEDIA_API_KEY"),
        cache_dir=args.cache_dir
    )

    # Run tests
    consistency_results = []
    monosemanticity_results = []

    if args.test in ["consistency", "all"]:
        consistency_results = run_feature_consistency_tests(
            client=client,
            model_id=args.model,
            sae_name=args.sae,
            layers=args.layers,
            concept_ids=args.concepts,
            output_dir=args.output_dir
        )

    if args.test in ["monosemanticity", "all"]:
        monosemanticity_results = run_monosemanticity_audit(
            client=client,
            model_id=args.model,
            sae_name=args.sae,
            layer=args.layer,
            concept_ids=args.concepts,
            output_dir=args.output_dir
        )

    # Generate SR 11-7 report if both tests were run
    if args.test == "all" and consistency_results and monosemanticity_results:
        generate_sr11_7_report(
            consistency_results=consistency_results,
            monosemanticity_results=monosemanticity_results,
            model_id=args.model,
            output_dir=args.report_dir
        )

    print("\n" + "=" * 70)
    print("TESTING COMPLETE")
    print("=" * 70)
    print(f"Results saved to: {args.output_dir}")
    if args.test == "all":
        print(f"SR 11-7 report saved to: {args.report_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
