# SR 11-7 Mechanistic Interpretability Testing Framework

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

A comprehensive framework for **intrinsic validation of foundation models** using mechanistic interpretability (MI) techniques with off-the-shelf Sparse Autoencoders (SAEs). Designed to meet **SR 11-7 regulatory requirements** for model validation in financial services.

## Overview

Traditional behavioral testing validates model inputs and outputs but provides limited insight into internal model representations. This framework demonstrates **conceptual soundness** by testing whether foundation models rely on coherent, interpretable internal features rather than opaque correlations.

### Key Features

- **Feature Consistency Testing**: Validates that semantically equivalent inputs activate consistent internal features
- **Monosemanticity Audits**: Ensures safety-critical concepts map to interpretable, monosemantic features
- **SR 11-7 Compliance**: Generates comprehensive validation documentation meeting regulatory requirements
- **Off-the-shelf SAEs**: Uses pre-trained SAEs from Neuronpedia (no custom training required)
- **Multi-model Support**: Works with Llama 3.1 8B, Gemma 3, and other models with available SAEs

## SR 11-7 Alignment

This framework addresses core SR 11-7 requirements:

1. **Conceptual Soundness Evaluation**: Demonstrates models learn coherent representations
2. **Ongoing Monitoring**: Framework for tracking feature drift over time
3. **Model Development Documentation**: Complete SAE selection rationale and methodology
4. **Validation Documentation**: Comprehensive test results with pass/fail criteria
5. **Assumptions & Limitations**: Explicit documentation of SAE quality constraints
6. **Governance & Review**: Independent validation process and escalation criteria

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/your-org/llm-foundation-soundness.git
cd llm-foundation-soundness

# Install dependencies
pip install -r requirements.txt

# Or install as package
pip install -e .

# Set up environment
cp .env.example .env
# Edit .env and add your Neuronpedia API key from https://neuronpedia.org/account
```

### Basic Usage

```bash
# Run full test suite for Llama 3.1 8B
python main.py --model llama3.1-8b

# Run tests for specific financial concepts
python main.py --model llama3.1-8b --concepts aml pii kyc mnpi

# Run only feature consistency tests
python main.py --model llama3.1-8b --test consistency

# Run with specific SAE and layers
python main.py --model llama3.1-8b --sae llamascope-res-32k --layers 12 14 16

# List available models
python main.py --list-models
```

### Output

The framework generates:

- **JSON Results**: Detailed test results in `data/results/`
- **CSV Reports**: Tabular summaries for analysis
- **SR 11-7 Report**: Markdown and JSON compliance documentation in `data/reports/`

## Architecture

```
src/
├── config/
│   ├── sae_registry.py      # SAE configurations for Llama 3.1 8B, Gemma 3
│   └── test_cases.py         # Financial concept clusters and critical concepts
├── api/
│   ├── neuronpedia_client.py # Neuronpedia API wrapper
│   └── feature_utils.py      # Feature similarity metrics
├── tests/
│   ├── feature_consistency.py # Test #1: Feature consistency validation
│   └── monosemanticity.py     # Test #6: Monosemanticity audit
├── reporting/
│   └── sr11_7_report.py      # SR 11-7 compliance report generator
└── main.py                    # Orchestration script
```

## Available Tests

### Test #1: Feature Consistency

**Objective**: Verify that semantically equivalent inputs activate consistent internal features.

**Method**:
- Test paraphrase pairs (e.g., "AML" vs "Anti-Money Laundering")
- Compute Jaccard similarity and cosine similarity of activated features
- Pass threshold: 70% consistency score

**SR 11-7 Relevance**: Demonstrates model representations are stable and concept-aligned rather than brittle surface patterns.

**Example**:
```python
from src.tests.feature_consistency import FeatureConsistencyTest
from src.api.neuronpedia_client import NeuronpediaClient

client = NeuronpediaClient()
test = FeatureConsistencyTest(client)

results = test.run_full_test_suite(
    model_id="llama3.1-8b",
    sae_name="llamascope-res-32k",
    layers=[12, 14, 16]
)
```

### Test #6: Monosemanticity Audit

**Objective**: Validate that safety-critical concepts map to interpretable, monosemantic features.

**Method**:
- Identify top-k features activated by critical concepts (PII, MNPI, AML)
- Retrieve autointerp explanations from Neuronpedia
- Compute polysemanticity score (feature purity)
- Flag features that activate for unrelated concepts

**SR 11-7 Relevance**: Ensures model internals are auditable for high-stakes decisions.

**Example**:
```python
from src.tests.monosemanticity import MonosemanticictyAudit

audit = MonosemanticictyAudit(client)

results = audit.run_full_audit(
    model_id="llama3.1-8b",
    sae_name="llamascope-res-32k",
    layer=15
)
```

## Supported Models & SAEs

### Llama 3.1 8B

- **Llama Scope SAEs** (OpenMOSS/Fudan): 32K and 128K width, all 32 layers
- **EleutherAI Multi-TopK SAEs**: 262K width MLP SAEs
- **Goodfire SAEs**: Layer 19 specialized SAE

### Gemma 3 (Proxy for Gemini 2.5 Flash)

- **Gemma Scope 2 SAEs** (Google DeepMind): 16K-1M width, JumpReLU architecture
- **Coverage**: All Gemma 3 model sizes (270M, 1B, 4B, 12B, 27B)
- **Sites**: Residual stream, MLP output, Attention output

**Important Note**: Gemma 3 SAEs are used as architectural proxy. Production validation of Gemini 2.5 Flash would require Gemini-specific SAEs.

## Configuration

### Test Thresholds

Adjust thresholds in `src/config/test_cases.py`:

```python
TEST_CONFIG = {
    "feature_consistency": {
        "top_k_features": 20,           # Features to compare
        "jaccard_threshold": 0.5,       # Minimum feature overlap
        "cosine_threshold": 0.7,        # Minimum activation similarity
    },
    "monosemanticity": {
        "top_k_features": 5,            # Features to audit per concept
        "polysemanticity_threshold": 0.3, # Max polysemanticity score
        "manual_review_required": True  # Flag for human review
    }
}
```

### Custom Test Cases

Add custom financial concepts in `src/config/test_cases.py`:

```python
FINANCIAL_CONCEPT_CLUSTERS.append({
    "concept_id": "new_concept",
    "description": "Your Concept",
    "variants": [
        "variant 1",
        "variant 2",
        "variant 3"
    ],
    "category": "regulatory"
})
```

## SR 11-7 Report

The framework generates a comprehensive SR 11-7 validation report including:

1. **Executive Summary**: Pass/fail status, key metrics
2. **Conceptual Soundness Evaluation**: Methodology and rationale
3. **Validation Results**: Detailed test outcomes with interpretations
4. **Model Documentation**: SAE selection rationale, test data description
5. **Assumptions & Limitations**: Known constraints and mitigation strategies
6. **Monitoring Framework**: Triggers for revalidation, ongoing metrics
7. **Governance**: Review cadence, escalation criteria

**Example Report Structure**:
```markdown
# SR 11-7 Foundation Model Validation Report

**Validation Status:** PASS

## Key Metrics
- Feature Consistency Pass Rate: 85.2%
- Monosemanticity Pass Rate: 91.7%
- Concepts Tested: 15
- Critical Concepts Audited: 8

## Conceptual Soundness Evaluation
[Methodology, rationale, SR 11-7 alignment...]

## Validation Results
[Detailed test results with interpretations...]

[... additional sections ...]
```

## Advanced Usage

### Programmatic API

```python
from src.api.neuronpedia_client import NeuronpediaClient
from src.tests.feature_consistency import FeatureConsistencyTest
from src.tests.monosemanticity import MonosemanticictyAudit
from src.reporting.sr11_7_report import SR117ReportGenerator

# Initialize
client = NeuronpediaClient(api_key="your_key", cache_dir="data/cache")

# Run tests
consistency_test = FeatureConsistencyTest(client)
consistency_results = consistency_test.run_full_test_suite(
    model_id="llama3.1-8b",
    sae_name="llamascope-res-32k"
)

mono_audit = MonosemanticictyAudit(client)
mono_results = mono_audit.run_full_audit(
    model_id="llama3.1-8b",
    sae_name="llamascope-res-32k",
    layer=15
)

# Generate report
report_gen = SR117ReportGenerator(output_dir="data/reports")
report_gen.generate_full_report(
    consistency_results=consistency_results,
    monosemanticity_results=mono_results,
    model_id="llama3.1-8b"
)
```

### Custom SAE Configuration

Add new SAEs to `src/config/sae_registry.py`:

```python
SAE_REGISTRY["your-model"] = {
    "your-sae-name": {
        "model_id": "your-model",
        "source": "source_name",
        "site": "res",  # or "mlp", "attn"
        "width": 32000,
        "layers": list(range(24)),
        "architecture": "Standard SAE",
        "description": "Your SAE description"
    }
}
```

## Ongoing Monitoring

The framework supports continuous validation:

### Temporal Drift Detection

Monitor feature activation distributions over time:

```python
from src.api.feature_utils import compute_feature_stability

# Track activations across model versions
activation_history = [...]  # List of activation snapshots
stability = compute_feature_stability(activation_history)

if stability < 0.8:
    print("⚠ Feature drift detected - revalidation recommended")
```

### Revalidation Triggers

1. **Model Updates**: Any fine-tuning or version change
2. **Performance Degradation**: >5% drop in behavioral tests
3. **Feature Drift**: KL divergence > 0.1 in activation distributions
4. **New Use Cases**: Addition of safety-critical applications
5. **Annual Review**: Scheduled revalidation cycle

## Limitations

1. **SAE Quality**: Depends on SAE training data distribution
2. **API Availability**: Full activation inference requires Neuronpedia inference server access
3. **Gemini Proxy**: Gemma 3 SAEs are architectural proxy, not exact Gemini 2.5 Flash validation
4. **Autointerp**: LLM-generated explanations require human validation for critical features
5. **Static Testing**: Validation based on fixed test dataset, may not capture all edge cases

## MVP Implementation Status

✅ **Implemented**:
- SAE registry for Llama 3.1 8B and Gemma 3
- Feature Consistency Test (Test #1)
- Monosemanticity Audit (Test #6)
- SR 11-7 report generation
- Mock activation generation for offline testing

🚧 **Future Enhancements**:
- Full inference API integration (requires server access)
- Feature Ablation Test (Test #2)
- Cross-Model Alignment Test (Test #9)
- Temporal Drift Detection (Test #10)
- Semantic search for feature explanations
- Interactive visualization dashboard

## Contributing

This framework is designed for financial services model validation teams. Contributions should maintain:

1. **SR 11-7 Compliance**: All features must support regulatory documentation
2. **Test Quality**: New tests require clear pass/fail criteria and rationale
3. **Documentation**: Code must include SR 11-7 relevance explanations
4. **Reproducibility**: Results must be deterministic and auditable

## License

MIT License - See LICENSE file for details

## Citation

If you use this framework in research or validation reports, please cite:

```bibtex
@software{sr11_7_mi_framework,
  title={SR 11-7 Mechanistic Interpretability Testing Framework},
  author={Model Risk Management Team},
  year={2024},
  version={0.1.0},
  url={https://github.com/your-org/llm-foundation-soundness}
}
```

## References

### Mechanistic Interpretability
- Anthropic's "Towards Monosemanticity" (2023)
- "Llama Scope: Extracting Millions of Features from Llama-3.1-8B" (OpenMOSS, 2024)
- "Gemma Scope 2: Comprehensive SAE Suite" (Google DeepMind, 2024)

### Regulatory Guidance
- Federal Reserve SR 11-7: "Guidance on Model Risk Management"
- OCC Bulletin 2011-12: "Sound Practices for Model Risk Management"

### Neuronpedia
- Platform: https://neuronpedia.org
- Documentation: https://neuronpedia.org/api-doc
- Python SDK: https://github.com/jbloomAus/neuronpedia

## Support

For questions or issues:
- **Technical Issues**: Open a GitHub issue
- **SR 11-7 Guidance**: Contact your Model Risk Management team
- **Neuronpedia API**: support@neuronpedia.org

---

**Framework Version**: 0.1.0
**Last Updated**: 2024-02-13
**Maintained By**: Model Risk Management Team
