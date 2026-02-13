# Quick Start Guide

This guide will help you run your first SR 11-7 MI tests in under 5 minutes.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) Neuronpedia API key from https://neuronpedia.org/account

## Installation

```bash
# 1. Clone and navigate to repository
cd llm-foundation-soundness

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up environment (optional for MVP)
cp .env.example .env
# Edit .env if you have a Neuronpedia API key
```

## Run Your First Test

### Option 1: Full Test Suite (Recommended)

Run both Feature Consistency and Monosemanticity tests:

```bash
python main.py --model llama3.1-8b
```

This will:
- Test 15 financial concept clusters across 5 layers
- Audit 8 critical concepts for monosemanticity
- Generate SR 11-7 compliance report
- Save results to `data/results/` and `data/reports/`

### Option 2: Quick Test (Specific Concepts)

Test only a few critical concepts:

```bash
python main.py --model llama3.1-8b --concepts aml pii kyc
```

### Option 3: Feature Consistency Only

Run just the consistency tests:

```bash
python main.py --model llama3.1-8b --test consistency
```

## Understanding the Output

### Console Output

```
======================================================================
SR 11-7 MECHANISTIC INTERPRETABILITY TESTING FRAMEWORK
======================================================================
Model: llama3.1-8b
SAE: auto (recommended)
Tests: all

Testing Neuronpedia API connection...
⚠ Warning: Could not reach Neuronpedia API
  Running in offline/mock mode

======================================================================
FEATURE CONSISTENCY TEST (Test #1)
======================================================================
Running Feature Consistency Test Suite
Model: llama3.1-8b, SAE: llamascope-res-32k
Layers: [12, 14, 16, 18, 20]
Concepts: 15
------------------------------------------------------------
Testing concept 'aml' with 4 variants...
✓ PASS | aml                  | Layer 12 | Score: 0.823
✓ PASS | aml                  | Layer 14 | Score: 0.841
...
```

### Generated Files

After running, check these directories:

```
data/
├── results/
│   ├── feature_consistency_llama3.1-8b.json    # Detailed JSON results
│   ├── feature_consistency_llama3.1-8b.csv     # CSV summary
│   ├── monosemanticity_llama3.1-8b.json        # Detailed audit results
│   └── monosemanticity_llama3.1-8b.csv         # CSV summary
└── reports/
    ├── sr11_7_report_llama3.1-8b_20240213_120000.md    # Markdown report
    └── sr11_7_report_llama3.1-8b_20240213_120000.json  # JSON report
```

## Next Steps

### 1. Review the SR 11-7 Report

```bash
cat data/reports/sr11_7_report_llama3.1-8b_*.md
```

Key sections:
- **Executive Summary**: Overall pass/fail status
- **Validation Results**: Detailed test outcomes
- **Next Steps**: Recommended actions

### 2. Analyze CSV Results

Open CSV files in Excel/Google Sheets for tabular analysis:

```bash
# Feature Consistency Results
open data/results/feature_consistency_llama3.1-8b.csv

# Monosemanticity Audit Results
open data/results/monosemanticity_llama3.1-8b.csv
```

### 3. Customize Test Cases

Edit `src/config/test_cases.py` to add your own financial concepts:

```python
FINANCIAL_CONCEPT_CLUSTERS.append({
    "concept_id": "custom_concept",
    "description": "My Custom Financial Concept",
    "variants": [
        "variant 1",
        "variant 2",
        "variant 3"
    ],
    "category": "regulatory"
})
```

Then rerun:

```bash
python main.py --model llama3.1-8b --concepts custom_concept
```

### 4. Test Different Models

Try Gemma 3 (proxy for Gemini 2.5 Flash):

```bash
python main.py --model gemma-3-4b-it
```

### 5. Adjust Test Parameters

Modify thresholds in `src/config/test_cases.py`:

```python
TEST_CONFIG = {
    "feature_consistency": {
        "top_k_features": 20,
        "jaccard_threshold": 0.5,  # Adjust this
        "cosine_threshold": 0.7,   # Or this
    }
}
```

## Common Commands Reference

```bash
# List available models
python main.py --list-models

# Test specific layers
python main.py --model llama3.1-8b --layers 12 16 20

# Use specific SAE
python main.py --model llama3.1-8b --sae llamascope-res-128k

# Change output directory
python main.py --model llama3.1-8b --output-dir my_results/

# Run with API key (for production use)
python main.py --model llama3.1-8b --api-key YOUR_KEY
```

## Troubleshooting

### "Could not reach Neuronpedia API"

This is expected in MVP mode. The framework runs with mock activations for demonstration. To use real API:

1. Get API key from https://neuronpedia.org/account
2. Add to `.env`: `NEURONPEDIA_API_KEY=your_key_here`
3. Rerun tests

### "Invalid SAE configuration"

Check available SAEs:

```python
from src.config.sae_registry import list_available_saes
print(list_available_saes("llama3.1-8b"))
```

### Import Errors

Make sure you're in the project root and dependencies are installed:

```bash
pip install -r requirements.txt
python -c "import src.config.sae_registry"  # Should run without error
```

## What's Happening Under the Hood?

### MVP Mock Mode

The current implementation uses **mock feature activations** because full Neuronpedia inference API access requires authentication and server deployment.

Mock activations:
- Are deterministic (same input = same features)
- Simulate realistic feature patterns
- Include concept-consistent base features + variant-specific noise
- Allow framework validation without API dependencies

### Production Mode

With Neuronpedia API access, the framework would:
1. Send text to inference server
2. Get real SAE feature activations
3. Retrieve actual autointerp explanations
4. Perform identical analysis on real data

The testing logic is identical—only the data source changes.

## Learning More

- **Full Documentation**: See `README.md`
- **Architecture Details**: See `src/` module docstrings
- **SR 11-7 Compliance**: Review generated reports in `data/reports/`
- **Test Implementation**: Study `src/tests/feature_consistency.py` and `src/tests/monosemanticity.py`

## Example Workflow

Complete validation workflow:

```bash
# 1. Run full test suite
python main.py --model llama3.1-8b

# 2. Review results
cat data/reports/sr11_7_report_llama3.1-8b_*.md | less

# 3. Check specific failures (if any)
grep "FAIL" data/results/feature_consistency_llama3.1-8b.csv

# 4. Investigate failed concepts
python main.py --model llama3.1-8b --concepts <failed_concept_id> --test consistency

# 5. Generate final documentation
# Reports are automatically generated and ready for MRM review
```

## Support

- **Framework Issues**: Create GitHub issue
- **SR 11-7 Questions**: Consult Model Risk Management team
- **Neuronpedia API**: support@neuronpedia.org

---

Ready to dive deeper? See the full [README.md](../README.md) for advanced usage, custom configurations, and production deployment guidance.
