"""
SR 11-7 Report Generator

Generates SR 11-7 compliant validation documentation for mechanistic
interpretability testing of foundation models.

SR 11-7 Requirements:
1. Conceptual Soundness Evaluation
2. Ongoing Monitoring & Outcomes Analysis
3. Model Development Documentation
4. Validation Documentation
5. Assumptions & Limitations
6. Governance & Independent Review
"""

import json
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
from jinja2 import Template

from ..tests.feature_consistency import ConsistencyTestResult
from ..tests.monosemanticity import MonosemanticictyResult
from ..config.sae_registry import SR11_7_NOTES


class SR117ReportGenerator:
    """
    Generator for SR 11-7 compliant validation reports.

    Produces comprehensive documentation demonstrating conceptual soundness
    of foundation model validation through mechanistic interpretability.
    """

    def __init__(self, output_dir: Path):
        """
        Initialize report generator.

        Args:
            output_dir: Directory for output reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_full_report(
        self,
        consistency_results: List[ConsistencyTestResult],
        monosemanticity_results: List[MonosemanticictyResult],
        model_id: str,
        report_metadata: Optional[Dict[str, Any]] = None
    ) -> Path:
        """
        Generate complete SR 11-7 validation report.

        Args:
            consistency_results: Feature consistency test results
            monosemanticity_results: Monosemanticity audit results
            model_id: Model identifier
            report_metadata: Additional metadata for report

        Returns:
            Path to generated report
        """
        metadata = report_metadata or {}

        # Generate report sections
        report = {
            "title": "SR 11-7 Foundation Model Validation Report",
            "subtitle": "Mechanistic Interpretability Testing Framework",
            "model_id": model_id,
            "report_date": datetime.utcnow().isoformat(),
            "version": "1.0",
            "metadata": metadata,

            # SR 11-7 Section 1: Conceptual Soundness
            "conceptual_soundness": self._generate_conceptual_soundness_section(
                consistency_results, monosemanticity_results, model_id
            ),

            # SR 11-7 Section 2: Validation Results
            "validation_results": self._generate_validation_results_section(
                consistency_results, monosemanticity_results
            ),

            # SR 11-7 Section 3: Model Development Documentation
            "model_documentation": self._generate_model_documentation_section(
                model_id, consistency_results, monosemanticity_results
            ),

            # SR 11-7 Section 4: Assumptions & Limitations
            "assumptions_limitations": self._generate_assumptions_limitations_section(
                model_id
            ),

            # SR 11-7 Section 5: Ongoing Monitoring
            "monitoring_framework": self._generate_monitoring_section(),

            # SR 11-7 Section 6: Governance & Review
            "governance": self._generate_governance_section()
        }

        # Save JSON report
        json_path = self.output_dir / f"sr11_7_report_{model_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_path, 'w') as f:
            json.dump(report, f, indent=2)

        # Generate markdown report
        md_path = self._generate_markdown_report(report, model_id)

        print(f"\nSR 11-7 Report Generated:")
        print(f"  JSON: {json_path}")
        print(f"  Markdown: {md_path}")

        return md_path

    def _generate_conceptual_soundness_section(
        self,
        consistency_results: List[ConsistencyTestResult],
        monosemanticity_results: List[MonosemanticictyResult],
        model_id: str
    ) -> Dict[str, Any]:
        """Generate Section 1: Conceptual Soundness Evaluation."""
        return {
            "objective": (
                "Demonstrate that the foundation model relies on coherent, interpretable "
                "internal representations of financial concepts rather than opaque, brittle correlations."
            ),
            "methodology": {
                "approach": "Mechanistic Interpretability via Sparse Autoencoders (SAEs)",
                "techniques": [
                    {
                        "name": "Feature Consistency Testing",
                        "description": (
                            "Tests whether semantically equivalent inputs activate consistent "
                            "internal features, demonstrating representation stability."
                        ),
                        "sr11_7_relevance": (
                            "Validates that model behavior is mechanistically grounded in "
                            "stable concept representations, not surface-form pattern matching."
                        )
                    },
                    {
                        "name": "Monosemanticity Validation",
                        "description": (
                            "Audits whether safety-critical concepts map to interpretable, "
                            "monosemantic features rather than polysemantic features."
                        ),
                        "sr11_7_relevance": (
                            "Ensures model internals are auditable and interpretable for "
                            "high-stakes financial decisions."
                        )
                    }
                ]
            },
            "rationale": (
                "Traditional behavioral testing validates inputs/outputs but provides limited "
                "insight into model internals. Mechanistic interpretability demonstrates the "
                "model's reasoning process is conceptually sound and interpretable, meeting "
                "SR 11-7 requirements for intrinsic validation of complex ML systems."
            )
        }

    def _generate_validation_results_section(
        self,
        consistency_results: List[ConsistencyTestResult],
        monosemanticity_results: List[MonosemanticictyResult]
    ) -> Dict[str, Any]:
        """Generate Section 2: Validation Results."""
        # Consistency test summary
        total_consistency = len(consistency_results)
        passed_consistency = sum(1 for r in consistency_results if r.passed)
        avg_consistency_score = (
            sum(r.overall_consistency_score for r in consistency_results) / total_consistency
            if total_consistency > 0 else 0
        )

        # Monosemanticity audit summary
        total_mono = len(monosemanticity_results)
        passed_mono = sum(1 for r in monosemanticity_results if r.passed)
        high_risk = sum(1 for r in monosemanticity_results if r.risk_level == "high")

        return {
            "feature_consistency_test": {
                "total_tests": total_consistency,
                "passed": passed_consistency,
                "failed": total_consistency - passed_consistency,
                "pass_rate": passed_consistency / total_consistency if total_consistency > 0 else 0,
                "average_consistency_score": avg_consistency_score,
                "interpretation": self._interpret_consistency_results(
                    passed_consistency / total_consistency if total_consistency > 0 else 0
                ),
                "detailed_results": [
                    {
                        "concept_id": r.concept_id,
                        "description": r.concept_description,
                        "layer": r.layer,
                        "consistency_score": r.overall_consistency_score,
                        "passed": r.passed,
                        "num_consistent_features": len(r.consistent_features)
                    }
                    for r in consistency_results
                ]
            },
            "monosemanticity_audit": {
                "total_concepts_audited": total_mono,
                "passed": passed_mono,
                "failed": total_mono - passed_mono,
                "high_risk_concepts": high_risk,
                "pass_rate": passed_mono / total_mono if total_mono > 0 else 0,
                "interpretation": self._interpret_monosemanticity_results(
                    passed_mono / total_mono if total_mono > 0 else 0,
                    high_risk
                ),
                "detailed_results": [
                    {
                        "concept_id": r.concept_id,
                        "concept": r.concept,
                        "importance": r.importance,
                        "layer": r.layer,
                        "monosemantic_features": r.num_monosemantic,
                        "polysemantic_features": r.num_polysemantic,
                        "risk_level": r.risk_level,
                        "passed": r.passed
                    }
                    for r in monosemanticity_results
                ]
            },
            "overall_assessment": self._generate_overall_assessment(
                consistency_results, monosemanticity_results
            )
        }

    def _generate_model_documentation_section(
        self,
        model_id: str,
        consistency_results: List[ConsistencyTestResult],
        monosemanticity_results: List[MonosemanticictyResult]
    ) -> Dict[str, Any]:
        """Generate Section 3: Model Development Documentation."""
        # Extract SAE information from results
        saes_used = set()
        for r in consistency_results + monosemanticity_results:
            saes_used.add((r.model_id, r.sae_id, r.layer))

        return {
            "model_information": {
                "model_id": model_id,
                "model_type": "Foundation Language Model",
                "sae_approach": "Off-the-shelf Sparse Autoencoders from Neuronpedia"
            },
            "saes_used": [
                {
                    "model_id": model_id,
                    "sae_id": sae_id,
                    "layer": layer
                }
                for model_id, sae_id, layer in sorted(saes_used)
            ],
            "sae_selection_rationale": SR11_7_NOTES["sae_selection_rationale"].get(
                model_id,
                "SAE selected based on availability and coverage of target layers."
            ),
            "test_data": {
                "concept_clusters_tested": len(set(r.concept_id for r in consistency_results)),
                "critical_concepts_audited": len(set(r.concept_id for r in monosemanticity_results)),
                "data_source": "Financial domain expert-curated test cases"
            }
        }

    def _generate_assumptions_limitations_section(
        self,
        model_id: str
    ) -> Dict[str, Any]:
        """Generate Section 4: Assumptions & Limitations."""
        limitations = SR11_7_NOTES["limitations"].copy()

        # Add model-specific caveats
        if "gemma" in model_id.lower():
            limitations.insert(0, SR11_7_NOTES["gemma_proxy_caveat"])

        return {
            "key_assumptions": [
                "SAE quality is representative of model internal representations",
                "Test cases adequately cover critical financial concepts",
                "Autointerp explanations provide reliable feature interpretability",
                "Static test dataset represents real-world distribution"
            ],
            "limitations": limitations,
            "mitigation_strategies": [
                "Use multiple SAE architectures and widths for cross-validation",
                "Require manual review of critical feature interpretations",
                "Plan for regular revalidation with updated test data",
                "Maintain ongoing monitoring of feature activation distributions"
            ]
        }

    def _generate_monitoring_section(self) -> Dict[str, Any]:
        """Generate Section 5: Ongoing Monitoring Framework."""
        return {
            "monitoring_approach": (
                "Track feature activation distributions over time to detect "
                "temporal drift in model representations."
            ),
            "triggers_for_revalidation": [
                "Model version updates or fine-tuning",
                "KL divergence > 0.1 in feature activation distributions",
                "Degradation in behavioral test performance > 5%",
                "Introduction of new critical use cases",
                "Annual review cycle"
            ],
            "backtesting_analog": (
                "Compare feature explanations and activation patterns from new model "
                "version against baseline. Flag significant divergences for investigation."
            ),
            "monitoring_metrics": [
                "Feature activation distribution (KL divergence vs. baseline)",
                "Feature consistency scores over time",
                "Monosemanticity ratios for critical concepts",
                "Cross-model feature alignment (if multiple models deployed)"
            ]
        }

    def _generate_governance_section(self) -> Dict[str, Any]:
        """Generate Section 6: Governance & Independent Review."""
        return {
            "validation_ownership": "Model Risk Management Team",
            "independence": (
                "Validation performed by team independent from model development. "
                "Review conducted by personnel not involved in model selection or deployment."
            ),
            "required_expertise": [
                "Mechanistic interpretability and SAE techniques",
                "Foundation model architectures",
                "Financial domain knowledge (regulatory compliance, risk management)",
                "Python/ML tooling for analysis"
            ],
            "review_cadence": {
                "annual_review": "Full validation suite execution and documentation review",
                "triggered_review": "On model updates, performance degradation, or new use cases",
                "ongoing_monitoring": "Continuous tracking of feature activation metrics"
            },
            "escalation_criteria": [
                "Feature consistency test pass rate < 70%",
                "High-risk monosemanticity findings for critical concepts",
                "KL divergence > 0.15 in feature distributions",
                "Unexplained behavioral test failures"
            ]
        }

    def _interpret_consistency_results(self, pass_rate: float) -> str:
        """Interpret feature consistency test results."""
        if pass_rate >= 0.9:
            return (
                "STRONG: Model demonstrates highly stable, concept-aligned representations "
                "across paraphrases and surface form variations."
            )
        elif pass_rate >= 0.7:
            return (
                "ACCEPTABLE: Model generally maintains consistent representations, with "
                "some variation. Monitor flagged concepts for potential brittleness."
            )
        else:
            return (
                "CONCERN: Significant representation inconsistency detected. Model may "
                "rely on brittle surface patterns. Recommend investigation and remediation."
            )

    def _interpret_monosemanticity_results(
        self,
        pass_rate: float,
        high_risk_count: int
    ) -> str:
        """Interpret monosemanticity audit results."""
        if pass_rate >= 0.9 and high_risk_count == 0:
            return (
                "STRONG: Safety-critical concepts map to highly interpretable, monosemantic "
                "features. Model internals are auditable."
            )
        elif pass_rate >= 0.7 and high_risk_count <= 1:
            return (
                "ACCEPTABLE: Most critical concepts have interpretable representations. "
                "Review flagged polysemantic features."
            )
        else:
            return (
                "CONCERN: Multiple critical concepts show polysemantic feature activations. "
                "Model interpretability is limited. Recommend enhanced monitoring or "
                "alternative validation approaches."
            )

    def _generate_overall_assessment(
        self,
        consistency_results: List[ConsistencyTestResult],
        monosemanticity_results: List[MonosemanticictyResult]
    ) -> Dict[str, Any]:
        """Generate overall validation assessment."""
        consistency_pass_rate = (
            sum(1 for r in consistency_results if r.passed) / len(consistency_results)
            if consistency_results else 0
        )
        mono_pass_rate = (
            sum(1 for r in monosemanticity_results if r.passed) / len(monosemanticity_results)
            if monosemanticity_results else 0
        )

        overall_pass = consistency_pass_rate >= 0.7 and mono_pass_rate >= 0.7

        return {
            "validation_status": "PASS" if overall_pass else "FAIL",
            "consistency_pass_rate": consistency_pass_rate,
            "monosemanticity_pass_rate": mono_pass_rate,
            "recommendation": (
                "Model demonstrates acceptable conceptual soundness for deployment with "
                "ongoing monitoring." if overall_pass else
                "Model requires additional validation or remediation before deployment."
            ),
            "next_steps": self._generate_next_steps(overall_pass, consistency_results, monosemanticity_results)
        }

    def _generate_next_steps(
        self,
        overall_pass: bool,
        consistency_results: List[ConsistencyTestResult],
        monosemanticity_results: List[MonosemanticictyResult]
    ) -> List[str]:
        """Generate recommended next steps based on results."""
        if overall_pass:
            return [
                "Proceed with behavioral testing and integration validation",
                "Establish baseline feature activation distributions for monitoring",
                "Schedule annual revalidation cycle",
                "Document findings in Model Risk Management framework"
            ]
        else:
            failed_consistency = [r for r in consistency_results if not r.passed]
            failed_mono = [r for r in monosemanticity_results if not r.passed]

            steps = ["Address validation failures before deployment:"]

            if failed_consistency:
                steps.append(
                    f"- Investigate {len(failed_consistency)} failed consistency tests "
                    f"for representation brittleness"
                )

            if failed_mono:
                steps.append(
                    f"- Review {len(failed_mono)} failed monosemanticity audits "
                    f"for feature interpretability issues"
                )

            steps.extend([
                "- Consider alternative models or additional fine-tuning",
                "- Expand test coverage for edge cases",
                "- Consult with MI experts on remediation strategies"
            ])

            return steps

    def _generate_markdown_report(
        self,
        report_data: Dict[str, Any],
        model_id: str
    ) -> Path:
        """Generate markdown version of report."""
        md_template = """# {{ title }}
## {{ subtitle }}

**Model:** {{ model_id }}
**Report Date:** {{ report_date }}
**Version:** {{ version }}

---

## Executive Summary

**Validation Status:** {{ validation_results.overall_assessment.validation_status }}

{{ validation_results.overall_assessment.recommendation }}

### Key Metrics

- **Feature Consistency Pass Rate:** {{ "%.1f"|format(validation_results.feature_consistency_test.pass_rate * 100) }}%
- **Monosemanticity Pass Rate:** {{ "%.1f"|format(validation_results.monosemanticity_audit.pass_rate * 100) }}%
- **Concepts Tested:** {{ validation_results.feature_consistency_test.total_tests }}
- **Critical Concepts Audited:** {{ validation_results.monosemanticity_audit.total_concepts_audited }}

---

## 1. Conceptual Soundness Evaluation (SR 11-7)

### Objective

{{ conceptual_soundness.objective }}

### Methodology

**Approach:** {{ conceptual_soundness.methodology.approach }}

{% for technique in conceptual_soundness.methodology.techniques %}
#### {{ technique.name }}

{{ technique.description }}

**SR 11-7 Relevance:** {{ technique.sr11_7_relevance }}

{% endfor %}

### Rationale

{{ conceptual_soundness.rationale }}

---

## 2. Validation Results

### Feature Consistency Test

- **Total Tests:** {{ validation_results.feature_consistency_test.total_tests }}
- **Passed:** {{ validation_results.feature_consistency_test.passed }}
- **Failed:** {{ validation_results.feature_consistency_test.failed }}
- **Pass Rate:** {{ "%.1f"|format(validation_results.feature_consistency_test.pass_rate * 100) }}%
- **Average Consistency Score:** {{ "%.3f"|format(validation_results.feature_consistency_test.average_consistency_score) }}

**Interpretation:** {{ validation_results.feature_consistency_test.interpretation }}

### Monosemanticity Audit

- **Total Concepts:** {{ validation_results.monosemanticity_audit.total_concepts_audited }}
- **Passed:** {{ validation_results.monosemanticity_audit.passed }}
- **Failed:** {{ validation_results.monosemanticity_audit.failed }}
- **High Risk Concepts:** {{ validation_results.monosemanticity_audit.high_risk_concepts }}
- **Pass Rate:** {{ "%.1f"|format(validation_results.monosemanticity_audit.pass_rate * 100) }}%

**Interpretation:** {{ validation_results.monosemanticity_audit.interpretation }}

---

## 3. Model Development Documentation

### Model Information

- **Model ID:** {{ model_documentation.model_information.model_id }}
- **Model Type:** {{ model_documentation.model_information.model_type }}
- **SAE Approach:** {{ model_documentation.model_information.sae_approach }}

### SAEs Used

{% for sae in model_documentation.saes_used %}
- {{ sae.model_id }} / {{ sae.sae_id }} (Layer {{ sae.layer }})
{% endfor %}

### SAE Selection Rationale

{{ model_documentation.sae_selection_rationale }}

---

## 4. Assumptions & Limitations

### Key Assumptions

{% for assumption in assumptions_limitations.key_assumptions %}
- {{ assumption }}
{% endfor %}

### Limitations

{% for limitation in assumptions_limitations.limitations %}
- {{ limitation }}
{% endfor %}

### Mitigation Strategies

{% for strategy in assumptions_limitations.mitigation_strategies %}
- {{ strategy }}
{% endfor %}

---

## 5. Ongoing Monitoring Framework

**Approach:** {{ monitoring_framework.monitoring_approach }}

### Triggers for Revalidation

{% for trigger in monitoring_framework.triggers_for_revalidation %}
- {{ trigger }}
{% endfor %}

### Monitoring Metrics

{% for metric in monitoring_framework.monitoring_metrics %}
- {{ metric }}
{% endfor %}

**Backtesting Analog:** {{ monitoring_framework.backtesting_analog }}

---

## 6. Governance & Independent Review

**Validation Ownership:** {{ governance.validation_ownership }}

**Independence:** {{ governance.independence }}

### Required Expertise

{% for expertise in governance.required_expertise %}
- {{ expertise }}
{% endfor %}

### Review Cadence

- **Annual Review:** {{ governance.review_cadence.annual_review }}
- **Triggered Review:** {{ governance.review_cadence.triggered_review }}
- **Ongoing Monitoring:** {{ governance.review_cadence.ongoing_monitoring }}

### Escalation Criteria

{% for criterion in governance.escalation_criteria %}
- {{ criterion }}
{% endfor %}

---

## Next Steps

{% for step in validation_results.overall_assessment.next_steps %}
{{ step }}
{% endfor %}

---

*Report generated by SR 11-7 MI Testing Framework*
*Framework Version: 0.1.0*
"""

        template = Template(md_template)
        markdown_content = template.render(**report_data)

        md_path = self.output_dir / f"sr11_7_report_{model_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md"
        with open(md_path, 'w') as f:
            f.write(markdown_content)

        return md_path
