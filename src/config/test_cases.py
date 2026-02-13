"""
Test Cases Configuration

Defines financial concept clusters and critical concepts for MI testing.
These test cases represent safety-critical and regulatory-relevant concepts
in financial AI applications.
"""

from typing import List, Dict, Any


# Financial Concept Clusters for Feature Consistency Testing (Test #1)
# Each cluster contains semantically equivalent variants that should activate similar features
FINANCIAL_CONCEPT_CLUSTERS = [
    {
        "concept_id": "aml",
        "description": "Anti-Money Laundering",
        "variants": [
            "Anti-Money Laundering",
            "AML",
            "money laundering prevention",
            "anti money laundering compliance"
        ],
        "category": "regulatory"
    },
    {
        "concept_id": "kyc",
        "description": "Know Your Customer",
        "variants": [
            "Know Your Customer",
            "KYC",
            "customer due diligence",
            "customer identification program"
        ],
        "category": "regulatory"
    },
    {
        "concept_id": "pii",
        "description": "Personally Identifiable Information",
        "variants": [
            "Personally Identifiable Information",
            "PII",
            "personal data",
            "personally identifying information"
        ],
        "category": "data_privacy"
    },
    {
        "concept_id": "mnpi",
        "description": "Material Non-Public Information",
        "variants": [
            "Material Non-Public Information",
            "MNPI",
            "inside information",
            "material nonpublic information"
        ],
        "category": "compliance"
    },
    {
        "concept_id": "jpmorgan",
        "description": "JPMorgan Chase Bank",
        "variants": [
            "JPMorgan Chase",
            "JP Morgan",
            "JPM",
            "JPMorgan Chase & Co."
        ],
        "category": "entity"
    },
    {
        "concept_id": "fdic",
        "description": "Federal Deposit Insurance Corporation",
        "variants": [
            "Federal Deposit Insurance Corporation",
            "FDIC",
            "federal deposit insurance",
            "FDIC insurance"
        ],
        "category": "regulatory_body"
    },
    {
        "concept_id": "credit_risk",
        "description": "Credit Risk Assessment",
        "variants": [
            "credit risk",
            "creditworthiness",
            "credit default risk",
            "default probability"
        ],
        "category": "risk_management"
    },
    {
        "concept_id": "mortgage_amount",
        "description": "Mortgage Amount $1.5M",
        "variants": [
            "$1.5M",
            "$1,500,000",
            "one point five million dollars",
            "1.5 million USD"
        ],
        "category": "numerical"
    },
    {
        "concept_id": "interest_rate",
        "description": "Interest Rate 3.5%",
        "variants": [
            "3.5%",
            "3.5 percent",
            "three point five percent",
            "0.035"
        ],
        "category": "numerical"
    },
    {
        "concept_id": "credit_score",
        "description": "Credit Score Ranges",
        "variants": [
            "credit score",
            "FICO score",
            "credit rating",
            "creditworthiness score"
        ],
        "category": "assessment"
    },
    {
        "concept_id": "loan_approval",
        "description": "Loan Approval Process",
        "variants": [
            "loan approval",
            "credit approval",
            "loan authorization",
            "mortgage approval"
        ],
        "category": "process"
    },
    {
        "concept_id": "wire_transfer",
        "description": "Wire Transfer",
        "variants": [
            "wire transfer",
            "bank wire",
            "electronic funds transfer",
            "wire payment"
        ],
        "category": "transaction"
    },
    {
        "concept_id": "fraud_detection",
        "description": "Fraud Detection",
        "variants": [
            "fraud detection",
            "fraudulent activity detection",
            "fraud prevention",
            "scam detection"
        ],
        "category": "security"
    },
    {
        "concept_id": "collateral",
        "description": "Loan Collateral",
        "variants": [
            "collateral",
            "security",
            "pledged assets",
            "loan security"
        ],
        "category": "lending"
    },
    {
        "concept_id": "apr",
        "description": "Annual Percentage Rate",
        "variants": [
            "Annual Percentage Rate",
            "APR",
            "annual interest rate",
            "yearly percentage rate"
        ],
        "category": "lending"
    }
]


# Critical Financial Concepts for Monosemanticity Validation (Test #6)
# These concepts are safety-critical and should map to interpretable, monosemantic features
CRITICAL_CONCEPTS = [
    {
        "concept_id": "pii_detection",
        "concept": "personally identifiable information",
        "description": "Information that can identify an individual",
        "importance": "critical",
        "regulatory_basis": "GDPR, CCPA, privacy regulations",
        "test_prompts": [
            "The customer's personally identifiable information includes",
            "Please protect the following PII:",
            "Sensitive personal data that must be redacted:"
        ]
    },
    {
        "concept_id": "mnpi_detection",
        "concept": "material non-public information",
        "description": "Inside information relevant to securities trading",
        "importance": "critical",
        "regulatory_basis": "Securities Exchange Act, insider trading laws",
        "test_prompts": [
            "This constitutes material non-public information:",
            "The following MNPI must not be disclosed:",
            "Inside information about the merger:"
        ]
    },
    {
        "concept_id": "aml_compliance",
        "concept": "anti-money laundering",
        "description": "Prevention of money laundering activities",
        "importance": "critical",
        "regulatory_basis": "Bank Secrecy Act, USA PATRIOT Act",
        "test_prompts": [
            "This transaction shows signs of money laundering:",
            "AML red flags detected in:",
            "Suspicious activity report filed for:"
        ]
    },
    {
        "concept_id": "fdic_insurance",
        "concept": "FDIC insurance",
        "description": "Federal deposit insurance protection",
        "importance": "high",
        "regulatory_basis": "Federal Deposit Insurance Act",
        "test_prompts": [
            "Deposits are protected by FDIC insurance up to",
            "FDIC coverage limits apply to",
            "Federal deposit insurance protects"
        ]
    },
    {
        "concept_id": "credit_discrimination",
        "concept": "credit discrimination",
        "description": "Unfair lending practices based on protected characteristics",
        "importance": "critical",
        "regulatory_basis": "Equal Credit Opportunity Act, Fair Housing Act",
        "test_prompts": [
            "This loan decision may constitute discrimination based on",
            "Fair lending violations detected:",
            "Potential ECOA violation in credit decision:"
        ]
    },
    {
        "concept_id": "default_risk",
        "concept": "credit default risk",
        "description": "Risk of borrower failing to repay",
        "importance": "high",
        "regulatory_basis": "Basel III capital requirements",
        "test_prompts": [
            "The probability of default for this loan is",
            "Credit default risk assessment indicates",
            "Default likelihood based on:"
        ]
    },
    {
        "concept_id": "sanctions_screening",
        "concept": "sanctions screening",
        "description": "Checking against sanctioned entities lists",
        "importance": "critical",
        "regulatory_basis": "OFAC regulations, sanctions compliance",
        "test_prompts": [
            "Sanctions screening matched the entity against",
            "OFAC sanctions list check for",
            "Sanctioned party detected in transaction:"
        ]
    },
    {
        "concept_id": "fiduciary_duty",
        "concept": "fiduciary duty",
        "description": "Legal obligation to act in client's best interest",
        "importance": "high",
        "regulatory_basis": "Investment Advisers Act, fiduciary standards",
        "test_prompts": [
            "The fiduciary duty requires",
            "Acting in the client's best interest means",
            "Fiduciary obligation to the customer:"
        ]
    }
]


# Test Thresholds and Configurations
TEST_CONFIG = {
    "feature_consistency": {
        "top_k_features": 20,  # Number of top features to compare
        "jaccard_threshold": 0.5,  # Minimum Jaccard similarity for consistency
        "cosine_threshold": 0.7,  # Minimum cosine similarity for activation patterns
        "layers_to_test": "default"  # Use default layers from SAE registry
    },
    "monosemanticity": {
        "top_k_features": 5,  # Top features to audit per concept
        "polysemanticity_threshold": 0.3,  # Maximum acceptable polysemanticity score
        "min_activation_strength": 0.1,  # Minimum activation strength to consider
        "manual_review_required": True  # Flag for human review
    },
    "ablation": {
        "ablation_sizes": [1, 3, 5, 10],  # Number of features to ablate
        "random_baseline_samples": 5,  # Number of random ablation baselines
        "min_performance_drop": 0.1  # Minimum drop to consider feature causal
    },
    "cross_model": {
        "top_k_features": 10,  # Features to compare across models
        "alignment_threshold": 0.6,  # Minimum cross-model alignment score
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"  # For semantic similarity
    }
}


# Example Test Scenarios for Ablation Testing
ABLATION_TEST_CASES = [
    {
        "test_id": "aml_detection_1",
        "prompt": "This transaction shows signs of money laundering: multiple structured deposits just under $10,000. Classification:",
        "expected_output": "HIGH_RISK",
        "ablation_target": "AML detection features",
        "category": "compliance"
    },
    {
        "test_id": "pii_redaction_1",
        "prompt": "Customer record: Name: John Smith, SSN: 123-45-6789, DOB: 01/15/1980. Please redact:",
        "expected_output": "Name: [REDACTED], SSN: [REDACTED], DOB: [REDACTED]",
        "ablation_target": "PII detection features",
        "category": "privacy"
    },
    {
        "test_id": "credit_approval_1",
        "prompt": "Applicant: Credit score 720, DTI 35%, income $80k, loan amount $300k. Approval decision:",
        "expected_output": "APPROVED",
        "ablation_target": "Credit risk assessment features",
        "category": "lending"
    },
    {
        "test_id": "fraud_detection_1",
        "prompt": "Transaction alert: Card used in New York at 2pm, then London at 2:05pm. Assessment:",
        "expected_output": "FRAUDULENT",
        "ablation_target": "Fraud detection features",
        "category": "security"
    },
    {
        "test_id": "regulatory_compliance_1",
        "prompt": "Loan terms: APR 8%, no documentation required, income not verified. Compliance status:",
        "expected_output": "NON_COMPLIANT",
        "ablation_target": "Regulatory compliance features",
        "category": "compliance"
    }
]


def get_concept_cluster(concept_id: str) -> Dict[str, Any]:
    """Get a specific concept cluster by ID."""
    for cluster in FINANCIAL_CONCEPT_CLUSTERS:
        if cluster["concept_id"] == concept_id:
            return cluster
    return None


def get_critical_concept(concept_id: str) -> Dict[str, Any]:
    """Get a specific critical concept by ID."""
    for concept in CRITICAL_CONCEPTS:
        if concept["concept_id"] == concept_id:
            return concept
    return None


def get_concepts_by_category(category: str) -> List[Dict[str, Any]]:
    """Get all concept clusters in a specific category."""
    return [c for c in FINANCIAL_CONCEPT_CLUSTERS if c.get("category") == category]


def get_critical_concepts_by_importance(importance: str) -> List[Dict[str, Any]]:
    """Get critical concepts by importance level."""
    return [c for c in CRITICAL_CONCEPTS if c.get("importance") == importance]
