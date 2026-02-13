"""
Setup configuration for SR 11-7 MI Testing Framework
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text() if readme_file.exists() else ""

setup(
    name="sr11-7-mi-testing",
    version="0.1.0",
    description="SR 11-7 Compliant Mechanistic Interpretability Testing Framework for Foundation Models",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Model Risk Management Team",
    python_requires=">=3.8",
    packages=find_packages(include=["src", "src.*"]),
    install_requires=[
        "neuronpedia>=0.1.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "requests>=2.31.0",
        "aiohttp>=3.9.0",
        "scikit-learn>=1.3.0",
        "torch>=2.0.0",
        "sentence-transformers>=2.2.0",
        "transformers>=4.30.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "python-dotenv>=1.0.0",
        "pyyaml>=6.0",
        "jinja2>=3.1.0",
        "markdown>=3.4.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-asyncio>=0.21.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "sr11-7-test=main:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Financial and Insurance Industry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
