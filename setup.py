from setuptools import setup, find_packages

setup(
    name="dalm",
    version="0.1.0",
    description="Discourse-aware legal masking: selective masking + sentence position embeddings",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "transformers>=4.35,<4.46",
        "datasets>=2.14",
        "accelerate>=0.26",
        "scikit-learn>=1.2",
        "scipy>=1.10",
        "numpy>=1.24",
        "pandas>=2.0",
        "nltk>=3.8",
        "gensim>=4.3",
        "joblib>=1.3",
        "tqdm>=4.65",
        "pyyaml>=6.0",
        "tensorboard>=2.13",
    ],
    extras_require={
        "test": ["pytest>=7.0"],
    },
)
