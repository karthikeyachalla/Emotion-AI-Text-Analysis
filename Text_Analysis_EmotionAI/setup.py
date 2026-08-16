from setuptools import setup, find_packages

setup(
    name="emotion-triage-ai",
    version="1.0.0",
    description="Production-grade RoBERTa Conversational Emotion AI & Dynamic SLA Triage Library",
    author="Karthikeya Challa",
    author_email="karthikeya.challa_2027@woxsen.edu.in",
    url="https://github.com/karthikeyachalla/Emotion-AI-Text-Analysis",
    packages=find_packages(),
    py_modules=["config", "model", "inference", "trajectory_tracker"],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.22.0",
        "scikit-learn>=1.0.0",
        "fastapi>=0.95.0",
        "pydantic>=1.10.0",
        "uvicorn>=0.20.0",
        "requests>=2.28.0"
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Communications :: Chat",
    ],
)
