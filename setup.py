from setuptools import setup, find_packages

setup(
    name="mm-dataforge",
    version="0.1.0",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.36.0",
        "pillow>=10.0.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "openai>=1.0.0",
        "datasets>=2.14.0",
        "jsonlines>=4.0.0",
    ],
    entry_points={
        "console_scripts": [
            "mm-forge=scripts.generate_dataset:main",
        ],
    },
    author="尊嘟假嘟",
    description="Compositional multimodal reasoning dataset builder with automated QC",
    license="Apache-2.0",
)
