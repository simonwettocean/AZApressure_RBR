from setuptools import setup, find_packages

setup(
    name="AZApressure_RBR",         # package name
    version="0.1.0",                # initial version
    description="Tools for processing AZA pressure data",
    author="Your Name",
    packages=find_packages(),        # automatically finds AZApressure_RBR/
    python_requires=">=3.9",
    install_requires=[               # dependencies
        "numpy",
        "pandas",
        "xarray",
        "scipy",
        "matplotlib",
    ],
)

