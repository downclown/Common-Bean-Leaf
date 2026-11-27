from pathlib import Path

from setuptools import find_packages, setup

# strip inline comments / blank lines from requirements.txt
REQUIREMENTS = [
    line.split("#")[0].strip()
    for line in Path("requirements.txt").read_text().splitlines()
    if line.split("#")[0].strip() and not line.startswith("-")
]

setup(
    name="bean-leaf-cbam",
    version="1.0.0",
    description="Bean leaf disease classification with a CNN + CBAM attention network and Grad-CAM",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
    install_requires=REQUIREMENTS,
)
