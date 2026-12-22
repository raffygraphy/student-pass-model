from pathlib import Path

from setuptools import find_packages, setup

# ---------------------------------------------------------------------------
# Package metadata (edit these)
# ---------------------------------------------------------------------------
NAME = "student_model"
DESCRIPTION = "Predicts whether a student passes or fails (MLOps Bootcamp practice package)"
URL = "https://github.com/raffygraphy/student-pass-model"
EMAIL = "you@example.com"  # TODO: your email
AUTHOR = "Al-Raffy"  # TODO: change if you want your full name
REQUIRES_PYTHON = ">=3.10"
LICENSE = "MIT"

ROOT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT_DIR / NAME

# Version comes from student_model/VERSION (single source of truth)
with open(PACKAGE_DIR / "VERSION") as f:
    VERSION = f.read().strip()

# README becomes the long description shown on PyPI
with open(ROOT_DIR / "README.md", encoding="utf-8") as f:
    LONG_DESCRIPTION = f.read()


def list_reqs(fname="requirements.txt"):
    """Read requirements.txt, skipping comments, blank lines and test-only tools."""
    test_only = {"pytest"}
    reqs = []
    with open(ROOT_DIR / fname) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name = line.split("==")[0].split(">=")[0].strip()
            if name in test_only:
                continue
            reqs.append(line)
    return reqs


setup(
    name=NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author=AUTHOR,
    author_email=EMAIL,
    url=URL,
    license=LICENSE,
    python_requires=REQUIRES_PYTHON,
    packages=find_packages(exclude=("tests",)),
    include_package_data=True,  # ship the files listed in MANIFEST.in
    install_requires=list_reqs(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
