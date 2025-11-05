from setuptools import setup, find_packages

setup(
    name="warg_common",
    version="0.1.3",
    description="Abstractions for use across WARG's repositories.",
    author="WARG",
    author_email="t47chen@uwaterloo.ca",
    packages=find_packages(include=["warg_common", "warg_common.*"]),
    install_requires=[
        "fastcrc==0.3.2",
        "lxml==6.0.2",
        "monotonic==1.6",
        "pymavlink==2.4.49",
        "numpy>=1.20.0",
        "opencv-python>=4.5.0",
    ],
)
