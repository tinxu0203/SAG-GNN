from setuptools import setup, find_packages


setup(
    name="saggnn",
    version="0.1.0",
    description="SAGGNN project",
    packages=find_packages(),
    install_requires=[
        "bpnpnet @ git+https://github.com/SergioRAgostinho/bpnpnet.git@package#egg=bpnpnet",
        "numpy",
        "opencv-python",
        "Pillow",
        "pytorch-lightning",
        "scipy",
        "tqdm",
    ],
    extras_require={
        "full": [
            "wget",
            "colmap @ git+https://github.com/SergioRAgostinho/colmap.git@python-packaging#egg=colmap",
        ],
    },
    python_requires=">=3.7",
)