from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "robolab_fetch",
            ["src/bindings.cpp"],
            include_dirs=["include"],
            depends=["include/fetch_control.hpp"],
            cxx_std=20,
            extra_compile_args=["-ffp-contract=off"],
        )
    ],
)
