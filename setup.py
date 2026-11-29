import os

from Cython.Build import cythonize
from setuptools import Extension, setup

COMPILER_DIRECTIVES = {
    "language_level": "3",
    "boundscheck": False,
    "wraparound": False,
    "cdivision": True,
    "initializedcheck": False,
    "nonecheck": False,
}

EXTRA_COMPILE_ARGS = ["-O3"]
if os.environ.get("CATFISH_NATIVE", "0") == "1":
    EXTRA_COMPILE_ARGS.append("-march=native")

EXTENSIONS = [
    Extension(
        "cesso.engine.attacks",
        ["src/cesso/engine/attacks.pyx"],
        extra_compile_args=EXTRA_COMPILE_ARGS,
    ),
    Extension(
        "cesso.engine.position",
        ["src/cesso/engine/position.pyx"],
        extra_compile_args=EXTRA_COMPILE_ARGS,
    ),
    Extension(
        "cesso.engine.evaluation",
        ["src/cesso/engine/evaluation.pyx"],
        extra_compile_args=EXTRA_COMPILE_ARGS,
    ),
    Extension(
        "cesso.engine.search",
        ["src/cesso/engine/search.pyx"],
        extra_compile_args=EXTRA_COMPILE_ARGS,
    ),
    Extension(
        "catfish.engine.nnue",
        ["src/catfish/engine/nnue.pyx"],
        extra_compile_args=EXTRA_COMPILE_ARGS,
    ),
    Extension(
        "catfish.engine.search",
        ["src/catfish/engine/search.pyx"],
        extra_compile_args=EXTRA_COMPILE_ARGS,
    ),
]

setup(
    ext_modules=cythonize(EXTENSIONS, compiler_directives=COMPILER_DIRECTIVES),
)
