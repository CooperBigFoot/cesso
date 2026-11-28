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

EXTENSIONS = [
    Extension(
        "cesso.engine.attacks",
        ["src/cesso/engine/attacks.pyx"],
        extra_compile_args=["-O3"],
    ),
    Extension(
        "cesso.engine.position",
        ["src/cesso/engine/position.pyx"],
        extra_compile_args=["-O3"],
    ),
    Extension(
        "cesso.engine.evaluation",
        ["src/cesso/engine/evaluation.pyx"],
        extra_compile_args=["-O3"],
    ),
    Extension(
        "cesso.engine.search",
        ["src/cesso/engine/search.pyx"],
        extra_compile_args=["-O3"],
    ),
]

setup(
    ext_modules=cythonize(EXTENSIONS, compiler_directives=COMPILER_DIRECTIVES),
)
