#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
from glob import glob

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError

nepy_cpp_module = Pybind11Extension(
    '_nepy',
    ['src/nepy/nepy.cpp'],
    depends=sorted(glob('src/nepy/*.cpp')) + sorted(glob('src/nepy/*.h')),
    language='c++')


def has_flag(compiler, flagname):
    """
    Returns a boolean indicating whether a flag name is supported on
    the specified compiler.
    """
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        source = os.path.join(directory, 'flag_check.cpp')
        with open(source, 'w') as f:
            f.write('int main (int argc, char **argv) { return 0; }')
        try:
            compiler.compile([source], output_dir=directory, extra_postargs=[flagname])
        except CompileError:
            return False
    return True


def cpp_flag(compiler):
    """
    Returns the -std=c++[17] compiler flag.
    """
    if has_flag(compiler, '-std=c++17'):
        return '-std=c++17'
    else:
        raise RuntimeError('Unsupported compiler -- at least C++17 support '
                           'is needed!')


class BuildExt(build_ext):
    """A custom build extension for adding compiler-specific options."""
    c_opts = {
        'msvc': ['/EHsc'],
        'unix': [],
    }

    if sys.platform == 'darwin':
        c_opts['unix'] += ['-mmacosx-version-min=10.7']

    def build_extensions(self):
        ct = self.compiler.compiler_type
        opts = self.c_opts.get(ct, [])
        if sys.platform == 'darwin':
            if has_flag(self.compiler, '-stdlib=libc++'):
                opts.append('-stdlib=libc++')
        if ct == 'unix':
            opts.append("-DVERSION_INFO='{}'"
                        .format(self.distribution.get_version()))
            opts.append(cpp_flag(self.compiler))
            if has_flag(self.compiler, '-fvisibility=hidden'):
                opts.append('-fvisibility=hidden')
            # The CFLAGS of Python carry -g, which makes the extension several
            # times larger.
            # -g0 asks for no debug information, and it comes later on the
            # command line, so it takes precedence over that -g.
            if has_flag(self.compiler, '-g0'):
                opts.append('-g0')
        elif ct == 'msvc':
            opts.append("/DVERSION_INFO=\\'{}\\'"
                        .format(self.distribution.get_version()))
        opts.append('-O3')
        opts.append('-fPIC')
        for ext in self.extensions:
            ext.extra_compile_args = opts
            ext.extra_link_args = opts
        build_ext.build_extensions(self)


if __name__ == '__main__':

    setup(
        ext_modules=[nepy_cpp_module],
        cmdclass={'build_ext': BuildExt},
    )
