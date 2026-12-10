# SPDX-License-Identifier: Apache-2.0
"""Build LICHT NPU fused scatter/gather extension.

The extension always uses Ascend C kernel launch path, matching CUDA's
"host launches one device kernel" structure.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ROOT = pathlib.Path(__file__).resolve().parent


def _ascend_home() -> str:
    return (os.environ.get("ASCEND_HOME_PATH")
            or os.environ.get("ASCEND_TOOLKIT_HOME")
            or os.environ.get("ASCEND_CANN_PACKAGE_PATH")
            or "/usr/local/Ascend/ascend-toolkit/latest")


def _soc_version() -> str:
    return (os.environ.get("LICHT_NPU_SOC_VERSION")
            or os.environ.get("SOC_VERSION")
            or "Ascend910B3")


class CMakeExtension(Extension):
    def __init__(self, name: str):
        super().__init__(name, sources=[])


class CMakeBuild(build_ext):
    def build_extension(self, ext: Extension) -> None:
        cmake = shutil.which("cmake")
        if cmake is None:
            raise RuntimeError("cmake is required to build AscendC NPU kernels")
        build_temp = pathlib.Path(self.build_temp).resolve()
        build_temp.mkdir(parents=True, exist_ok=True)
        output_dir = pathlib.Path(self.get_ext_fullpath(ext.name)).resolve().parent
        output_dir.mkdir(parents=True, exist_ok=True)

        cfg = "Release"
        cmake_args = [
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output_dir}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DASCEND_HOME_PATH={_ascend_home()}",
            f"-DASCEND_CANN_PACKAGE_PATH={_ascend_home()}",
            f"-DSOC_VERSION={_soc_version()}",
        ]
        subprocess.check_call([cmake, str(ROOT), *cmake_args],
                              cwd=str(build_temp))
        subprocess.check_call([cmake, "--build", ".", "--config", cfg, "-j"],
                              cwd=str(build_temp))
        kernel_libs = list(build_temp.rglob("liblicht_npu_kernels.so"))
        if not kernel_libs:
            raise RuntimeError(
                "CMake build completed but liblicht_npu_kernels.so was not "
                f"found under {build_temp}")
        for dst_dir in (output_dir, ROOT):
            shutil.copy2(kernel_libs[0], dst_dir / "liblicht_npu_kernels.so")


setup(
    name="licht_fused_scatter_npu",
    version="0.2.0",
    ext_modules=[CMakeExtension("licht_fused_scatter_npu")],
    cmdclass={"build_ext": CMakeBuild},
)
