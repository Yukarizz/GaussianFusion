#!/bin/bash
# 在服务器上编译安装 gsplat（2D Gaussian 版本，匹配 GaussianFusion 项目）
set -e
E=/home/zeyang/.conda/envs/gaussianfusion
SRC=/home/athena/code/gsplat

export CUDA_HOME="$E"
export PATH="$E/bin:$PATH"
export CC="$E/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$E/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST="8.6"
export MAX_JOBS=8
export TMPDIR=/home/zeyang/tmp

cd "$SRC"
echo "=== 开始编译 gsplat ==="
echo "nvcc: $(nvcc --version | tail -2 | head -1)"
echo "gcc : $($CC --version | head -1)"
echo "arch: $TORCH_CUDA_ARCH_LIST"

# 跳过 build isolation，直接用环境里的 torch 编译
"$E/bin/python" -m pip install -e . --no-build-isolation --no-deps -v 2>&1 | tail -60
echo "=== PIP_EXIT=$? ==="
