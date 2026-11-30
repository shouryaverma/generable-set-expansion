#!/usr/bin/env bash
# Builds the DGL 2.5 wheel against torch 2.7.1 (CUDA 12.8 build) into third_party/wheels.
# Run through "pixi run build" so the CUDA 12.9 toolchain of this folder's environment is used.
#   CUDA_ARCHS  compute capabilities without the dot, separated by spaces. Default: the local GPU
#               (120 on the RTX 5070 Ti, 89 on the RTX 4090). "89 120" builds one wheel for both.
#   CUDA_HOME   a CUDA 12 toolkit. Default: this environment's toolkit, otherwise the first of
#               /usr/local/cuda-12.8, /usr/local/cuda-12.9 and /usr/local/cuda with nvcc.
#               The system CUDA is only read, never changed.
#   JOBS        parallel compile jobs. Default half the cores.
set -euo pipefail

BUILD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${BUILD_DIR}/../.." && pwd)"
DGL_SRC="${BUILD_DIR}/dgl"
WHEEL_DIR="${PROJECT_ROOT}/third_party/wheels"
DGL_COMMIT="3d16000b4170fa741ed9e9667f22ba84d3493026"
JOBS="${JOBS:-$(( $(nproc) / 2 ))}"
CUDA_ARCHS="${CUDA_ARCHS:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')}"

if [ -z "${CUDA_HOME:-}" ]; then
    for d in "${CONDA_PREFIX:-}" /usr/local/cuda-12.8 /usr/local/cuda-12.9 /usr/local/cuda; do
        if [ -n "${d}" ] && [ -x "${d}/bin/nvcc" ]; then
            CUDA_HOME="${d}"
            break
        fi
    done
fi
if [ -z "${CUDA_HOME:-}" ] || [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
    echo "no CUDA 12 toolkit with nvcc found, run through pixi run build or set CUDA_HOME" >&2
    exit 1
fi
NVCC_VERSION="$("${CUDA_HOME}/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
case "${NVCC_VERSION}" in
    12.*) ;;
    *) echo "need a CUDA 12 toolkit, found ${NVCC_VERSION} in ${CUDA_HOME}" >&2; exit 1 ;;
esac

# conda-forge keeps the CUDA headers in targets/x86_64-linux/include. DGL's FindCUDA looks only in
# <root>/include and torch's FindCUDAToolkit looks in <root>/targets/x86_64-linux/include, so the
# toolkit is presented with both layouts as links in cuda_root.
if [ ! -f "${CUDA_HOME}/include/cuda_runtime.h" ] && [ -f "${CUDA_HOME}/targets/x86_64-linux/include/cuda_runtime.h" ]; then
    ROOT="${BUILD_DIR}/cuda_root"
    rm -rf "${ROOT}"
    mkdir -p "${ROOT}"
    ln -sfn "${CUDA_HOME}/bin" "${ROOT}/bin"
    ln -sfn "${CUDA_HOME}/targets/x86_64-linux/include" "${ROOT}/include"
    ln -sfn "${CUDA_HOME}/targets" "${ROOT}/targets"
    ln -sfn "${CUDA_HOME}/lib" "${ROOT}/lib64"
    if [ -d "${CUDA_HOME}/nvvm" ]; then
        ln -sfn "${CUDA_HOME}/nvvm" "${ROOT}/nvvm"
    fi
    CUDA_HOME="${ROOT}"
fi

export CUDA_HOME
export PATH="${CUDA_HOME}/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="$(for a in ${CUDA_ARCHS}; do printf '%s.%s;' "${a%?}" "${a: -1}"; done | sed 's/;$//')"
PTX="${CUDA_ARCHS##* }"
echo "building DGL for sm ${CUDA_ARCHS} (torch ${TORCH_CUDA_ARCH_LIST}, PTX ${PTX}) with CUDA ${NVCC_VERSION} in ${CUDA_HOME}, ${JOBS} jobs"

if [ ! -d "${DGL_SRC}/.git" ]; then
    git clone https://github.com/dmlc/dgl.git "${DGL_SRC}"
fi
git -C "${DGL_SRC}" fetch origin
git -C "${DGL_SRC}" checkout "${DGL_COMMIT}"
git -C "${DGL_SRC}" submodule update --init --recursive

# Torch's CMake looks for the NVTX3 headers only in <project>/third_party/NVTX/c/include and
# otherwise links the old libnvToolsExt, which CUDA 12.9 no longer ships. Link the toolkit's
# nvtx3 headers there for every project that loads torch.
if [ -d "${CUDA_HOME}/include/nvtx3" ]; then
    for p in "${DGL_SRC}/dgl_sparse" "${DGL_SRC}/tensoradapter/pytorch"; do
        mkdir -p "${p}/third_party/NVTX/c/include"
        ln -sfn "${CUDA_HOME}/include/nvtx3" "${p}/third_party/NVTX/c/include/nvtx3"
    done
fi

rm -rf "${DGL_SRC}/build" "${DGL_SRC}/dgl_sparse/build" "${DGL_SRC}/tensoradapter/pytorch/build"
mkdir -p "${DGL_SRC}/build"
cd "${DGL_SRC}/build"
cmake .. \
    -DBUILD_TYPE=release \
    -DUSE_CUDA=ON \
    -DCUDA_TOOLKIT_ROOT_DIR="${CUDA_HOME}" \
    -DCUDA_ARCH_NAME=Manual \
    -DCUDA_ARCH_BIN="${CUDA_ARCHS}" \
    -DCUDA_ARCH_PTX="${PTX}" \
    -DBUILD_GRAPHBOLT=OFF \
    -DTORCH_PYTHON_INTERPS="$(command -v python)"
make -j"${JOBS}"

cd "${DGL_SRC}/python"
rm -rf build dist dgl.egg-info
python setup.py bdist_wheel
mkdir -p "${WHEEL_DIR}"
cp dist/dgl-2.5-cp311-cp311-linux_x86_64.whl "${WHEEL_DIR}/"