#!/bin/bash
# Prepares the simulation experiment, in third_party/simulation: builds PhysX 5.10 and SAPIEN, and installs ManiSkill.
#
# SAPIEN and ManiSkill are public versions with our changes from setup/patches. With them, SAPIEN works with PhysX 5.10,
# and ManiSkill can render one step while it simulates the next one.
#
# This takes 20 GB of disk space. If it is interrupted, start it again. The packages of Ubuntu that it needs are in
# README.md. PhysX does not build with CUDA 13, so the script gets the compiler of CUDA 12.8, but it does not install it.
set -eEuo pipefail
cd "$(dirname "$0")" && here=$PWD
mkdir -p ../third_party/simulation/build && cd ../third_party/simulation
exec 3>&2  # The long steps write to logs, but this message has to be seen:
trap 'echo "This did not work. If there is no reason above, it is at the end of the newest log in $PWD/build" >&3' ERR
architecture=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)
unset CPATH LIBRARY_PATH
# Some downloads are large and not needed: the pictures of PhysX, and the tests of a library that SAPIEN uses.
export GIT_LFS_SKIP_SMUDGE=1 GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=submodule.tests/cts.update GIT_CONFIG_VALUE_0=none
export CUDA_PATH=$PWD/cuda-12.8 CUDA_HOME=$PWD/cuda-12.8 PATH=$PWD/python/bin:$PWD/cuda-12.8/bin:$PATH

again() {  # GitHub does not always answer
    for _ in 1 2 3 4 5; do "$@" && return; sleep 5; done
    return 1
}

source_of() {  # folder, repository, commit, and a patch
    [ -d "$1" ] && return
    echo "== The source of $1"
    rm -rf "$1.part" && git init -q "$1.part"
    again git -C "$1.part" fetch -q --depth 1 "https://github.com/$2" "$3"
    git -C "$1.part" -c advice.detachedHead=false checkout -q FETCH_HEAD
    again git -C "$1.part" submodule -q update --init --recursive --depth 1
    [ -z "${4:-}" ] || git -C "$1.part" apply --whitespace=nowarn "$here/patches/$4"
    mv "$1.part" "$1"
}
source_of PhysX NVIDIA-Omniverse/PhysX 4f2103c3a9052906296defb12166753450ef787c
source_of SAPIEN haosulab/SAPIEN 8c5643df19798501295a781167ef886da23a6857 sapien.patch
source_of ManiSkill mani-skill/ManiSkill 62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3 maniskill.patch

if [ ! -d cuda-12.8 ]; then
    echo "== CUDA 12.8"
    rm -rf cuda-12.8.part && mkdir cuda-12.8.part
    python3 - cuda-12.8.part <<'P'
import hashlib, io, json, sys, tarfile, urllib.request
server = "https://developer.download.nvidia.com/compute/cuda/redist/"
packages = json.load(urllib.request.urlopen(server + "redistrib_12.8.0.json"))
for name in ("cuda_nvcc", "cuda_cudart", "cuda_nvtx", "cuda_cccl", "cuda_profiler_api", "libcurand"):
    package = packages[name]["linux-x86_64"]
    content = urllib.request.urlopen(server + package["relative_path"]).read()
    if hashlib.sha256(content).hexdigest() != package["sha256"]:
        sys.exit(f"The download of {name} is broken")
    with tarfile.open(fileobj=io.BytesIO(content)) as archive:
        for member in archive:
            member.name = member.name.partition("/")[2]  # without the folder of the package
            if member.name:
                archive.extract(member, sys.argv[1])
P
    ln -s lib cuda-12.8.part/lib64
    mv cuda-12.8.part cuda-12.8
fi

if [ ! -x python/bin/cmake ]; then
    echo "== Python 3.11"
    curl -fsSL --retry 10 https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.0.5-0.tar.bz2 | tar -xj bin/micromamba
    MAMBA_ROOT_PREFIX=$PWD/mamba bin/micromamba create -y -q -p "$PWD/python" -c conda-forge --override-channels python=3.11 pip cmake=3.28
    rm -r bin mamba
fi

if [ ! -f build/physx-install/lib/libPhysXGpu_64.so ]; then
    echo "== PhysX (build/physx.log)"
    {
        cmake -S PhysX/physx -B build/physx -DPHYSX_PRESET=linux-gcc -DCMAKE_BUILD_TYPE=Release -DPX_BUILDSNIPPETS=OFF -DPX_BUILDPVDRUNTIME=OFF \
            -DPX_GENERATE_STATIC_LIBRARIES=ON -DPX_GENERATE_GPU_STATIC_LIBRARIES=OFF -DCMAKE_INSTALL_PREFIX="$PWD/build/physx-install" \
            -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_PATH" -DCMAKE_CUDA_ARCHITECTURES="$architecture"
        cmake --build build/physx --target install -j "$(nproc)"
    } > build/physx.log 2>&1
fi

if ! ls SAPIEN/dist/*.whl > /dev/null 2>&1; then
    echo "== SAPIEN (build/sapien.log)"
    {
        pip install -c "$here/constraints.txt" -r SAPIEN/python/requirements.txt wheel
        cd SAPIEN
        export CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
        again python setup.py bdist_wheel --build-dir "$PWD/../build/sapien"  # This gets more from GitHub.
        cd ..
    } > build/sapien.log 2>&1
fi

echo "== ManiSkill (build/maniskill.log)"
{
    pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    pip install -c "$here/constraints.txt" SAPIEN/dist/*.whl ./ManiSkill pin
    [ -d "${MS_ASSET_DIR:-$HOME/.maniskill}/data/assets/mani_skill2_ycb" ] || python -m mani_skill.utils.download_asset ycb -y
} > build/maniskill.log 2>&1
python -c "import mani_skill.envs, sapien.physx; print('The simulation experiment is ready, with PhysX', sapien.physx.version())"
