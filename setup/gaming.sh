#!/bin/bash
# Prepares the gaming experiment, in third_party/: builds llama.cpp, and downloads the two language models for this GPU.
#
# This takes 7 GB of disk space for the RTX 4090, and 45 GB for the A800. If it is interrupted, start it again. If Hugging
# Face is slow, HUB can be a mirror: HUB=https://hf-mirror.com setup/gaming.sh
set -eEuo pipefail
cd "$(dirname "$0")/.." && mkdir -p third_party/models && cd third_party
export PATH=$PATH:/usr/local/cuda/bin
trap 'echo "This did not work. If there is no reason above, it is at the end of a log in $PWD/llama.cpp" >&2' ERR
gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -n 1)

echo "== llama.cpp"
[ -d llama.cpp ] || git clone -q -c advice.detachedHead=false --depth 1 --branch b6150 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$(tr -d . <<< "${gpu##*, }")" \
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF > llama.cpp/configure.log
cmake --build llama.cpp/build -j "$(nproc)" > llama.cpp/build.log

model() {  # repository, file, checksum, and the name that it gets here
    local to=models/${4:-$2}
    [ -f "$to" ] && return
    echo "== $2"
    curl -fL -C - --retry 10 -o "$to.part" "${HUB:-https://huggingface.co}/$1/resolve/main/$2"
    if ! sha256sum --quiet -c <<< "$3  $to.part"; then
        rm "$to.part"
        echo "This download was broken. Start the script again" >&2
        exit 1
    fi
    mv "$to.part" "$to"
}

case $gpu in
*4090*)
    model Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
    model bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf 65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423 qwen2.5-7b-q4.gguf
    ;;
*A800*)
    while read -r size part checksum; do
        model "Qwen/Qwen2.5-${size^^}-Instruct-GGUF" "qwen2.5-$size-instruct-fp16-$part.gguf" "$checksum"
    done <<< "7b 00001-of-00004 134386a760a6b4b69dfe7e7139d96b56c490455e0f66cfb53ce5ec406a5dca6f
7b 00002-of-00004 d62b2aebad493fc1dc37cf04f264a370d1557a710f5ed34fb4c66d180c823cc4
7b 00003-of-00004 09176e706fb2ef2bf4d65529ee32ae0549e00e517bdfd54fcc5cc9919b59995c
7b 00004-of-00004 cd60424ae5289f18906d36272d44e93de49c3ddd3f88826a2f24ce1e06502f97
14b 00001-of-00008 18ccd380458642716373134dd9aeb194bf11b97085c5ce78aaec768f0f2a51aa
14b 00002-of-00008 d55f0a9808ebe5fde158e904884dd3f227e10d36df3598c9582f1bd8a84d0523
14b 00003-of-00008 db6e3e4466ece09a65577a1611ff569f751d2677dd4ae4b21c2156e6db8e3513
14b 00004-of-00008 bf402e7f26ed075863a2cf1c203f6f81a88224a8dc27f3a1e12c07f4a15716ff
14b 00005-of-00008 f17a7615d7518b93072e6cde7b382e47dc142a81e59a4595d4b00104dce78f8a
14b 00006-of-00008 dbbaf1f47f920ad0aab9e1e17cd3d40e5f7b0815e584e7992766b5f3180f776f
14b 00007-of-00008 62bd5a129ed80ffdab24158e8db4ac54f72f8fbef0283c2cc3eb05a3be6f8a08
14b 00008-of-00008 4a5e06a3d286001c3cfc95aa2fe991db58062f8775bfaeca7a66e43d980b51b6"
    ;;
*)
    echo "The gaming experiment runs on an RTX 4090 or an A800, but this is: $gpu" >&2
    exit 1
    ;;
esac
echo "The gaming experiment is ready"
