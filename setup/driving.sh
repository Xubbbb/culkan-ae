#!/bin/bash
# Prepares the driving experiment, on the Jetson and in third_party/: downloads the network, and prepares it for TensorRT.
#
# This takes 3 GB of disk space. If it is interrupted, start it again.
set -euo pipefail
cd "$(dirname "$0")/.." && mkdir -p third_party && cd third_party
trap 'echo "This did not work. If there is no reason above, it is at the end of $PWD/trtexec.log" >&2' ERR
[ ! -f segformer_b0.engine ] || { echo "The driving experiment is ready"; exit; }

if [ ! -f segformer_b0.onnx ]; then
    echo "== The network"
    python3 -m venv export
    export/bin/pip install -q torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
    export/bin/pip install -q transformers==5.16.1 onnx==1.22.0
    export/bin/python ../experiments/programs/driving/export_network.py segformer_b0.part
    mv segformer_b0.part segformer_b0.onnx
fi

echo "== TensorRT (trtexec.log)"
# This limits the shared memory of each kernel to 48 KiB. Kernels with more do not work in intra-SM mode, which is one of the setups.
/usr/src/tensorrt/bin/trtexec --onnx=segformer_b0.onnx --saveEngine=segformer_b0.part --fp16 --memPoolSize=tacticSharedMem:49152B > trtexec.log
mv segformer_b0.part segformer_b0.engine
echo "The driving experiment is ready"
