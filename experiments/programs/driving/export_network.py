#!/usr/bin/env python3
"""Downloads the network of the driving benchmark, and writes it as an ONNX file. setup/driving.sh uses this.

    python3 export_network.py segformer_b0.onnx
"""
import sys

import torch
from transformers import SegformerForSemanticSegmentation


class Network(torch.nn.Module):
    """Says for each pixel of an image what it shows, such as a road, a car or a person."""

    def __init__(self):
        super().__init__()
        self.network = SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/segformer-b0-finetuned-cityscapes-1024-1024", revision="21b3847fae21ddee674abd31129307b6a1235bd9",
            torch_dtype=torch.float32)

    def forward(self, pixel_values):
        return self.network(pixel_values=pixel_values).logits


if len(sys.argv) != 2:
    raise SystemExit(__doc__)
torch.onnx.export(Network().eval(), (torch.randn(1, 3, 1024, 1024),), sys.argv[1], input_names=["pixel_values"],
                  output_names=["logits"], opset_version=17, dynamo=False, do_constant_folding=True)
