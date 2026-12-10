# SPDX-License-Identifier: Apache-2.0
"""Export Darknet YOLOv4-tiny weights through FP32 TorchScript to ONNX."""
import argparse
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

def read_sections(path):
    sections = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("["):
            sections.append((line[1:-1], {}))
        elif line:
            key, value = line.split("=", 1)
            sections[-1][1][key.strip()] = value.strip()
    return sections


class Tiny(nn.Module):
    def __init__(self, sections):
        super().__init__()
        self.layers = nn.ModuleList()
        self.routes = {}
        self.heads = []
        channels = []
        incoming = int(sections[0][1]["channels"])
        for index, (kind, cfg) in enumerate(sections[1:]):
            layer = nn.Identity()
            outgoing = incoming
            if kind == "convolutional":
                outgoing = int(cfg["filters"])
                kernel = int(cfg["size"])
                bn = cfg.get("batch_normalize") == "1"
                conv = nn.Conv2d(incoming, outgoing, kernel, int(cfg["stride"]),
                                 kernel // 2 if cfg.get("pad") == "1" else 0,
                                 bias=not bn)
                operations = [conv]
                if bn:
                    operations.append(nn.BatchNorm2d(outgoing, eps=1e-5))
                if cfg["activation"] == "leaky":
                    operations.append(nn.LeakyReLU(0.1))
                else:
                    assert cfg["activation"] == "linear"
                layer = nn.Sequential(*operations)
            elif kind == "route":
                refs = tuple(int(ref) for ref in cfg["layers"].split(","))
                refs = tuple(index + ref if ref < 0 else ref for ref in refs)
                groups = int(cfg.get("groups", "1"))
                group = int(cfg.get("group_id", "0"))
                outgoing = sum(channels[ref] for ref in refs) // groups
                self.routes[index] = (refs, groups, group * outgoing, (group + 1) * outgoing)
            elif kind == "maxpool":
                layer = nn.MaxPool2d(int(cfg["size"]), int(cfg["stride"]))
            elif kind == "upsample":
                layer = nn.Upsample(scale_factor=int(cfg["stride"]), mode="nearest")
            else:
                assert kind == "yolo"
                self.heads.append(index)
            self.layers.append(layer)
            channels.append(outgoing)
            incoming = outgoing

    def forward(self, images):
        outputs = []
        x = images
        for index, layer in enumerate(self.layers):
            if index in self.routes:
                refs, groups, start, end = self.routes[index]
                x = outputs[refs[0]] if len(refs) == 1 else torch.cat(
                    [outputs[ref] for ref in refs], dim=1)
                if groups > 1:
                    x = x[:, start:end]
            else:
                x = layer(x)
            outputs.append(x)
        return tuple(outputs[index] for index in self.heads)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfg", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    pt = args.output_dir / "yolov4-tiny-fp32.pt"
    onnx_path = args.output_dir / "yolov4-tiny-fp32.onnx"
    for path in (pt, onnx_path):
        if path.exists() or path.is_symlink():
            parser.error(f"Output already exists: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = Tiny(read_sections(args.cfg)).eval()
    weights_path = args.weights
    assert tuple(np.fromfile(weights_path, "<i4", count=3)) == (0, 2, 5)
    weights = np.fromfile(weights_path, "<f4", offset=20)
    offset = 0
    with torch.no_grad():
        for layer in model.layers:
            if not isinstance(layer, nn.Sequential):
                continue
            conv = layer[0]
            if conv.bias is None:
                bn = layer[1]
                tensors = (bn.bias, bn.weight, bn.running_mean, bn.running_var, conv.weight)
            else:
                tensors = (conv.bias, conv.weight)
            for tensor in tensors:
                end = offset + tensor.numel()
                tensor.copy_(torch.from_numpy(weights[offset:end]).reshape_as(tensor))
                offset = end
    assert offset == weights.size, (offset, weights.size)

    example = torch.rand(1, 3, 416, 416)
    with torch.no_grad():
        torch.jit.trace(model, example).save(str(pt))
        loaded = torch.jit.load(str(pt), map_location="cpu").eval()
        assert all(x.dtype == torch.float32 for x in loaded.parameters())
        assert all(not x.is_floating_point() or x.dtype == torch.float32 for x in loaded.buffers())
        torch.onnx.export(loaded, (example,), str(onnx_path), dynamo=False,
                          input_names=["images"], output_names=["head_stride32", "head_stride16"],
                          opset_version=17)

    graph = onnx.load(onnx_path)
    onnx.checker.check_model(graph, full_check=True)
    assert all(t.data_type == onnx.TensorProto.FLOAT for t in graph.graph.initializer)
    assert all(v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
               for v in [*graph.graph.input, *graph.graph.output])
    assert graph.opset_import[0].version == 17
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    for image in (example, torch.zeros_like(example), torch.rand_like(example)):
        with torch.no_grad():
            torch_outputs = loaded(image)
            for original, reloaded in zip(model(image), torch_outputs, strict=True):
                torch.testing.assert_close(original, reloaded)
        actual_outputs = session.run(None, {"images": image.numpy()})
        for actual, expected, shape in zip(actual_outputs, torch_outputs,
                                          [(1, 255, 13, 13), (1, 255, 26, 26)], strict=True):
            assert actual.shape == shape and np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-4)
            print(shape, actual.dtype, "max_abs_error", np.max(np.abs(actual - expected.numpy())))


if __name__ == "__main__":
    main()
