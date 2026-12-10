# SPDX-License-Identifier: Apache-2.0
"""Prepare YOLOv4-tiny QDQ models and compile Ryzen AI EP contexts."""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np

from npu_common import no_overwrite
from yolov4_tiny import INPUT_SHAPE, preprocess, read_image


class CalibrationTensors:
    def __init__(self, manifest):
        data = json.loads(manifest.read_text())
        self.input_name = data['input']
        self.paths = [manifest.parent / sample['tensor'] for sample in data['samples']]
        if not self.paths:
            raise ValueError('Empty calibration manifest')
        self.rewind()

    def rewind(self):
        self.iterator = iter(self.paths)

    def get_next(self):
        path = next(self.iterator, None)
        if path is None:
            return None
        tensor = np.load(path, allow_pickle=False)
        if tensor.shape != INPUT_SHAPE or tensor.dtype != np.float32:
            raise ValueError(f'Invalid calibration tensor: {path}')
        return {self.input_name: tensor}


def split_conv18(args):
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(args.model)
    graph = model.graph
    # The Ryzen AI 1.9 integer compiler gave incorrect output for the
    # original 256-output convolution. Keep the same channel order.
    index = next(
        (i for i, node in enumerate(graph.node) if node.name == '/layers.18/0/Conv'), None
    )
    if index is None:
        raise ValueError('Expected the YOLOv4-tiny FP32 export with /layers.18/0/Conv')
    conv = graph.node[index]
    data, weight_name, bias_name = conv.input
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    weight = numpy_helper.to_array(initializers[weight_name])
    bias = numpy_helper.to_array(initializers[bias_name])
    if conv.op_type != 'Conv' or weight.shape != (256, 256, 3, 3) or bias.shape != (256,):
        raise ValueError('Unexpected YOLOv4-tiny layer 18 convolution')
    if any(
        other.name != conv.name and ({weight_name, bias_name} & set(other.input))
        for other in graph.node
    ):
        raise ValueError('Cannot replace shared convolution initializers')
    attributes = {attr.name: helper.get_attribute_value(attr) for attr in conv.attribute}
    nodes = []
    for group, (group_weight, group_bias) in enumerate(zip(np.split(weight, 2), np.split(bias, 2))):
        name = f'{conv.name}_{group}'
        new_weight, new_bias = f'{name}_weight', f'{name}_bias'
        graph.initializer.extend([numpy_helper.from_array(group_weight, new_weight),
                                  numpy_helper.from_array(group_bias, new_bias)])
        nodes.append(helper.make_node('Conv', [data, new_weight, new_bias], [f'{name}_output'],
                                      name=name, **attributes))
    nodes.append(helper.make_node('Concat', [node.output[0] for node in nodes],
                                  list(conv.output), name=f'{conv.name}_concat', axis=1))
    del graph.node[index]
    for node in reversed(nodes):
        graph.node.insert(index, node)
    for name in (weight_name, bias_name):
        graph.initializer.remove(initializers[name])
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, args.output)


def quantize(args):
    from quark.onnx import ModelQuantizer
    from quark.onnx.quantization.config.config import Config
    from quark.onnx.quantization.config.custom_config import A8W8_CONFIG, A16W8_CONFIG

    presets = {'a8w8': A8W8_CONFIG, 'a16w8': A16W8_CONFIG}
    settings = copy.deepcopy(presets[args.precision])
    if args.per_channel:
        settings.per_channel = True
    if args.keep_conv_leaky_qdq:
        settings.extra_options['RemoveQDQConvLeakyRelu'] = False
    config = Config(global_quant_config=settings)
    ModelQuantizer(config).quantize_model(str(args.model), str(args.output),
                                          CalibrationTensors(args.calibration))


def compile_context(args):
    import onnx
    import onnxruntime as ort

    provider = 'VitisAIExecutionProvider'
    if provider not in ort.get_available_providers():
        raise RuntimeError('Ryzen AI ONNX Runtime is required')
    options = ort.SessionOptions()
    options.log_severity_level = 1
    options.add_session_config_entry('ep.context_enable', '1')
    options.add_session_config_entry('ep.context_embed_mode', '1')
    options.add_session_config_entry('ep.context_file_path', str(args.output.resolve()))
    ep_options = {'enable_cache_file_io_in_mem': '0',
                  'cache_dir': str(args.output.resolve().parent / 'cache'),
                  'cache_key': args.output.stem}
    if args.config:
        ep_options['config_file'] = str(args.config.resolve())
    if args.target:
        ep_options['target'] = args.target
    if args.opt_level is not None:
        ep_options['opt_level'] = str(args.opt_level)
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=[(provider, ep_options)])
    session.disable_fallback()
    if provider not in session.get_providers():
        raise RuntimeError('Vitis AI provider failed to initialize')
    tensor, _ = preprocess(read_image(args.image))
    session.run(None, {session.get_inputs()[0].name: tensor})
    if not args.output.is_file():
        raise RuntimeError(f'Vitis AI did not produce an EP context at {args.output}')
    context = onnx.load(args.output, load_external_data=False)
    if not any(node.op_type == 'EPContext' for node in context.graph.node):
        raise RuntimeError(f'No EPContext nodes in {args.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    split = commands.add_parser('split-conv18', help='Rewrite layer 18 before integer quantization')
    split.set_defaults(operation=split_conv18)
    quant = commands.add_parser('quantize')
    quant.set_defaults(operation=quantize)
    quant.add_argument('--precision', choices=('a8w8', 'a16w8'), required=True)
    quant.add_argument('--calibration', type=Path, required=True)
    quant.add_argument('--per-channel', action='store_true', help='Quantize weights per output channel')
    quant.add_argument('--keep-conv-leaky-qdq', action='store_true',
                       help='Keep activation QDQ between convolution and LeakyReLU')
    compile_cmd = commands.add_parser('compile')
    compile_cmd.set_defaults(operation=compile_context)
    compile_cmd.add_argument('--image', type=Path, required=True)
    compile_cmd.add_argument('--config', type=Path)
    compile_cmd.add_argument('--target', choices=('X1', 'X2'))
    compile_cmd.add_argument('--opt-level', type=int, choices=(0, 1, 2, 3))
    for command in (split, quant, compile_cmd):
        command.add_argument('--model', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # The SDK writes compiler diagnostics relative to the current directory.
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    no_overwrite(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(args.output.parent)
    args.operation(args)


if __name__ == '__main__':
    main()
