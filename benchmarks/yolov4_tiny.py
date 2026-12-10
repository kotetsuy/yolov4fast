# SPDX-License-Identifier: Apache-2.0
"""Benchmark and evaluate YOLOv4-tiny raw detection heads."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from npu_common import ROOT, sha256, write_json

SIZE = 416
INPUT_SHAPE = (1, 3, SIZE, SIZE)
HEAD_SHAPES = {"head_stride32": (1, 255, 13, 13), "head_stride16": (1, 255, 26, 26)}
# Anchors selected by the masks in AlexeyAB Darknet's yolov4-tiny.cfg.
ANCHORS = (
    np.array(((81, 82), (135, 169), (344, 319)), dtype=np.float32),
    np.array(((23, 27), (37, 58), (81, 82)), dtype=np.float32),
)
PROVIDERS = {
    'cpu': 'CPUExecutionProvider',
    'npu': 'VitisAIExecutionProvider',
    'gpu': 'MIGraphXExecutionProvider',
}


GRIDS = tuple(np.indices((size, size), dtype=np.float32)[::-1].transpose(1, 2, 0)
              for size in (13, 26))


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return image


def preprocess(image):
    height, width = image.shape[:2]
    rgb = cv2.resize(image, (SIZE, SIZE))[:, :, ::-1]
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    tensor *= np.float32(1 / 255)
    return tensor, np.array((width / SIZE, height / SIZE), dtype=np.float32)


def sigmoid(values):
    return 1 / (1 + np.exp(-values.clip(-80, 80)))


def detections(outputs, scale, confidence, iou):
    candidates = []
    for output, shape, anchors, grid in zip(outputs, HEAD_SHAPES.values(), ANCHORS, GRIDS, strict=True):
        if output.shape != shape or output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError(f"Expected finite FP32 head {shape}")
        size = shape[-1]
        rows = output.reshape(3, 85, size, size).transpose(0, 2, 3, 1)
        labels = rows[..., 5:].argmax(axis=-1)
        logits = np.take_along_axis(rows[..., 5:], labels[..., None], axis=-1)[..., 0]
        scores = sigmoid(rows[..., 4]) * sigmoid(logits)
        anchor_ids, y, x = np.nonzero(scores >= confidence)
        selected = rows[anchor_ids, y, x]
        centers = (sigmoid(selected[:, :2]) * 1.05 - 0.025 + grid[y, x]) * (SIZE // size)
        sizes = np.exp(selected[:, 2:4]) * anchors[anchor_ids]
        boxes = np.column_stack(((centers - sizes / 2) * scale, sizes * scale))
        candidates.append(np.column_stack((boxes, scores[anchor_ids, y, x], labels[anchor_ids, y, x])))

    rows = np.concatenate(candidates)
    boxes, scores, classes = rows[:, :4], rows[:, 4], rows[:, 5]
    if not np.isfinite(boxes).all():
        raise ValueError("Nonfinite decoded boxes")
    keep = []
    for label in np.unique(classes):
        indices = np.flatnonzero(classes == label)
        kept = cv2.dnn.NMSBoxes(boxes[indices], scores[indices], 0.0, iou)
        if len(kept):
            keep.extend(indices[np.asarray(kept).reshape(-1)])
    keep = sorted(keep, key=lambda index: -scores[index])
    return np.column_stack((boxes[keep], scores[keep], classes[keep]))


def calibration(args):
    paths = sorted({path.resolve() for root in args.images for path in root.rglob('*')
                    if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}})
    if not paths:
        raise ValueError('No calibration images found')
    records, hashes = [], set()
    args.output.mkdir(parents=True, exist_ok=False)
    for path in paths:
        digest = sha256(path)
        if digest in hashes:
            continue
        hashes.add(digest)
        tensor, _ = preprocess(read_image(path))
        filename = f'{len(records):04d}.npy'
        np.save(args.output / filename, tensor, allow_pickle=False)
        records.append({'image': str(path), 'sha256': digest, 'tensor': filename})
    write_json(args.output / 'manifest.json', {'input': 'images', 'samples': records})
    return {'samples': len(records), 'manifest': str(args.output / 'manifest.json')}


def open_session(args):
    import onnxruntime as ort

    provider = PROVIDERS[args.backend]
    if provider not in ort.get_available_providers():
        raise RuntimeError(f'{provider} is unavailable in ONNX Runtime {ort.__version__}')
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    if args.strict:
        options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
    if args.profile:
        options.enable_profiling = True
        options.profile_file_prefix = str(args.profile)
    providers = [(provider, json.loads(args.ep_options))]
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=providers)
    session.disable_fallback()
    if session.get_providers()[0] != provider:
        raise RuntimeError(f'Failed to initialize {provider}: {session.get_providers()}')
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].type != 'tensor(float)' or tuple(inputs[0].shape) != INPUT_SHAPE:
        raise ValueError(f'Expected one FP32 input {INPUT_SHAPE}')
    actual_heads = {output.name: tuple(output.shape) for output in outputs if output.type == 'tensor(float)'}
    if len(outputs) != len(HEAD_SHAPES) or actual_heads != HEAD_SHAPES:
        raise ValueError(f'Expected raw YOLOv4-tiny heads {HEAD_SHAPES}, got {actual_heads}')
    return session, inputs[0].name, {'ort': ort.__version__, 'providers': session.get_providers(),
                                     'model_sha256': sha256(args.model), 'strict': args.strict}


def latency_ms(times):
    return {'mean': float(np.mean(times) * 1000),
            **{f'p{p}': float(np.percentile(times, p) * 1000) for p in (50, 95, 99)}}


def benchmark(args, run):
    image = read_image(args.image)
    times, inference_times = [], []
    if args.runs < 1 or args.warmup < 0:
        raise ValueError('Use a positive run count and nonnegative warmup')
    for index in range(args.warmup + args.runs):
        start = perf_counter()
        tensor, scale = preprocess(image)
        infer_start = perf_counter()
        output = run(tensor)
        infer_elapsed = perf_counter() - infer_start
        detected = detections(output, scale, args.confidence, args.iou)
        if index >= args.warmup:
            times.append(perf_counter() - start)
            inference_times.append(infer_elapsed)
    return {'batch': 1, 'runs': args.runs, 'warmup': args.warmup, 'detections': len(detected),
            'pipeline_fps': args.runs / sum(times), 'inference_fps': args.runs / sum(inference_times),
            'pipeline_latency_ms': latency_ms(times), 'inference_latency_ms': latency_ms(inference_times)}


def evaluate(args, run):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO(str(args.annotations))
    image_ids = sorted(truth.getImgIds())
    categories = sorted(truth.getCatIds())
    if len(image_ids) != 5000 or len(categories) != 80:
        raise ValueError('Expected COCO val2017 with 5000 images and 80 categories')
    paths = {record['id']: args.images / record['file_name'] for record in truth.loadImgs(image_ids)}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    predictions = []
    for image_id in image_ids:
        tensor, scale = preprocess(read_image(paths[image_id]))
        rows = detections(run(tensor), scale, args.confidence, args.iou)
        predictions.extend({'image_id': image_id, 'category_id': categories[int(row[5])],
                            'bbox': row[:4].tolist(), 'score': float(row[4])} for row in rows)
    if predictions:
        result = truth.loadRes(predictions)
    else:
        result = COCO()
        result.dataset = dict(truth.dataset, annotations=[])
        result.createIndex()
    evaluation = COCOeval(truth, result, 'bbox')
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    return {'images': len(image_ids), 'detections': len(predictions),
            'map50_95': float(evaluation.stats[0]), 'map50': float(evaluation.stats[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    calib = commands.add_parser('calibration')
    calib.add_argument('--images', nargs='+', type=Path, required=True)
    calib.add_argument('--output', type=Path, required=True)
    for name in ('benchmark', 'evaluate'):
        command = commands.add_parser(name)
        command.add_argument('--model', type=Path, default=ROOT / 'models/yolov4-tiny-fp32.onnx')
        command.add_argument('--backend', choices=PROVIDERS, default='cpu')
        command.add_argument('--ep-options', default='{}', help='JSON object of provider options')
        command.add_argument('--strict', action='store_true', help='Disable CPU graph partition fallback')
        command.add_argument('--profile', type=Path, help='ORT profile file prefix')
        command.add_argument('--threads', type=int, default=4)
        command.add_argument('--confidence', type=float, default=0.25 if name == 'benchmark' else 0.01)
        command.add_argument('--iou', type=float, default=0.65)
        command.add_argument('--output', type=Path)
        if name == 'benchmark':
            command.add_argument('--image', type=Path, required=True)
            command.add_argument('--warmup', type=int, default=100)
            command.add_argument('--runs', type=int, default=1000)
        else:
            command.add_argument('--images', type=Path, required=True)
            command.add_argument('--annotations', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'calibration':
        print(json.dumps(calibration(args), indent=2))
        return
    if not 0 < args.confidence <= 1 or not 0 < args.iou <= 1:
        parser.error('confidence and IoU must be within (0, 1]')
    session, input_name, report = open_session(args)

    def run(tensor):
        return session.run(list(HEAD_SHAPES), {input_name: tensor})

    operation = benchmark if args.command == 'benchmark' else evaluate
    report.update(operation(args, run), backend=args.backend, confidence=args.confidence, iou=args.iou)
    if args.profile:
        report['profile'] = session.end_profiling()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
