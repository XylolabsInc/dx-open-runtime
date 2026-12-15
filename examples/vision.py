#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Prepare DXNN image tensors and decode ImageNet or raw YOLO heads."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIZE = 640
STRIDES = (8, 16, 32)
BINS = 16
COCO_CLASSES = 80


def rgb(path):
    with Image.open(path) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


def imagenet(path):
    image = rgb(path)
    width, height = image.size
    width, height = (int(width * 232 / min(width, height)), int(height * 232 / min(width, height)))
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    left, top = round((width - 224) / 2), round((height - 224) / 2)
    return np.asarray(image.crop((left, top, left + 224, top + 224)), dtype=np.uint8)


def letterbox(path):
    image = rgb(path)
    width, height = image.size
    ratio = SIZE / max(width, height)
    resized = max(1, round(width * ratio)), max(1, round(height * ratio))
    left, top = (SIZE - resized[0]) // 2, (SIZE - resized[1]) // 2
    padded = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    padded.paste(image.resize(resized, Image.Resampling.BILINEAR), (left, top))
    return np.asarray(padded, dtype=np.uint8), (width, height, left, top, resized[0] / width, resized[1] / height)


def top5(logits, labels):
    logits = np.asarray(logits).reshape(-1)
    if logits.size != 1000 or len(labels) != logits.size:
        raise ValueError("expected 1000 ImageNet scores and labels")
    return [{"index": int(index), "label": labels[index], "logit": float(logits[index])}
            for index in np.argsort(-logits, kind="stable")[:5]]


def iou(box, others):
    extent = np.maximum(np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2]), 0)
    intersection = extent[:, 0] * extent[:, 1]
    area = np.prod(np.maximum(box[2:] - box[:2], 0))
    areas = np.prod(np.maximum(others[:, 2:] - others[:, :2], 0), axis=1)
    return intersection / np.maximum(area + areas - intersection, 1e-12)


def detect(heads, geometry, confidence=0.25, overlap=0.45, limit=300):
    """Read the three NCHW raw box/class heads in stride order."""
    if len(heads) != len(STRIDES) or not 0 < confidence < 1 or not 0 < overlap < 1 or limit < 1:
        raise ValueError("invalid heads, thresholds, or detection limit")
    candidates = []
    for raw, stride in zip(heads, STRIDES):
        cells = SIZE // stride
        head = np.asarray(raw).reshape((4 * BINS + COCO_CLASSES, cells, cells))
        cls = head[4 * BINS:].reshape(COCO_CLASSES, -1)
        classes = cls.argmax(axis=0)
        best = cls.max(axis=0)
        indices = np.flatnonzero(best >= np.log(confidence / (1 - confidence)))
        if not indices.size:
            continue
        scores = 1 / (1 + np.exp(-best[indices]))
        distances = head[:4 * BINS].reshape(4, BINS, -1)[:, :, indices]
        probabilities = np.exp(distances - distances.max(axis=1, keepdims=True))
        offsets = np.einsum("dbn,b->nd", probabilities, np.arange(BINS)) / probabilities.sum(axis=1).T
        x = indices % cells + 0.5
        y = indices // cells + 0.5
        boxes = np.column_stack((x - offsets[:, 0], y - offsets[:, 1],
                                 x + offsets[:, 2], y + offsets[:, 3])) * stride
        candidates.append((boxes, classes[indices], scores))
    if not candidates:
        return []

    boxes, classes, scores = [np.concatenate(values) for values in zip(*candidates)]
    order = np.argsort(-scores, kind="stable")
    width, height, left, top, sx, sy = geometry
    found = []
    while order.size and len(found) < limit:
        first, tail = order[0], order[1:]
        x1, y1, x2, y2 = boxes[first]
        coordinates = [np.clip((x1 - left) / sx, 0, width), np.clip((y1 - top) / sy, 0, height),
                       np.clip((x2 - left) / sx, 0, width), np.clip((y2 - top) / sy, 0, height)]
        found.append({"class": int(classes[first]), "score": float(scores[first]),
                      "xyxy": [float(x) for x in coordinates]})
        order = tail[(classes[tail] != classes[first]) | (iou(boxes[first], boxes[tail]) <= overlap)]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("kind", choices=("imagenet", "yolo"))
    prep.add_argument("image", type=Path)
    prep.add_argument("tensor", type=Path, help="e.g. inputs/images_0.bin")
    classification = modes.add_parser("classify")
    classification.add_argument("logits", type=Path)
    classification.add_argument("labels", type=Path, help="JSON array of 1000 labels")
    detection = modes.add_parser("detect")
    detection.add_argument("image", type=Path)
    detection.add_argument("heads", nargs=3, type=Path, metavar="HEAD")
    detection.add_argument("--confidence", type=float, default=0.25)
    detection.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()
    if args.mode == "prepare":
        pixels = imagenet(args.image) if args.kind == "imagenet" else letterbox(args.image)[0]
        args.tensor.parent.mkdir(parents=True, exist_ok=True)
        pixels.tofile(args.tensor)
        return
    if args.mode == "classify":
        result = top5(np.fromfile(args.logits, "<f4"), json.loads(args.labels.read_text()))
    else:
        result = detect([np.fromfile(path, "<f4") for path in args.heads],
                        letterbox(args.image)[1], args.confidence, args.iou)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
