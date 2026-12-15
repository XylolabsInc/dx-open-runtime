#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export and calibrate TorchVision classifiers and Ultralytics raw YOLO heads."""

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V2_Weights, ResNet50_Weights, mobilenet_v2, resnet50

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from vision import STRIDES, imagenet, letterbox

IMAGENET = dict(zip(
    "n01440764 n02102040 n02979186 n03000684 n03028079 n03394916 n03417042 n03425413 n03445777 n03888257".split(),
    (0, 217, 482, 491, 497, 566, 569, 571, 574, 701),
))


class Images(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return image_tensor(self.transform(self.paths[index]))


def image_tensor(pixels):
    return torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=np.float32))


class RGBInput(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, image):
        return self.model((image / 255 - self.mean) / self.std)


class RawYolo(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layers = model.model
        self.saved = set(model.save)

    def forward(self, image):
        result = image
        saved = {}
        for layer in self.layers[:-1]:
            if isinstance(layer.f, list):
                result = [result if index == -1 else saved[index] for index in layer.f]
            elif layer.f != -1:
                result = saved[layer.f]
            result = layer(result)
            if layer.i in self.saved:
                saved[layer.i] = result
        head = self.layers[-1]
        return tuple(torch.cat((box(saved[index]), cls(saved[index])), dim=1)
                     for index, box, cls in zip(head.f, head.cv2, head.cv3))


def yolo_pixels(path):
    return letterbox(path)[0]


def image_paths(directory):
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})


def presets(name, data):
    if name.startswith("yolo"):
        from ultralytics import YOLO

        weights = data / f"{name}.pt"
        model = YOLO(str(weights)).model.float()
        head = model.model[-1]
        if head.nc != 80 or head.reg_max != 16 or head.stride.tolist() != list(STRIDES):
            raise ValueError("expected a three-scale COCO head")
        held = image_paths(data / "coco8/images/val")
        held_names = {path.name for path in held}
        calibration = [path for path in image_paths(data / "coco128/images/train2017") if path.name not in held_names]
        rng = random.Random(714)
        calibration = rng.sample(calibration, min(80, len(calibration)))
        fixtures = [{"path": path, "labels": data / "coco8/labels/val" / f"{path.stem}.txt"} for path in held]
        if (data / "bus.jpg").is_file():
            fixtures.append({"path": data / "bus.jpg"})
        return (RGBInput(RawYolo(model), [0.] * 3, [1.] * 3), yolo_pixels, calibration, fixtures,
                [f"head{s}" for s in STRIDES], list(model.names.values()))

    if name == "resnet50":
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
    else:
        weights = MobileNet_V2_Weights.DEFAULT
        model = mobilenet_v2(weights=weights)
    samples = []
    fixtures = []
    rng = random.Random(714)
    for directory, label in IMAGENET.items():
        samples.extend(rng.sample(image_paths(data / "imagenette2-320/train" / directory), 8))
        for path in rng.sample(image_paths(data / "imagenette2-320/val" / directory), 4):
            fixtures.append({"path": path, "label": label})
    transforms = weights.transforms()
    return RGBInput(model, transforms.mean, transforms.std), imagenet, samples, fixtures, ["logits"], weights.meta["categories"]


def export(model, example, onnx_path, outputs):
    with torch.inference_mode():
        torch.onnx.export(model, example, onnx_path, opset_version=17, dynamo=False,
                          input_names=["images"], output_names=outputs)
    onnx.checker.check_model(onnx_path)


def fixtures_and_reference(model, fixtures, transform, out, outputs, labels):
    for folder in ("inputs", "fp32", "images"):
        (out / folder).mkdir(exist_ok=True)
    metadata = []
    for index, item in enumerate(fixtures):
        image = item["path"]
        destination = out / "images" / f"{index}{image.suffix}"
        shutil.copyfile(image, destination)
        entry = {"image": str(destination.relative_to(out)), "source": image.name}
        if "label" in item:
            entry["label"] = item["label"]
        if "labels" in item:
            entry["truth_yolo"] = [[float(x) for x in line.split()]
                                   for line in item["labels"].read_text().splitlines() if line.strip()]
        metadata.append(entry)
        pixels = transform(image)
        pixels.tofile(out / "inputs" / f"images_{index}.bin")
        with torch.inference_mode():
            values = model(image_tensor(pixels).unsqueeze(0))
        if isinstance(values, torch.Tensor):
            values = (values,)
        for name, tensor in zip(outputs, values, strict=True):
            tensor.numpy().astype("<f4", copy=False).tofile(out / "fp32" / f"{name}_{index}.bin")
    (out / "fixtures.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out / "labels.json").write_text(json.dumps(labels, indent=2) + "\n")


def partitions(path):
    with path.open("rb") as source:
        if source.read(8) != b"DXNN\x09\x00\x00\x00":
            raise ValueError("expected DXNN v9")
        count = int.from_bytes(source.read(4), "little")
        source.seek(32)
        header = json.loads(source.read(count))
        graph = header["data"]["graph_info"]
        source.seek(header["payload_offset"] + graph["offset"])
        return [item["device"] for item in json.loads(source.read(graph["size"]))["graphs"]]


def main():
    import dx_com

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("resnet50", "mobilenet_v2", "yolo11n", "yolov8n"))
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--opt-level", type=int, choices=(0, 1), default=1)
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    model, transform, calib, fixtures, outputs, labels = presets(args.model, args.data.resolve())
    model.eval()
    dataset = Images(calib, transform)
    onnx_path = args.output / f"{args.model}.onnx"
    export(model, dataset[0].unsqueeze(0), onnx_path, outputs)
    if not args.skip_reference:
        fixtures_and_reference(model, fixtures, transform, args.output, outputs, labels)
    dx_com.compile(
        model=str(onnx_path), output_dir=str(args.output), use_gpu=False,
        dataloader=DataLoader(dataset, batch_size=1), calibration_method="minmax",
        calibration_num=len(dataset), opt_level=args.opt_level, aggressive_partitioning=True,
        gen_log=True, export_html=True,
    )
    tasks = partitions(onnx_path.with_suffix(".dxnn"))
    (args.output / "partitions.json").write_text(json.dumps(tasks) + "\n")
    if tasks != ["NPU"]:
        raise RuntimeError(f"expected one NPU partition, found {tasks}")
    print(f"{args.model} NPU 1 / CPU 0 with {len(dataset)} calibration images")


if __name__ == "__main__":
    main()
