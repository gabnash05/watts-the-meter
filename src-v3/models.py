"""Load v3 checkpoints and extract a register from original-resolution pixels."""
from inspect import signature
import math
from pathlib import Path
import sys

from PIL import Image, ImageOps
import torch
from torchvision import transforms

from data import WORK


def open_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def parseq_model(source, **kwargs):
    if not (source / "hubconf.py").is_file():
        raise FileNotFoundError(source / "hubconf.py")
    sys.path.insert(0, str(source))
    from hubconf import parseq_tiny
    return parseq_tiny(pretrained=False, **kwargs)


def reader_transform(img_size):
    return transforms.Compose([
        transforms.Resize(tuple(img_size), transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])


class Reader:
    def __init__(self, checkpoint, device, source=WORK / "parseq-main", stock=False):
        if not (source / "hubconf.py").is_file():
            raise FileNotFoundError(source / "hubconf.py")
        sys.path.insert(0, str(source))
        from strhub.data.utils import Tokenizer
        from strhub.models.parseq.model import PARSeq
        from strhub.models.utils import _get_config

        config = _get_config("parseq-tiny", decode_ar=True, refine_iters=1)
        self.tokenizer = Tokenizer(config["charset_train"])
        arguments = {name: config[name] for name in signature(PARSeq).parameters if name != "num_tokens"}
        self.model = PARSeq(num_tokens=len(self.tokenizer), **arguments)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not stock:
            if not all(name.startswith("model.") for name in weights):
                raise ValueError("Expected a PARSeq training state dictionary.")
            weights = {name.removeprefix("model."): value for name, value in weights.items()}
        self.model.load_state_dict(weights, strict=True)
        self.model.to(device).eval()
        self.device = device
        self.transform = reader_transform(config["img_size"])

    @torch.inference_mode()
    def decode_many(self, images):
        batch = torch.stack([self.transform(image) for image in images]).to(self.device)
        scores = self.model(self.tokenizer, batch).softmax(-1)
        return self.tokenizer.decode(scores)

    def read_many(self, images):
        return self.decode_many(images)[0]

    def read_many_with_confidence(self, images):
        labels, probabilities = self.decode_many(images)
        # The tokenizer includes EOS. A geometric mean keeps scale comparable across lengths.
        scores = [float(tokens.clamp_min(1e-12).log().mean().exp()) if label else None
                  for label, tokens in zip(labels, probabilities, strict=True)]
        return list(zip(labels, scores, strict=True))

    def read(self, image):
        return self.read_many([image])[0]


def crop_box(box, width, height):
    if not all(math.isfinite(x) for x in box):
        return None
    left, top, right, bottom = box
    box = (max(0, math.floor(left)), max(0, math.floor(top)),
           min(width, math.ceil(right)), min(height, math.ceil(bottom)))
    return box if box[0] < box[2] and box[1] < box[3] else None


class Detector:
    def __init__(self, kind, checkpoint, device, threshold=0.25):
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
        self.kind = kind
        self.device = device
        self.threshold = threshold
        if kind == "rf":
            from rfdetr import RFDETR
            self.model = RFDETR.from_checkpoint(str(checkpoint), device=device)
        elif kind in {"yolo-mixed", "yolo-water"}:
            from ultralytics import YOLO
            self.model = YOLO(str(checkpoint))
        else:
            raise ValueError(f"Unsupported detector: {kind}")

    def locate(self, image):
        if self.kind == "rf":
            result = self.model.predict(image, threshold=self.threshold)
            if not len(result):
                return None, None
            index = result.confidence.argmax()
            box, score = result.xyxy[index], result.confidence[index]
        else:
            result = self.model.predict(image, imgsz=640 if self.kind == "yolo-mixed" else 512,
                                        device=self.device, conf=self.threshold, max_det=1, verbose=False)[0]
            if not len(result.boxes):
                return None, None
            box = result.boxes.xyxy[0].cpu().tolist()
            score = result.boxes.conf[0].item()
        return crop_box(box, *image.size), float(score)


def predict(image, detector, reader):
    box, confidence = detector.locate(image)
    crop = image.crop(box) if box else None
    raw = reader.read(crop) if crop is not None else None
    digits = raw if raw and raw.isascii() and raw.isdigit() else None
    return {"box": box, "confidence": confidence, "digits": digits, "raw_text": raw}, crop
