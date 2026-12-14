"""Generate attribution maps for the predictions shown in the showcase."""
from pathlib import Path


def gradient_grid(heat):
    import torch
    from torch.nn.functional import adaptive_avg_pool2d

    heat = heat.detach().float().clamp_min(0)
    height, width = heat.shape
    scale = min(1, 64 / max(height, width))
    rows, columns = max(1, round(height * scale)), max(1, round(width * scale))
    heat = adaptive_avg_pool2d(heat[None, None], (rows, columns)).flatten()
    positive = heat[heat > 0]
    if positive.numel():
        heat = (heat / torch.quantile(positive, 0.99)).clamp_max(1)
    return {"columns": columns, "rows": rows, "values": heat.cpu().tolist(), "method": "gradient"}


def reader_gradient(reader, image, digits, position):
    import torch
    from torch.nn.functional import avg_pool2d

    pixels = reader.transform(image)[None].to(reader.device).requires_grad_()
    model = reader.model
    # PARSeq updates its attention masks in place between decoding passes.
    # Give each invocation its own mask tensors so backward can use them.
    def save_masks(_module, args):
        return tuple(value.clone() if isinstance(value, torch.Tensor) and value.dtype == torch.bool
                     else value for value in args)

    hook = model.decoder.register_forward_pre_hook(save_masks)
    try:
        logits = model(reader.tokenizer, pixels)
    finally:
        hook.remove()
    log_probabilities = logits.log_softmax(-1)
    labels, _ = reader.tokenizer.decode(log_probabilities.detach().exp())
    if labels[0] != digits:
        raise ValueError("The reader could not reproduce these digits. Reread the photo and try again.")
    tokens = reader.tokenizer.encode([digits], device=reader.device)[:, 1:-1]
    scores = log_probabilities[:, :len(digits)].gather(-1, tokens.unsqueeze(-1)).flatten()
    score = scores.mean() if position is None else scores[position]
    gradient, = torch.autograd.grad(score, pixels)
    sensitivity = gradient.abs().mean(dim=1, keepdim=True)
    return gradient_grid(avg_pool2d(sensitivity, kernel_size=3, stride=1, padding=1)[0, 0])


def detector_gradient(detector, path, target, *, spatial_gradients=False):
    import cv2
    import numpy as np
    import torch
    from torch.nn.functional import interpolate
    from ultralytics.utils.metrics import box_iou
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy

    # Read bytes first so photos work from paths containing non-ASCII characters.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    predictor = detector.predictor
    model = predictor.model.model
    head = model.model[-1]
    pixels = predictor.preprocess([image]).requires_grad_()
    features = []

    def save_features(_module, args):
        features.extend(args[0])

    hook = head.register_forward_pre_hook(save_features)
    try:
        # Recompute any anchors cached by the inference-mode forward pass.
        head.shape = None
        predictions, _ = model(pixels)
    finally:
        hook.remove()

    scores = predictions[0, 4:].amax(dim=0)
    height, width = pixels.shape[-2:]
    original_h, original_w = image.shape[:2]
    boxes = xywh2xyxy(predictions[0, :4].detach().T)
    boxes = scale_boxes((height, width), boxes, image.shape)
    reference = boxes.new_tensor([target])
    similarity = box_iou(reference, boxes).flatten()
    best = similarity.max()
    if best < 0.5:
        raise ValueError("The detector could not reproduce this box. Rescan the photo and try again.")
    # Nearby candidates can decode to the same register; prefer the strongest score.
    index = scores.detach().masked_fill(similarity < best - 0.01, -1).argmax().item()
    score = scores[index]
    for feature in features:
        count = feature.shape[-2] * feature.shape[-1]
        if index < count:
            break
        index -= count
    gradient, = torch.autograd.grad(score, feature)
    weights = gradient if spatial_gradients else gradient.mean(dim=(-2, -1), keepdim=True)
    heat = (weights * feature).sum(dim=1, keepdim=True).clamp_min(0)
    heat = interpolate(heat, size=(height, width), mode="bilinear", align_corners=False)[0, 0]
    # LetterBox resizes to the configured input before reducing padding to
    # a stride multiple. Trim padding from the realized tensor dimensions.
    input_h, input_w = predictor.imgsz
    gain = min(input_h / original_h, input_w / original_w)
    resized_h, resized_w = round(original_h * gain), round(original_w * gain)
    top = round((height - resized_h) / 2 - 0.1)
    left = round((width - resized_w) / 2 - 0.1)
    return gradient_grid(heat[top:top + resized_h, left:left + resized_w])


def mask_ranges(length, samples):
    step = length / samples
    # The masks overlap by half a sampling step to reduce grid-edge effects.
    radius = 0.75 * step
    for index in range(samples):
        center = (index + 0.5) * step
        yield max(0, round(center - radius)), min(length, round(center + radius))


def reader_occlusion(image, infer, target, folder):
    columns, rows = min(28, image.width), min(8, image.height)
    path = Path(folder) / "masked.png"

    def relevance(prediction):
        return (prediction.get("score") or 0) if prediction["raw"] == target else 0

    image.save(path)
    baseline = relevance(infer(path))
    if baseline <= 0:
        raise ValueError("The model could not reproduce this prediction. Reread the photo and try again.")

    values = []
    horizontal_masks = list(mask_ranges(image.width, columns))
    for top, bottom in mask_ranges(image.height, rows):
        for left, right in horizontal_masks:
            masked = image.copy()
            masked.paste((127, 127, 127), (left, top, right, bottom))
            masked.save(path, compress_level=1)
            values.append(max(0, min(1, (baseline - relevance(infer(path))) / baseline)))
    return {"columns": columns, "rows": rows, "values": values, "method": "occlusion"}
