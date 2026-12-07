"""Frozen model inference and the fixed zero-shot prompt bank."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_tensor

from baseline import SIDES

PREPS = ("resize", "pad")
MODELS = {
    "F1": ("openai/clip-vit-base-patch16", "57c216476eefef5ab752ec549e440a49ae4ae5f3"),
    "F2": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415"),
}
COLORS = ("black", "white", "gray", "red", "blue", "green", "yellow", "brown", "pink", "purple")
PROMPTS = {
    "upper_color": tuple(f"a photo of a person wearing a {color} upper-body garment" for color in COLORS),
    "lower_color": tuple(f"a photo of a person wearing a {color} lower-body garment" for color in COLORS),
    "lower_type": tuple(f"a photo of a person wearing {item}" for item in ("long pants", "shorts", "a skirt")),
    "sleeve_length": tuple(f"a photo of a person wearing a garment with {item}" for item in ("long sleeves", "short sleeves")),
    "backpack": ("a photo of a person wearing a backpack", "a photo of a person without a backpack"),
    "hat": ("a photo of a person wearing a hat", "a photo of a person without a hat"),
}


class ImageVariants:
    def __init__(self, mean):
        self.pad_color = tuple(round(value * 255) for value in mean)

    def __call__(self, image):
        person = image.resize((128, 256), Image.Resampling.BICUBIC)
        square = ImageOps.expand(person, border=(64, 0, 64, 0), fill=self.pad_color)
        return tuple(
            to_tensor(item.resize((224, 224), Image.Resampling.BICUBIC))
            for item in (person, square)
        )


def model_path(root, kind):
    return Path(root) / MODELS[kind][0].split("/")[-1]


@torch.inference_mode()
def extract(baseline, kind, root, batch_size, workers):
    from transformers import AutoImageProcessor, AutoTokenizer, CLIPModel, Dinov2Model

    path = model_path(root, kind)
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    if kind == "F1":
        model = CLIPModel.from_pretrained(path, local_files_only=True).eval().requires_grad_(False).cuda()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        text = tokenizer(
            [prompt for group in PROMPTS.values() for prompt in group],
            padding=True, return_tensors="pt",
        ).to("cuda")
        prompt_features = normalize(model.get_text_features(**text).float(), dim=1)
        logit_scale = model.logit_scale.exp().float()
    else:
        model = Dinov2Model.from_pretrained(path, local_files_only=True).eval().requires_grad_(False).cuda()

    mean = torch.tensor(processor.image_mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device="cuda").view(1, 3, 1, 1)
    transform = ImageVariants(processor.image_mean)
    arrays = {}
    for side in SIDES:
        loader = baseline.module.get_test_loader(
            baseline.data[side], 256, 128, batch_size, workers,
            testset=baseline.train[side], test_transformer=transform,
        )
        rows = {prep: [] for prep in PREPS}
        attrs = {prep: [] for prep in PREPS}
        for i, (images, *_) in enumerate(loader, 1):
            for prep, image_batch in zip(PREPS, images):
                pixels = (image_batch.cuda(non_blocking=True) - mean) / std
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if kind == "F1":
                        output = model.get_image_features(pixel_values=pixels)
                    else:
                        output = model(pixel_values=pixels).last_hidden_state[:, 0]
                encoding = normalize(output.float(), dim=1)
                rows[prep].append(encoding.cpu())
                if kind == "F1":
                    logits = logit_scale * (encoding @ prompt_features.T)
                    groups = logits.split([len(group) for group in PROMPTS.values()], dim=1)
                    attrs[prep].append(torch.cat([group.softmax(dim=1) for group in groups], dim=1).cpu())
            if i == 1 or i % 100 == 0:
                print(f"{kind} {side} {i}/{len(loader)}")
        for prep in PREPS:
            arrays[kind, prep, side] = torch.cat(rows[prep]).numpy().astype(np.float32, copy=False)
            if kind == "F1":
                arrays["F3", prep, side] = torch.cat(attrs[prep]).numpy().astype(np.float32, copy=False)
    del model
    torch.cuda.empty_cache()
    return arrays
