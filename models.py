"""Local embedding backends. Models load only when a command needs them."""

import os
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from safetensors.torch import load_file
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer, CLIPImageProcessor, CLIPModel, CLIPTokenizerFast


def model_ref(variable, local_name, default):
    data = os.environ.get("MM_DATA_DIR")
    local = Path(data).expanduser() / "models" / local_name if data else None
    value = os.environ.get(variable) or (str(local) if local and local.is_dir() else default)
    path = Path(value).expanduser()
    return str(path.resolve()) if path.exists() else value


class Models:
    def __init__(self):
        self.device = os.environ.get("MM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        self.text_id = model_ref("MM_TEXT_MODEL", "e5", "intfloat/multilingual-e5-small")
        self.clip_id = model_ref("MM_CLIP_MODEL", "clip-vit-base-patch32", "openai/clip-vit-base-patch32")
        self.image_text_id = model_ref(
            "MM_IMAGE_TEXT_MODEL", "clip-multilingual", "sentence-transformers/clip-ViT-B-32-multilingual-v1"
        )
        torch.set_num_threads(int(os.environ.get("MM_THREADS", "8")))

    @cached_property
    def text(self):
        model = AutoModel.from_pretrained(self.text_id).eval().to(self.device)
        return model, AutoTokenizer.from_pretrained(self.text_id)

    @cached_property
    def clip(self):
        return CLIPModel.from_pretrained(self.clip_id).eval().to(self.device)

    @cached_property
    def image_processor(self):
        # These are the OpenAI CLIP preprocessing defaults. A local checkpoint
        # may omit preprocessor_config.json, as the lab's offline copy does.
        size = self.clip.config.vision_config.image_size
        return CLIPImageProcessor(size={"shortest_edge": size}, crop_size={"height": size, "width": size})

    @cached_property
    def clip_tokenizer(self):
        return CLIPTokenizerFast.from_pretrained(self.clip_id)

    @cached_property
    def multilingual_clip(self):
        model = AutoModel.from_pretrained(self.image_text_id).eval().to(self.device)
        tokenizer = AutoTokenizer.from_pretrained(self.image_text_id)
        relative = "2_Dense/model.safetensors"
        root = Path(self.image_text_id)
        weights = root / relative if root.is_dir() else hf_hub_download(self.image_text_id, relative)
        projection = load_file(weights)["linear.weight"].to(self.device)
        return model, tokenizer, projection

    def mean_features(self, model, tokenizer, texts, max_length):
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        tokens = tokens.to(self.device)
        hidden = model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    @torch.inference_mode()
    def papers(self, texts, *, query=False):
        model, tokenizer = self.text
        prefix = "query: " if query else "passage: "
        vectors = []
        for start in range(0, len(texts), 24):
            batch = [prefix + text for text in texts[start:start + 24]]
            pooled = self.mean_features(model, tokenizer, batch, 512)
            vectors.append(normalize(pooled).float().cpu().numpy())
        return np.concatenate(vectors)

    @staticmethod
    def read_image(path):
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    @torch.inference_mode()
    def images(self, images):
        pixels = self.image_processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        pooled = self.clip.vision_model(pixel_values=pixels).pooler_output
        return normalize(self.clip.visual_projection(pooled)).float().cpu().numpy()

    @torch.inference_mode()
    def image_query(self, query):
        if not query.isascii():
            model, tokenizer, projection = self.multilingual_clip
            features = self.mean_features(model, tokenizer, [query], 128) @ projection.T
            return normalize(features).float().cpu().numpy()[0]
        tokens = self.clip_tokenizer([query], padding=True, truncation=True, max_length=77, return_tensors="pt")
        pooled = self.clip.text_model(**tokens.to(self.device)).pooler_output
        return normalize(self.clip.text_projection(pooled)).float().cpu().numpy()[0]
