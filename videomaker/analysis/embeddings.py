"""CLIP embedding generation for keyframes (fully offline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


class CLIPEmbedder:
    """Generate CLIP embeddings for images and text queries."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai"):
        import open_clip

        self.device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def embed_image(self, image_path: Path) -> np.ndarray:
        """Generate embedding vector for a single image."""
        image = Image.open(image_path).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(image_input)
            features /= features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy().flatten()

    def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding vector for a text query."""
        tokens = self.tokenizer([text]).to(self.device)

        with torch.no_grad():
            features = self.model.encode_text(tokens)
            features /= features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy().flatten()

    def embed_images_batch(self, image_paths: list[Path], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings for multiple images in batches."""
        all_features = []

        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            images = []
            for p in batch_paths:
                img = Image.open(p).convert("RGB")
                images.append(self.preprocess(img))

            batch_tensor = torch.stack(images).to(self.device)

            with torch.no_grad():
                features = self.model.encode_image(batch_tensor)
                features /= features.norm(dim=-1, keepdim=True)

            all_features.append(features.cpu().numpy())

        return np.vstack(all_features)

    @property
    def embedding_dim(self) -> int:
        return self.model.visual.output_dim
