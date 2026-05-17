from PIL import Image
import numpy as np


class ClipEmbedder:
    def __init__(self, model_name: str, pretrained: str, device: str = "auto", crop_count: int = 1) -> None:
        import open_clip
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.torch = torch
        self.open_clip = open_clip
        self.device = device
        self.crop_count = max(1, int(crop_count))
        self.use_amp = device == "cuda"
        if self.use_amp:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=device,
        )
        if self.use_amp:
            self.model = self.model.half()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        print(
            "[LatentCam] OpenCLIP loaded:",
            f"model={model_name}",
            f"pretrained={pretrained}",
            f"device={self.device}",
            f"crop_count={self.crop_count}",
        )
        self._warm_image_encoder()

    def embed_image(self, image: Image.Image) -> np.ndarray:
        crops = self._make_crops(image)
        tensor = self.torch.stack([self.preprocess(crop) for crop in crops]).to(self.device, non_blocking=True)
        with self.torch.inference_mode():
            with self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.use_amp):
                features = self.model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
            if features.shape[0] > 1:
                weights = self._crop_weights(features.shape[0]).to(features.device, dtype=features.dtype)
                features = (features * weights[:, None]).sum(dim=0, keepdim=True)
                features = features / features.norm(dim=-1, keepdim=True)
        return features.detach().cpu().numpy()[0].astype(np.float32)

    def embed_text(self, text: str) -> np.ndarray:
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        tokens = self.tokenizer(texts).to(self.device)
        with self.torch.inference_mode():
            with self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.use_amp):
                features = self.model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.detach().cpu().numpy().astype(np.float32)

    def _warm_image_encoder(self) -> None:
        if self.device != "cuda":
            return
        try:
            tensor = self.torch.zeros((1, 3, 224, 224), device=self.device)
            with self.torch.inference_mode():
                with self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.use_amp):
                    self.model.encode_image(tensor)
            self.torch.cuda.synchronize()
        except Exception as exc:
            print("[LatentCam] OpenCLIP warmup skipped:", exc)

    def _make_crops(self, image: Image.Image) -> list[Image.Image]:
        if self.crop_count <= 1:
            return [image]

        width, height = image.size
        side = min(width, height)
        zoom_side = max(1, int(side * 0.82))
        cx = (width - zoom_side) // 2
        cy = (height - zoom_side) // 2
        left = 0
        top = 0
        right = width - zoom_side
        bottom = height - zoom_side

        boxes = [
            None,
            (cx, cy, cx + zoom_side, cy + zoom_side),
            (left, cy, left + zoom_side, cy + zoom_side),
            (right, cy, right + zoom_side, cy + zoom_side),
            (cx, top, cx + zoom_side, top + zoom_side),
            (cx, bottom, cx + zoom_side, bottom + zoom_side),
            (left, top, left + zoom_side, top + zoom_side),
            (right, top, right + zoom_side, top + zoom_side),
            (left, bottom, left + zoom_side, bottom + zoom_side),
            (right, bottom, right + zoom_side, bottom + zoom_side),
        ]
        crops: list[Image.Image] = []
        for box in boxes[: self.crop_count]:
            crops.append(image if box is None else image.crop(box))
        return crops

    def _crop_weights(self, count: int):
        weights = [1.35, 1.15] + [0.82] * max(0, count - 2)
        tensor = self.torch.tensor(weights[:count])
        return tensor / tensor.sum()
