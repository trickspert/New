"""Optional second opinion: StreetCLIP zero-shot country classifier.

StreetCLIP (huggingface.co/geolocal/StreetCLIP, from the PIGEON authors) is a
CLIP ViT-L/14 further trained on Street View images to recognise countries.
Its country probabilities re-weight GeoCLIP's candidates. Weights are
licensed CC BY-NC 4.0 (non-commercial use only).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .model import make_views, pick_device
from .places import country_name

MODEL_ID = "geolocal/StreetCLIP"
PROMPTS = ("A Street View photo in {}.", "A photo taken in {}.")


def _features(output) -> torch.Tensor:
    """get_*_features returns a tensor (transformers 4.x) or an output object (5.x)."""
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        v = getattr(output, attr, None)
        if isinstance(v, torch.Tensor):
            return v
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported CLIP feature output: {type(output).__name__}")


class CountryPrior:
    def __init__(self, device: str | None = None, model_path: str | None = None, allowed_codes=None):
        import pycountry
        from transformers import CLIPModel, CLIPProcessor

        self.device = pick_device(device)
        path = model_path or MODEL_ID
        self.model = CLIPModel.from_pretrained(path).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(path)
        # Restricting to countries that really occur in GeoCLIP's gallery stops
        # obscure territory names (e.g. "US Minor Outlying Islands") from
        # soaking up probability in zero-shot matching.
        allowed = set(allowed_codes) if allowed_codes else None
        self.codes = [c.alpha_2 for c in pycountry.countries if allowed is None or c.alpha_2 in allowed]
        names = [country_name(cc) for cc in self.codes]
        with torch.no_grad():
            per_prompt = []
            for template in PROMPTS:
                tok = self.processor(text=[template.format(n) for n in names], padding=True, return_tensors="pt")
                tok = {k: v.to(self.device) for k, v in tok.items()}
                per_prompt.append(F.normalize(_features(self.model.get_text_features(**tok)), dim=1))
            self.text = F.normalize(torch.stack(per_prompt).mean(dim=0), dim=1)
        self.scale = float(self.model.logit_scale.detach().exp().cpu())
        self.index = {cc: i for i, cc in enumerate(self.codes)}

    @torch.no_grad()
    def predict(self, img, multi_view: bool = True) -> np.ndarray:
        """Probability per country, aligned with ``self.codes``."""
        views = make_views(img, multi_view)
        pix = self.processor(images=views, return_tensors="pt")["pixel_values"].to(self.device)
        feats = F.normalize(_features(self.model.get_image_features(pixel_values=pix)), dim=1)
        feat = F.normalize(feats.mean(dim=0), dim=0)
        return torch.softmax(self.scale * (self.text @ feat), dim=0).double().cpu().numpy()

    def lookup(self, probs: np.ndarray, codes) -> np.ndarray:
        """Country probability for each candidate's country code (floor for unknown codes)."""
        floor = float(probs.min())
        return np.array([probs[self.index[c]] if c in self.index else floor for c in codes])

    def top(self, probs: np.ndarray, k: int = 5):
        order = np.argsort(-probs)[:k]
        return [(self.codes[i], country_name(self.codes[i]), float(probs[i])) for i in order]
