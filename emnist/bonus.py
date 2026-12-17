"""Read the inserted tiles and decode the latent grid on CPU."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from torch import nn

URL = "https://cdn.openai.com/dall-e/decoder.pkl"
DIGEST = "0e1d4a9faf44f7d1d67893f5e0796567c5bee84d6ec1d27869e1ea87a04aea79"


def read_tiles(tiles):
    headers = np.packbits(tiles[:, 0, ::4] > 0, axis=1).ravel()
    assert np.array_equal(np.sort(headers), np.arange(256))
    bodies = tiles[headers.argsort(), 4:].reshape(-1, 2, 14, 2, 16)
    patches = bodies.transpose(0, 1, 3, 2, 4).reshape(-1, 14, 16)
    templates, ids = np.unique(patches, axis=0, return_inverse=True)
    # Visual transcription of the ten distinct patches in lexicographic order.
    digits = np.array([9, 7, 4, 1, 8, 5, 0, 3, 2, 6])
    assert len(templates) == len(digits)
    codes = digits[ids.reshape(-1, 4)] @ [1000, 100, 10, 1]
    assert codes.max() < 8192
    return templates, codes.reshape(16, 16)


def read_qr(image):
    # Restore the white quiet zone around the 29 x 29 modules.
    import zxingcpp  # optional dependency, only needed to scan the QR code
    qr = np.pad(image[3:, 2:31].astype('uint8'), 5, constant_values=255)
    result = zxingcpp.read_barcode(qr.repeat(10, 0).repeat(10, 1))
    if result is None or result.text != URL:
        raise ValueError("Unexpected QR payload")
    return result.text


class Conv(nn.Module):
    def forward(self, x):
        return nn.functional.conv2d(x, self.w, self.b, padding=self.w.shape[-1] // 2)


class Block(nn.Module):
    def forward(self, x):
        return self.id_path(x) + self.post_gain * self.res_path(x)


def decode(grid, cache):
    # Forward equations from github.com/openai/DALL-E, dall_e/decoder.py and utils.py.
    path = Path(cache)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, path)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Decoder checksum mismatch")
    allowed = [nn.Sequential, nn.Upsample, nn.ReLU, nn.Identity,
               (Conv, 'dall_e.utils.Conv2d'), (Block, 'dall_e.decoder.DecoderBlock'),
               (nn.Module, 'dall_e.decoder.Decoder')]
    with torch.serialization.safe_globals(allowed):
        model = torch.load(path, weights_only=True, map_location='cpu')
    with torch.inference_mode():
        tokens = nn.functional.one_hot(torch.as_tensor(grid).long(), 8192)
        logits = model.blocks(tokens.permute(2, 0, 1)[None].float())
        rgb = ((logits[0, :3].sigmoid() - .1) / .8).clamp(0, 1)
    return (rgb.permute(1, 2, 0).numpy() * 255).round().astype('uint8')
