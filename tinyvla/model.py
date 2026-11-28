"""Step 2: the model. A tiny vision-language-action transformer.

    image (96x96x3) --conv stem--> 64 image tokens    --+
    instruction words --embed--> up to 8 text tokens --+--> Transformer --> [ACT] token --> MLP --> next K actions
    learned [ACT] query token ------------------------+

Same recipe as RT-2 / OpenVLA / pi0 / driving models like those at Wayve,
just about 1M parameters instead of billions:
  * images become tokens via a small conv stem + patchify (a ViT with early convolutions).
    v1 used a plain 8x8 linear patch embedding and could not tell squares from circles:
    45 of 49 failures were "right color, wrong shape". Early convolutions fixed that.
  * words become tokens via an embedding table
  * one transformer attends jointly over both modalities
  * an action head predicts a short *chunk* of future actions (as in ACT and pi0),
    which gives smoother, more consistent behavior than predicting one step
"""
import torch
import torch.nn as nn


class TinyVLA(nn.Module):
    def __init__(self, vocab_size, img=96, d=128, layers=4, heads=4,
                 max_tokens=8, chunk=4, action_dim=2, dropout=0.1):
        super().__init__()
        self.chunk, self.action_dim = chunk, action_dim
        n_patches = (img // 12) ** 2  # stem downsamples 2 * 2 * 3 = 12x -> 8x8 grid for 96px
        # vision encoder: two 3x3 convs pick up edges/corners, then a 3x3 stride-3 "patchify"
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, d, 3, stride=3),
        )
        self.img_pos = nn.Parameter(torch.randn(1, n_patches, d) * 0.02)
        # language encoder: embedding table + positions
        self.tok_embed = nn.Embedding(vocab_size, d, padding_idx=0)
        self.txt_pos = nn.Parameter(torch.randn(1, max_tokens, d) * 0.02)
        # tells the transformer which modality each token came from
        self.type_embed = nn.Embedding(3, d)  # 0=action query, 1=text, 2=image
        self.act_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, chunk * action_dim))

    def forward(self, images, tokens):
        """images: (B,3,H,W) normalized floats; tokens: (B,L) int, 0 = padding."""
        B, L = tokens.shape
        x_img = self.patch_embed(images).flatten(2).transpose(1, 2)
        x_img = x_img + self.img_pos + self.type_embed.weight[2]
        x_txt = self.tok_embed(tokens) + self.txt_pos[:, :L] + self.type_embed.weight[1]
        q = self.act_query.expand(B, -1, -1) + self.type_embed.weight[0]
        x = torch.cat([q, x_txt, x_img], dim=1)

        pad = torch.zeros(B, x.shape[1], dtype=torch.bool, device=x.device)
        pad[:, 1:1 + L] = tokens == 0  # don't attend to padding words
        h = self.encoder(x, src_key_padding_mask=pad)
        return self.head(self.norm(h[:, 0])).view(B, self.chunk, self.action_dim)


def preprocess(obs_uint8):
    """(B,H,W,3) uint8 tensor -> (B,3,H,W) float, roughly zero-mean."""
    return (obs_uint8.permute(0, 3, 1, 2).float() / 255.0 - 0.3) / 0.3
