import torch
import torch.nn as nn
import math

class PatchEmbed(nn.Module):
    """Converts an image into a sequence of patch embeddings."""
    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x

class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention mechanism."""
    def __init__(self, embed_dim, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        B, N, E = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, E)
        x = self.proj(x)
        return x

class TransformerBlock(nn.Module):
    """A single Transformer block."""
    def __init__(self, embed_dim, n_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, n_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * 4.0)),
            nn.GELU(),
            nn.Linear(int(embed_dim * 4.0), embed_dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class VisionTransformer(nn.Module):
    """The core ViT model, operating on patch embeddings."""
    def __init__(self, n_patches, embed_dim, depth, n_heads):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + n_patches, embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, patch_embeddings, patch_indices):
        B = patch_embeddings.shape[0]
        x = torch.gather(patch_embeddings, dim=1, index=patch_indices.unsqueeze(-1).expand(-1, -1, patch_embeddings.shape[-1]))
        pos_embed_patches = torch.gather(self.pos_embed[:, 1:, :], dim=1, index=patch_indices.unsqueeze(-1).expand(-1, -1, patch_embeddings.shape[-1]))

        cls_tokens = self.cls_token.expand(B, -1, -1)
        pos_embed = torch.cat([self.pos_embed[:, :1, :], pos_embed_patches], dim=1)

        x = torch.cat((cls_tokens, x), dim=1)
        x = x + pos_embed

        for blk in self.blocks:
            x = blk(x)

        return self.norm(x)

class IJEPAModel(nn.Module):
    """The top-level I-JEPA model with a simplified MLP predictor."""
    def __init__(self, backbone_config, predictor_config):
        super().__init__()
        patch_embed_config = {
            'img_size': backbone_config['img_size'],
            'patch_size': backbone_config['patch_size'],
            'in_chans': backbone_config['in_chans'],
            'embed_dim': backbone_config['embed_dim']
        }
        self.patch_embed = PatchEmbed(**patch_embed_config)

        n_patches = self.patch_embed.n_patches
        vit_config = {
            'n_patches': n_patches,
            'embed_dim': backbone_config['embed_dim'],
            'depth': backbone_config['depth'],
            'n_heads': backbone_config['n_heads']
        }
        self.context_encoder = VisionTransformer(**vit_config)
        self.target_encoder = VisionTransformer(**vit_config)

        self.predictor_head = nn.Sequential(
            nn.Linear(backbone_config['embed_dim'], backbone_config['embed_dim']),
            nn.GELU(),
            nn.Linear(backbone_config['embed_dim'], backbone_config['embed_dim'])
        )

        for param in self.target_encoder.parameters():
            param.requires_grad = False

    def forward(self, images, context_indices, target_indices):
        patch_embeddings = self.patch_embed(images)

        context_features = self.context_encoder(patch_embeddings, context_indices)

        with torch.no_grad():
            target_features = self.target_encoder(patch_embeddings, target_indices)

        if target_features.shape[1] < 2:
            context_mean = context_features[:, 1:, :].mean(dim=1) if context_features.shape[1] > 1 else context_features.mean(dim=1)
            return context_mean, context_mean.detach()

        context_mean = context_features[:, 1:, :].mean(dim=1)
        target_mean_gt = target_features[:, 1:, :].mean(dim=1)

        predicted_mean = self.predictor_head(context_mean)

        return predicted_mean, target_mean_gt
