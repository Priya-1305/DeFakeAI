import torch
import torch.nn as nn
import math

class PatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image_size = config["image_size"]
        self.patch_size = config["patch_size"]
        self.num_channels = config["num_channels"]
        self.hidden_size = config["hidden_size"]
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.projection = nn.Conv2d(self.num_channels, self.hidden_size,
                                    kernel_size=self.patch_size, stride=self.patch_size)

    def forward(self, x):
        x = self.projection(x)
        x = x.flatten(2).transpose(1, 2)
        return x, None

class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_embeddings = PatchEmbeddings(config)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config["hidden_size"]))
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, self.patch_embeddings.num_patches + 1, config["hidden_size"])
        )
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def forward(self, x):
        embeddings, _ = self.patch_embeddings(x)
        cls_tokens = self.cls_token.expand(embeddings.size(0), -1, -1)
        x = torch.cat((cls_tokens, embeddings), dim=1)
        x += self.position_embeddings
        return self.dropout(x)

class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config["num_attention_heads"]
        self.head_dim = config["hidden_size"] // self.num_heads
        self.scale = math.sqrt(self.head_dim)

        self.query = nn.Linear(config["hidden_size"], config["hidden_size"], bias=config["qkv_bias"])
        self.key = nn.Linear(config["hidden_size"], config["hidden_size"], bias=config["qkv_bias"])
        self.value = nn.Linear(config["hidden_size"], config["hidden_size"], bias=config["qkv_bias"])
        self.out = nn.Linear(config["hidden_size"], config["hidden_size"])
        self.dropout = nn.Dropout(config["attention_probs_dropout_prob"])

    def transpose_scores(self, x):
        b, n, c = x.size()
        return x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        q = self.transpose_scores(self.query(x))
        k = self.transpose_scores(self.key(x))
        v = self.transpose_scores(self.value(x))

        scores = torch.matmul(q, k.transpose(-1, -2)) / self.scale
        probs = torch.softmax(scores, dim=-1)
        probs = self.dropout(probs)

        context = torch.matmul(probs, v)
        context = context.transpose(1, 2).reshape(x.size(0), -1, self.num_heads * self.head_dim)
        return self.out(context), probs

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config["hidden_size"])
        self.norm2 = nn.LayerNorm(config["hidden_size"])
        self.attn = Attention(config)
        self.ff = nn.Sequential(
            nn.Linear(config["hidden_size"], config["intermediate_size"]),
            nn.GELU(),
            nn.Linear(config["intermediate_size"], config["hidden_size"])
        )
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def forward(self, x):
        x = x + self.dropout(self.attn(self.norm1(x))[0])
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x

class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.blocks = nn.ModuleList([Block(config) for _ in range(config["num_hidden_layers"])])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x

class ViTForClassification(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embedding = Embeddings(config)
        self.encoder = Encoder(config)
        self.cnn_head = nn.Sequential(
            nn.Conv2d(config["hidden_size"], 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, config["num_classes"])
        )
        self.hidden_size = config["hidden_size"]

    def forward(self, x):
        x = self.embedding(x)
        x = self.encoder(x)
        x = x[:, 1:, :].permute(0, 2, 1)
        b, c, n = x.size()
        h = w = int(math.sqrt(n))
        x = x.view(b, c, h, w)
        return self.cnn_head(x)
