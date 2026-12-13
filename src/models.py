"""Custom CNN classifiers, trained from random initialisation (no pretrained weights)."""
import torch
import torch.nn as nn

CLASSES = ["notebook", "sticky_note", "sticker", "photo", "ticket"]


def conv_block(c_in, c_out):
    """3x3 conv -> BatchNorm -> ReLU -> 2x2 max pool. Halves the spatial size."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ScrapbookCNN(nn.Module):
    """channels=(32, 64, 128) is the baseline; (32, 64, 128, 256) is the deeper variant.

    Input 3x128x128. Each block halves H and W, so three blocks give 128x16x16 and
    four give 256x8x8. Global average pooling collapses that to one vector per image,
    which keeps the classifier head tiny (important with only a few hundred images).
    """

    def __init__(self, channels=(32, 64, 128), num_classes=len(CLASSES), dropout=0.3):
        super().__init__()
        chans = [3, *channels]
        self.features = nn.Sequential(*[conv_block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(channels[-1], num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(self.dropout(x))


def build_model(name):
    """Every experiment uses the 3-block network except "deeper" (4 blocks)."""
    return ScrapbookCNN(channels=(32, 64, 128, 256) if name == "deeper" else (32, 64, 128))


if __name__ == "__main__":
    for n in ("baseline", "deeper"):
        m = build_model(n)
        out = m(torch.randn(2, 3, 128, 128))
        print(n, tuple(out.shape), f"{sum(p.numel() for p in m.parameters()):,} params")
