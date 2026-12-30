"""Model definitions: a small baseline CNN and EfficientNet-B0 transfer learning."""
import timm
import torch
from torch import nn

FROZEN_STAGES = 5  # stem + first 5 of 7 stages stay at their ImageNet weights

class BaselineCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                                  nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))

def efficientnet(n_classes, pretrained_path=None):
    m = timm.create_model("efficientnet_b0", pretrained=False)
    if pretrained_path:
        # Legacy pickle format from the official timm GitHub release (sha256 starts 3dd342df).
        m.load_state_dict(torch.load(pretrained_path, map_location="cpu", weights_only=False))
    m.reset_classifier(n_classes)
    return m

def frozen_part(m, x):
    return m.blocks[:FROZEN_STAGES](m.bn1(m.conv_stem(x)))

def trainable_modules(m):
    return [m.blocks[FROZEN_STAGES:], m.conv_head, m.bn2, m.classifier]

def tail(m, f):
    return m.forward_head(m.bn2(m.conv_head(m.blocks[FROZEN_STAGES:](f))))

def load_trained(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    m = efficientnet(len(ck["classes"]))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck["classes"]
