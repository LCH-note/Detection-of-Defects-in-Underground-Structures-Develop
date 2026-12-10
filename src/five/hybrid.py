"""수업용 model_v2base.py의 ResNet50 + MiT 구조를 PyTorch로 구성한다.

출처와 MIT 사용 조건은 HYBRID-LICENSE.txt에 명시했다.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


def norm(x):
    # 참고 코드가 매 호출마다 새로 만들던 단위 가중치 LayerNorm과 같다.
    return F.layer_norm(x.movedim(1, -1), (x.size(1),)).movedim(-1, 1)


class TransformerBlock(nn.Module):
    def __init__(self, channels, heads, factor, expansion):
        super().__init__()
        hidden = channels * expansion
        self.key = nn.Conv2d(channels, channels, factor, factor)
        self.value = nn.Conv2d(channels, channels, factor, factor)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.mix = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.Conv2d(hidden, hidden, 1), nn.GELU(), nn.Conv2d(hidden, channels, 1))

    def forward(self, x):
        z = norm(x)
        query = z.flatten(2).transpose(1, 2)
        key = self.key(z).flatten(2).transpose(1, 2)
        value = self.value(z).flatten(2).transpose(1, 2)
        # 불필요한 대형 attention 행렬을 반환하지 않는다.
        attended, _ = self.attention(query, key, value, need_weights=False)
        x = x + attended.transpose(1, 2).reshape_as(x)
        return x + self.mix(norm(x))


def double_conv(in_channels, out_channels):
    hidden = (in_channels + out_channels) // 2
    return nn.Sequential(nn.Conv2d(in_channels, hidden, 3, padding=1), nn.BatchNorm2d(hidden),
                         nn.ReLU(inplace=True), nn.Conv2d(hidden, out_channels, 3, padding=1),
                         nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class HybridSegmentor(nn.Module):
    def __init__(self, weights):
        super().__init__()
        resnet = resnet50(weights=None)
        resnet.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.cnn = nn.ModuleList([nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu),
                                  nn.Sequential(resnet.maxpool, resnet.layer1), resnet.layer2,
                                  resnet.layer3, resnet.layer4])
        self.mit = nn.ModuleList()
        previous = 3
        for channels, heads, reduction, expansion in [(64, 1, 8, 8), (256, 2, 4, 8),
                                                       (512, 8, 2, 4), (1024, 8, 1, 4)]:
            # 3×3 패치 전개 후 1×1 투영을 동일한 stride 2 합성곱으로 계산한다.
            self.mit.append(nn.Sequential(
                nn.Conv2d(previous, channels, 3, stride=2, padding=1),
                TransformerBlock(channels, heads, reduction, expansion),
                TransformerBlock(channels, heads, reduction, expansion)))
            previous = channels
        self.sides = nn.ModuleList(
            nn.Sequential(double_conv(2*c, c), double_conv(c, 1)) for c in (64, 256, 512, 1024, 1024))
        self.fusion = nn.Conv2d(5, 4, 1)

    def forward(self, images):
        cnn = mit = images
        maps = []
        for i, layer in enumerate(self.cnn):
            cnn = layer(cnn)
            features = cnn
            if i < len(self.mit):
                mit = self.mit[i](mit)
                features = torch.cat([mit, cnn], dim=1)
            side = self.sides[i](features)
            maps.append(F.interpolate(side, images.shape[-2:], mode="bilinear", align_corners=True))
        return self.fusion(torch.cat(maps, dim=1))
