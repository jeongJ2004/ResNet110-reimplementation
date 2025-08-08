import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, inC, outC, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inC, outC, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outC)

        self.conv2 = nn.Conv2d(outC, outC, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(outC)

        # skip connection 
        if stride != 1 or inC != outC:
            self.downsample_conv = nn.Conv2d(inC, outC, 1, stride=stride, bias=False)
            self.downsample_bn = nn.BatchNorm2d(outC)
            self.use_downSample = True
        else:
            self.use_downSample = False

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # skip connection
        if self.use_downSample:
            identity = self.downsample_conv(identity)
            identity = self.downsample_bn(identity)

        out += identity
        out = F.relu(out)
        return out 
    
def make_stage(inC, outC, n, stride): # n = number of blocks
    layers = []
    layers.append(ResBlock(inC, outC, stride))
    for i in range(n - 1):
        layers.append(ResBlock(outC, outC, stride=1))

    # Or, I could do : layers = [ResBlock(inC, outC, stride)] + [ResBlock(outC, outC, 1) for _ in rang(n - 1)]
    # return nn.Sequential(*layers)
    return nn.Sequential(*layers)

    