import torch.nn as nn
import torch.nn.functional as F
from model.resblock import ResBlock, make_stage

class ResNet110(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        #stage 1 : 16 -> 16, s=1
        self.stage1 = make_stage(16, 16, 18, 1)
        
        #stage 2 : 16 -> 32, s=2
        self.stage2 = make_stage(16, 32, 18, 2)

        #stage 3 : 32 -> 64, s=2
        self.stage3 = make_stage(32, 64, 18, 2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)

        out = self.avgpool(out)
        out = out.reshape(out.shape[0], -1)
        out = self.fc(out)
        return out