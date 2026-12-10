
import torch.nn as nn
from ultralytics.nn.modules import CBAM


class C3k2CBAM(nn.Module):
    """
    C3k2 із додатковим модулем уваги CBAM.

    Використовувався під час навчання:
    E2, E3, E5.1, E5.2, E5.3.
    """

    def __init__(self, original_block, channels=128):
        super().__init__()

        self.block = original_block
        self.cbam = CBAM(channels, kernel_size=7)

        self.i = original_block.i
        self.f = original_block.f
        self.type = "C3k2CBAM"

    def forward(self, x):
        return self.cbam(self.block(x))
