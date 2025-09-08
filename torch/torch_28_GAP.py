import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.randn(1, 64, 10, 10)

# gap = nn.AdaptiveAvgPool2d((1, 1))
# x = gap(x)

# x = nn.AdaptiveAvgPool2d((1, 1))(x)

x = F.adaptive_avg_pool2d(x, (1, 1))

print(x.shape) # torch.Size([1, 64, 1, 1])

# x = x.view(x.size(0), -1)
x = torch.flatten(x, 1)
print(x.shape) # torch.Size([1, 64])
