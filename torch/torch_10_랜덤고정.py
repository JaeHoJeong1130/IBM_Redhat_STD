import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import random

SEED = 337
random.seed(SEED) # 파이썬 랜덤 고정
np.random.seed(SEED) # 넘파이 랜덤 고정
torch.manual_seed(SEED) # 토치 랜덤 고정
torch.cuda.manual_seed(SEED) # 토치 쿠다 시드 고정
