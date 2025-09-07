from torchvision.datasets import MNIST

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader
import random

SEED = 337
random.seed(SEED) # 파이썬 랜덤 고정
np.random.seed(SEED) # 넘파이 랜덤 고정
torch.manual_seed(SEED) # 토치 랜덤 고정
torch.cuda.manual_seed(SEED) # 토치 쿠다 시드 고정

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)

path = "/home/jjh/Project/_data/kaggle/netflix-stock-prediction/"

train_csv = pd.read_csv(path + 'train.csv')

# import matplotlib.pyplot as plt
# data = train_csv.iloc[:, 1:4]
# data['종가'] = train

from torch.utils.data.dataset import Dataset, TensorDataset
from torch.utils.data import DataLoader

class Custom_Dataset(Dataset):
    def __init__(self, df, timesteps = 30):
        self.train_csv = df
        
        self.x = self.train_csv.iloc[:, 1:4].values.astype(np.float32)
        self.x = (self.x - np.min(self.x, axis=0)) / \
            (np.max(self.x, axix=0) - np.min(self.x, axis=0)) # MinMaxScaler
            
        self.y = self.train_csv['Close'].values.astype(np.float32)
        self.timesteps = timesteps
        
    # (10, 1) -> (8, 3, 1) 전체 - timestep + 1
    # (967, 3) -> (n, 30, 3)
    def __len__(self):
        return len(self.x) - self.timesteps + 1      # 행 - TimeSteps + 1
    
    def __getitem__(self, index):
        x = self.x[index : index + self.timesteps]   # x[idx : idx + 타입스텝스]
        y = self.y[index + self.timesteps]           # y[idx + 타임스텝스]
        
        return x, y

custom_dataset = Custom_Dataset(df=train_csv, timesteps=30)

train_loader = DataLoader(custom_dataset, batch_size=32)

for batch_idx, (xb, yb) in enumerate(train_loader):
    print("====== 배치 : ", batch_idx, "===========")
    print("x : ", xb)
    print("y : ", yb)

# 모델
class RNN(nn.Module):
    def __init__(self):
        super
        
        self.rnn = nn.RNN(input_size=3,
                          hidden_size=64,
                          num_layers=3,
                          batch_first=True,
                          )
        # self.fc1 = nn.Linear(in_features=30*64, out_features=32)
        self.fc1 = nn.Linear(in_features=64, out_features=32)
        self.fc2 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x, _ = self.rnn(x)
        
        # x = torch.reshape(-1, 30*64)
        x = x[:, -1, :]
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

model = RNN().to(DEVICE)

# 3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
'''

from tqdm import tqdm

for epoch in range(1, 201):
    iterator = tqdm(train_loader)
    for x, y in iterator:
        optim.zero_grad()
        
        hypothesis = model(x.to(DEVICE))
        loss = nn.MSELoss()(hypothesis, y.to(DEVICE))
        
        loss.backward()
        optim.step()
        
        iterator.set_description(f'epoch: {epoch}, loss: {round(loss.item(), 5)}')
                    
'''
save_path = '/home/jjh/Project/_save/torch/'
# torch.save(model.state_dict(), save_path + 't25_netflix.pth')

# 4. 평가, 예측
y_predict = []
total_loss = 0
y_true = []

with torch.no_grad():
    model.load_state_dict(torch.load(save_path + 't25_netflix.pth', map_location=DEVICE))
    
    for x_test, y_test in train_loader:
        y_pred = model(x_test.type(torch.FloatTensor).to(DEVICE))
        y_predict.append(y_pred.cpu().numpy())
        y_true.append(y_test.cpu().numpy())
        
        loss = nn.MSELoss()(y_pred, y_test.type(torch.FloatTensor).to(DEVICE))
        total_loss += loss / len(train_loader)
        
from sklearn.metrics import r2_score

y_predict = np.array(y_predict)
y_true = np.array(y_true)

r2 = r2_score(y_true, y_predict)
print('R2 :', r2)
print('total loss :', total_loss.item())
