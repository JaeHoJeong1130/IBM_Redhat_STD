# TODO

from torchvision.datasets import MNIST

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import random

SEED = 337
random.seed(SEED) # 파이썬 랜덤 고정
np.random.seed(SEED) # 넘파이 랜덤 고정
torch.manual_seed(SEED) # 토치 랜덤 고정
torch.cuda.manual_seed(SEED) # 토치 쿠다 시드 고정

# USE_CUDA = torch.cuda.is_available()
# DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)

# 1. 데이터
datasets = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x = np.array([[1, 2, 3],
              [2, 3, 4],
              [3, 4, 5],
              [4, 5, 6],
              [5, 6, 7],
              [6, 7, 8],
              [7, 8, 9]]
              )

y = np.array([4, 5, 6, 7, 8, 9, 10])

x_test = np.array([[8, 9, 10]])
y_test = np.array([11])
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)
y_test = y_test.reshape(-1, 1)

# print(x.shape, y.shape) # (7, 3) (7,)
x = x.reshape(x.shape[0], x.shape[1], 1)
# print(x.shape) # (7, 3, 1)

y = y.reshape(-1, 1)
# print(y.shape) # (7, 1)

x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).to(DEVICE)

train_set = TensorDataset(x, y)
train_loader = DataLoader(train_set, batch_size=2, shuffle=True)

test_set = TensorDataset(x_test, y_test)
test_loader = DataLoader(test_set, batch_size=2, shuffle=False)

# 2. 모델
class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn_layer1 = nn.RNN(
            input_size=1, # feature 개수, 텐서플로에서는 input_dim
            hidden_size=32, # output_node의 개수, 텐서플로에서는 unit
            num_layers=1, # 디폴트, RNN은닉층의 레이어의 개수
            batch_first=True, # 이거 써주면 원래대로 돌리는거. 디폴트는 False
            # 원래는 (N, 3, 1)인데 False옵션으로 하면 (3, N, 1)
            # 그래서 다시 True 주면 원위치 된다, 그러니 그냥 True로 해서 이 옵션은 무조건 넣는다
        ) # (N, 3, 32)
        # self.rnn_layer1 = nn.RNN(1, 32, batch_first=True)
        
        
        self.fc1 = nn.Linear(3*32, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x, __class__ = self.rnn_layer1(x) # _은 아웃풋
        x = self.relu(x)
        
        # ############### 1. reshape : 잘돌아가
        x = x.reshape(-1, 3*32)
        # ############### 2. view : 에러 (view는 연속적 메모리 데이터에만 해당)
        # x = x.view(-1, 3*32)
        # ############### 3. contiguous를 이용해서 연속적인 메모리라고 인식시킨다
        x = x.contiguous()
        x = x.view(-1, 3*32)
        
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x
    
model = RNN().to(DEVICE)

# from torchsummary import summary
# summary(model, (3, 1))

# 3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, loader):
    # [수정] 훈련 시작 시 모델을 훈련 모드로 전환
    model.train()
    epoch_loss = 0
    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    return epoch_loss / len(loader)

def evaluate(model, criterion, loader):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for x_batch, y_batch in loader:
            hypothesis = model(x_batch)
            loss = criterion(hypothesis, y_batch)
            epoch_loss += loss.item()
    return epoch_loss / len(loader)

EPOCH = 200
for epoch in range(1, EPOCH + 1):
    # [수정] acc 관련 로직 모두 제거
    loss = train(model, criterion, optimizer, train_loader)
    val_loss = evaluate(model, criterion, test_loader)
    if epoch % 10 == 0:
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val_Loss: {val_loss:.4f}')
    
# 4. 평가, 예측
print("=============================================")
final_loss = evaluate(model, criterion, test_loader)
print(f'최종 Val_Loss : {final_loss:.4f}')

# 예측
print("=============================================")
model.eval()
with torch.no_grad():
    prediction = model(x_test)
print(f"예측 결과: {prediction.item():.4f}")
