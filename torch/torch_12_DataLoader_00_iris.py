from sklearn.datasets import load_iris

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

SEED = 337
random.seed(SEED) # 파이썬 랜덤 고정
np.random.seed(SEED) # 넘파이 랜덤 고정
torch.manual_seed(SEED) # 토치 랜덤 고정
torch.cuda.manual_seed(SEED) # 토치 쿠다 시드 고정

# 1. DEVICE 설정
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)

# 2. 데이터 로드
datasets = load_iris()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.9, shuffle = True, random_state=337,
    stratify = y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)

y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

print("==================================================================")
print(x_train.dtype)
print(x_train.shape, y_train.shape)
print(type(x_train))
print("==================================================================")
#############################################################################################
#################################  torch 데이터셋 만들기 ######################################
from torch.utils.data import TensorDataset # x, y 합차기
from torch.utils.data import DataLoader # batch 정의!!!

#################################### 1. x와 y를 합친다 ########################################
train_set = TensorDataset(x_train, y_train) # tuple 형태로
test_set = TensorDataset(x_test, y_test)
# print(train_set) # <torch.utils.data.dataset.TensorDataset object at 0x7b3f8e117df0>
# print(type(train_set)) # <class 'torch.utils.data.dataset.TensorDataset'>
# print(len(train_set)) # 512
# print(train_set[0]) # 첫번째 x
# (tensor([ 0.1583, -1.0541,  0.0983,  0.0202, -0.5131, -0.5023, -0.5389, -0.3580,
#         -1.0740, -0.5137, -0.2488, -1.5180, -0.1902, -0.2720, -0.7703, -0.5993,
#         -0.4796, -0.2090,  0.0650, -0.4177,  0.1907, -1.2329,  0.1890, -0.0125,
#         -0.4318, -0.3385, -0.2672,  0.1511,  0.2899, -0.0951], device='cuda:0'), tensor([1.], device='cuda:0'))
# print(train_set[0][0]) # 첫번째 x
# tensor([ 0.1583, -1.0541,  0.0983,  0.0202, -0.5131, -0.5023, -0.5389, -0.3580,
#         -1.0740, -0.5137, -0.2488, -1.5180, -0.1902, -0.2720, -0.7703, -0.5993,
#         -0.4796, -0.2090,  0.0650, -0.4177,  0.1907, -1.2329,  0.1890, -0.0125,
#         -0.4318, -0.3385, -0.2672,  0.1511,  0.2899, -0.0951], device='cuda:0')
# print(train_set[0][1]) # 첫번째 y
# tensor([1.], device='cuda:0')

#################################### 2. batch를 정의한다 ########################################
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)
# print(len(train_loader)) # 6
# print(train_loader)
# print(train_loader[0]) # 에러
# print(train_loader[0][0]) # 에러
# print("==================================================================")
# 이터레이터 데이터 확인하기
# # 1. for문으로 확인
# for i in train_loader:
#     print(i)
#     break
# for x_batch, y_batch in train_loader:
#     print(x_batch)
#     print(y_batch)
#     break

# # 2. next() 사용
# data_iterator = iter(train_loader)
# a = data_iterator.next() # 파이썬 버전이 올라가면서 .next() 막힘
# a = next(data_iterator)
# print(a)
# print("==================================================================")
# exit()
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # super(Model, self).__init__() # 위 코드와 같은 의미 nn.Module에 있는 Model과 self 다 쓰겠다
        ### 모델에 대한 정의 부분을 구현 ###
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 32)
        self.linear4 = nn.Linear(32, 16)
        self.linear5 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.linear3(x)
        x = self.relu(x)
        x = self.linear4(x)
        x = self.silu(x)
        x = self.linear5(x)
        return x

model = Model(4, 3).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, loader):
    # model.train()
    total_loss = 0
    
    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)

epochs = 700
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, train_loader)
    print('epochs: {}, loss: {}'.format(epoch, loss))
    
print("================================")

def evaluate(model, criterion, loader):
    model.eval()
    total_loss2 = 0
    
    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss2 = criterion(y_pred, y_batch) # (예측값, 실제 정답)
            total_loss2 += loss2.item()
            
            y_pred_labels = torch.argmax(y_pred, dim=1) 
            acc = accuracy_score(y_batch.cpu(), y_pred_labels.cpu())
    
    return total_loss2 / len(loader), acc


last_loss, acc = evaluate(model, criterion, test_loader)
print("최종 loss : ", last_loss)
print("최종 acc : ", acc)

print("================================")
y_predict = model(x_test)
y_predict = y_predict.detach().cpu().numpy()

# 각 행(axis=1)에서 가장 큰 값의 인덱스를 반환
y_predict = np.argmax(y_predict, axis=1)

y_test = y_test.detach().cpu().numpy()

acc2 = accuracy_score(y_test, y_predict)
print("acc : ", acc2)

# 최종 loss :  2.7815488579108205e-07
# 최종 acc :  1.0
