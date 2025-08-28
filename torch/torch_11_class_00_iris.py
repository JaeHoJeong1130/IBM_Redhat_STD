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

# 3. 데이터 분할
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.7, shuffle=True, random_state=337,
)

# 4. 스케일링 (올바른 방법)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test) # <-- transform만 사용

# 5. 데이터를 텐서로 변환 (올바른 타입과 형태로)
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE) # <-- long 타입, 1차원 유지
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

# # 6. 모델 정의 (올바른 입출력 차원)
# model = nn.Sequential(
#     nn.Linear(8, 64),      # <-- 입력 4
#     nn.ReLU(),
#     nn.Linear(64, 32),
#     nn.ReLU(),
#     nn.Linear(32, 32),
#     nn.ReLU(),
#     nn.Linear(32, 16),
#     nn.SiLU(),
#     nn.Linear(16, 1),      # <-- 출력 3
# ).to(DEVICE)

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


# 7. 손실함수 및 옵티마이저
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 8. 훈련 함수
def train(model, criterion, optimizer, x, y):
    model.train() # train 모드로 설정
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y) # (예측값, 실제값) 순서
    
    loss.backward()
    optimizer.step()
    
    return loss.item()

# 9. 훈련 루프
epochs = 500
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    if epoch % 10 == 0:
        print('epochs: {}, loss: {:.8f}'.format(epoch, loss))

print("================================")

# 10. 평가 함수 (올바른 로직)
def evaluate(model, criterion, x, y):
    model.eval() # eval 모드로 설정
    
    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y) # (예측값, 실제값) 순서
        
        # argmax로 가장 확률이 높은 클래스 인덱스 추출
        y_pred_labels = torch.argmax(y_pred, dim=1) 
        
        acc = accuracy_score(y.cpu(), y_pred_labels.cpu())
    return loss2.item(), acc

# 11. 최종 평가
last_loss, acc = evaluate(model, criterion, x_test, y_test)
print("최종 loss : ", last_loss)
print("최종 acc : ", acc)

y_predict = model(x_test)
print(type(y_predict))
y_predict = y_predict.detach().cpu().numpy()
x_test = x_test.detach().cpu().numpy()

# 최종 loss :  0.11144163459539413
# 최종 acc :  0.9555555555555556

# 최종 loss :  0.9858444929122925
# 최종 acc :  0.9333333333333333
