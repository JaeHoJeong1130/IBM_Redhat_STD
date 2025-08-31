import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

SEED = 337
random.seed(SEED) # 파이썬 랜덤 고정
np.random.seed(SEED) # 넘파이 랜덤 고정
torch.manual_seed(SEED) # 토치 랜덤 고정
torch.cuda.manual_seed(SEED) # 토치 쿠다 시드 고정

# 1. 환경 설정
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)

# 2. 데이터 경로 설정
path = "/home/jjh/Project/_data/dacon/diabetes/" # 사용자 환경에 맞게 경로를 수정해주세요.

# 3. 결측치 처리 (기존 코드와 동일)
# train.csv 처리
train_df = pd.read_csv(path + "train.csv", index_col=0)
cols_to_replace_train = train_df.columns.difference(["Pregnancies", "Outcome"])
train_df[cols_to_replace_train] = train_df[cols_to_replace_train].replace(0, np.nan)
train_df.fillna(train_df.mean(), inplace=True)

# test.csv 처리
test_df = pd.read_csv(path + "test.csv", index_col=0)
cols_to_replace_test = test_df.columns.difference(["Pregnancies"])
test_df[cols_to_replace_test] = test_df[cols_to_replace_test].replace(0, np.nan)
test_df.fillna(test_df.mean(), inplace=True)


# 4. x, y 분리
x = train_df.drop(['DiabetesPedigreeFunction', 'Outcome'], axis=1)
y = train_df['Outcome']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.9, shuffle = True, random_state=337,
    stratify = y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)

y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

#############################################################################################
#################################  torch 데이터셋 만들기 ######################################
from torch.utils.data import TensorDataset # x, y 합차기
from torch.utils.data import DataLoader # batch 정의!!!

#################################### 1. x와 y를 합친다 ########################################
train_set = TensorDataset(x_train, y_train) # tuple 형태로
test_set = TensorDataset(x_test, y_test)


#################################### 2. batch를 정의한다 ########################################
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)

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
        x = self.sigmoid(x)
        return x

model = Model(7, 1).to(DEVICE)

criterion = nn.BCELoss()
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
    
    return total_loss2 / len(loader)

last_loss = evaluate(model, criterion, test_loader)
print("최종 loss : ", last_loss)

print("================================")
y_predict = model(x_test)
y_predict = y_predict.detach().cpu().numpy()

y_predict = np.round(y_predict)

y_test = y_test.detach().cpu().numpy()

acc2 = accuracy_score(y_test, y_predict)
print("acc : ", acc2)

# ================================
# 최종 loss :  5.2670111656188965
# ================================
# <class 'torch.Tensor'>
# <class 'torch.Tensor'>
# <class 'numpy.ndarray'>
# acc :  0.9473684210526315

# ================================
# 최종 loss :  5.508123874664307
# ================================
# <class 'torch.Tensor'>
# <class 'torch.Tensor'>
# <class 'numpy.ndarray'>
# acc :  0.8181818181818182
