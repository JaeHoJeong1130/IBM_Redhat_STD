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
path = "/home/jjh/Project/_data/kaggle/bank/" # 사용자 환경에 맞게 경로를 수정해주세요.

train_csv = pd.read_csv(path + "train.csv", index_col=0)    # [165034 rows x 13 columns]
test_csv = pd.read_csv(path + "test.csv", index_col=0)      # [110023 rows x 12 columns]
submission_csv = pd.read_csv(path + "sample_submission.csv")

# 문자 데이터 수치화!!!
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
train_csv['Geography'] = le.fit_transform(train_csv['Geography'])
train_csv['Gender'] = le.fit_transform(train_csv['Gender'])
train_csv['Surname'] = le.fit_transform(train_csv['Surname'])

# le.fit(train_csv['Geography'])
# train_csv['Geography'] = le.transform(train_csv['Geography'])

test_csv['Geography'] = le.fit_transform(test_csv['Geography'])
test_csv['Gender'] = le.fit_transform(test_csv['Gender'])
test_csv['Surname'] = le.fit_transform(test_csv['Surname'])
# print(train_csv['Geography'].value_counts())
# 0    94215
# 2    36213
# 1    34606
# print(train_csv['Gender'].value_counts())
# 1    93150
# 0    71884

train_csv = train_csv.drop(["CustomerId", "Surname", "CreditScore"], axis = 1) # [165034 rows x 9 columns]
test_csv = test_csv.drop(["CustomerId", "Surname", "CreditScore"], axis = 1)   # [165034 rows x 8 columns]

x = train_csv.drop(['Exited'], axis = 1)    # 165034, 8
y = train_csv['Exited']                     # 165034,

##################### 소수 클래스 증폭 #########################
# smote = SMOTE(sampling_strategy='auto', random_state=42)  # sampling_strategy를 조정하면 증폭 비율 변경 가능
# x_resampled, y_resampled = smote.fit_resample(x, y)

# 증폭된 데이터를 새로운 데이터프레임으로 저장
train_resampled = pd.DataFrame(x, columns=x.columns)
train_resampled['Exited'] = y

# 증폭된 데이터를 CSV로 저장
train_resampled.to_csv(path + "train_balanced.csv", index=False)

train_csv = pd.read_csv(path + 'train_balanced.csv')

x = train_csv.drop(['Exited'], axis = 1)
y = train_csv['Exited']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.9, shuffle = True, random_state=337,
    stratify = y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)

# 기존 코드
# y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
# y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

# 수정 코드
y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1).to(DEVICE)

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

model = Model(9, 1).to(DEVICE)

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

# 오래걸림
