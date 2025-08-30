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
    x, y,
    test_size=0.1,
    random_state=42,
    shuffle=True,
)

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler
# scaler = MinMaxScaler()
scaler = StandardScaler()
# scaler = MaxAbsScaler()
# scaler = RobustScaler()

scaler.fit(x_train)
x_train = scaler.transform(x_train)
x_test = scaler.transform(x_test)

# 7. 데이터를 텐서로 변환 (오류 수정)
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)

# ★★★ 중요: .to_numpy()를 추가하여 pandas.Series를 numpy 배열로 변환
y_train = torch.tensor(y_train.to_numpy(), dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test.to_numpy(), dtype=torch.float32).unsqueeze(1).to(DEVICE)

# 8. 모델 정의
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

# 9. 손실 함수와 옵티마이저 정의
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 10. 훈련 함수 정의
def train(model, criterion, optimizer, x, y):
    model.train() # 훈련 모드로 전환
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)
    
    loss.backward()
    optimizer.step()
    
    return loss.item()

# 11. 훈련 루프
epochs = 1000
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    if epoch % 20 == 0 or epoch == 1: # 로그를 간결하게 출력
        print('epochs: {}, loss: {:.4f}'.format(epoch, loss))

print("================================")

# 12. 평가 함수 정의
def evaluate(model, criterion, x, y):
    model.eval() # 평가 모드로 전환
    
    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_predict, y) # (예측값, 실제 정답)
        # y_pred_labels = (y_pred > 0.5).float() # 아래에서 처리하므로 중복
    return loss2.item()

# 13. 최종 평가
y_predict = model(x_test)
y_predict_labels = (y_predict > 0.5).float() # 예측값을 0 또는 1로 변환

# CPU로 데이터 이동 및 numpy로 변환하여 정확도 계산
acc = accuracy_score(y_test.cpu().numpy(), y_predict_labels.cpu().numpy())
loss = criterion(y_predict, y_test)

print("최종 loss : ", loss.item())
print("최종 acc : ", acc)

# 최종 loss :  0.3238401412963867
# 최종 acc :  0.8637300048473098

# ================================
# 최종 loss :  0.3254874348640442
# 최종 acc :  0.8631846825012118
