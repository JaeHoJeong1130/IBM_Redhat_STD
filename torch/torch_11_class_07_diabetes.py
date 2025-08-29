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

# 5. 데이터 분할
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    shuffle=True,
    stratify=y # stratify=y 추가하여 y 라벨 비율을 유지하는 것이 좋습니다.
)

# 6. 스케일링 (올바른 방법으로 수정)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test) # ★★★ 중요: test 데이터에는 transform만 적용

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

model = Model(7, 1).to(DEVICE)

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
epochs = 500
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

# 최종 loss :  10.131157875061035
# 최종 acc :  0.7251908396946565

# 최종 loss :  7.665503978729248
# 최종 acc :  0.7022900763358778
