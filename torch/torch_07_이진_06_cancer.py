from sklearn.datasets import load_breast_cancer

import numpy as np
import torch

import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)


datasets = load_breast_cancer()

x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.7, shuffle = True, random_state=337,
    stratify = y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)

y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("==================================================================")
print(x_train.dtype)
print(x_train.shape, y_train.shape)
print(type(x_train))
print("==================================================================")

model = nn.Sequential(
    nn.Linear(30, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.SiLU(),
    nn.Linear(16, 1),
    nn.Sigmoid()
).to(DEVICE)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    # model.train()
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)
    
    loss.backward()
    optimizer.step()
    
    return loss.item()

epochs = 200
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print('epochs: {}, loss: {}'.format(epoch, loss))
    
print("================================")

def evaluate(model, criterion, x, y):
    model.eval()
    
    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y) # (예측값, 실제 정답)
        y_pred_labels = (y_pred > 0.5).float()
        acc = accuracy_score(y.cpu(), y_pred_labels.cpu())
    return loss2.item(), acc

last_loss, acc = evaluate(model, criterion, x_test, y_test)
print("최종 loss : ", last_loss)
print("최종 acc : ", acc)

print("================================")
y_predict = model(x_test)
y_predict = y_predict.detach()
print(type(y_predict))
y_predict = y_predict.cpu()
print(type(y_predict))
y_predict = y_predict.numpy()
print(type(y_predict))

y_predict = np.round(y_predict)

y_test = y_test.detach().cpu().numpy()

acc2 = accuracy_score(y_test, y_predict)
print("acc : ", acc2)

# 최종 loss :  2.0489308834075928
# 최종 acc :  0.9532163742690059
