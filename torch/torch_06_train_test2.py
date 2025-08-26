import numpy as np
import torch

import torch.nn as nn
import torch.optim as optim

from sklearn.model_selection import train_test_split

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)

x = np.array(range(100))
y = np.array(range(1, 101))
x_pred = np.array([101, 102])

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size = 0.8, shuffle = True,
)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVCIE).to(DEVCIE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVCIE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVCIE).to(DEVCIE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVCIE)
x_pred = torch.tensor(x_pred, dtype=torch.float32).to(DEVCIE).to(DEVCIE)

mean = torch.mean(x_train)
std = torch.std(x_train)

x_train = (x_train - mean) / std
x_test = (x_test - mean) / std
x_pred = (x_pred - mean) / std

model = nn.Sequential(
    nn.Linear(1, 16),
    nn.Linear(16, 64),
    nn.Linear(64, 32),
    nn.Linear(32, 16),
    nn.Linear(16, 1),
).to(DEVICE)

criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()
    
    hypothesis = model(x)
    
    loss = criterion(hypothesis, y)
    
    loss.backward()
    optimizer.step()
    
    return loss.item()

epochs = 4000

for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print('epoch: {}, loss: {}'.format(epoch, loss))
    
print("=========================================")

def evaluate(model, criterion, x, y):
    model.eval()
    
    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y) # (예측값, 실제 정답)
    return loss2.item()

loss2 = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", loss2)

result = model(x_pred)
print('예측값 : ', result.detach().cpu().numpy())
