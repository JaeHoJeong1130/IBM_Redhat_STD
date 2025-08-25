import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)

x = np.array([range(10), range(21, 31), range(201, 211)])
y = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
              [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]])

x = x.T
y = y.T

x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)

mean = torch.mean(x)
std = torch.std(x)

x = (x - mean) / std

model = nn.Sequential(
    nn.Linear(3, 16),
    nn.Linear(16, 64),
    nn.Linear(64, 32),
    nn.Linear(32, 16),
    nn.Linear(16, 2),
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

epochs = 400

for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print('epoch: {}, loss: {}'.format(epoch, loss))
    
print("=========================================")

def evaluate(model, criterion, x, y):
    model.eval()
    
    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y) # (예측값, 실제 정답)
    return loss2.item()

loss2 = evaluate(model, criterion, x, y)
print("최종 loss :", loss2)

x_pred = (torch.Tensor([[10, 31, 211]]).to(DEVICE) - mean) / std

result = model(x_pred)
print('4의 예측값 :', result)
print('[[10, 1.9, 0]]의 예측값 : ', result.detach().cpu().numpy())

# 최종 loss : 8.250236511230469
# 4의 예측값 : tensor([[5.4683, 5.4730]], device='cuda:0', grad_fn=<AddmmBackward0>)
