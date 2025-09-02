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

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)

# 1. 데이터
path = './_data/torch'
train_dataset = MNIST(path, train=True, download=True)
test_dataset = MNIST(path, train=False, download=True)

# print(train_dataset)
# # ataset MNIST
# #     Number of datapoints: 60000
# #     Root location: ./_data/torch
# #     Split: Train
# print(type(train_dataset)) # <class 'torchvision.datasets.mnist.MNIST'>
# print(train_dataset[0]) # (<PIL.Image.Image image mode=L size=28x28 at 0x7E7FAEECBF40>, 5)

x_train, y_train = train_dataset.data/255, train_dataset.targets
x_test, y_test = test_dataset.data/255, test_dataset.targets

# x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
# x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)

# y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
# y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

# print(x_train.shape, y_train.size()) # torch.Size([60000, 28, 28]) torch.Size([60000])
# print(np.min(x_train.numpy()), np.max(x_train.numpy())) # 0.0 1.0

x_train, x_test = x_train.view(-1, 28*28), x_test.reshape(-1, 784)
# print(x_train.shape, x_test.size()) # torch.Size([60000, 784]) torch.Size([60000, 784])

train_dset = TensorDataset(x_train, y_train)
test_dset = TensorDataset(x_test, y_test)

train_loader = DataLoader(train_dset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dset, batch_size=32, shuffle=True)

# 2. 모델
class DNN(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        # super(self, DNN).__init__() # 위와 동일
        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout()
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout()
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout()
        )
        self.output_layer = nn.Linear(32, 10)
        
        
    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.output_layer(x)
        return x

model = DNN(784).to(DEVICE)

# 3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.1e-4)

def train(model, criterion, optimizer, loader):
    epoch_loss = 0
    epoch_acc = 0
    
    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        
        optimizer.zero_grad()
        
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        
        loss.backward()
        optimizer.step() # w2 = w1 - lr * 로스를 웨이트로 미분한값
        
        y_predict = torch.argmax(hypothesis, 1)
        acc = (y_predict == y_batch).float().mean()
        
        epoch_loss += loss.item()
        epoch_acc += acc
    
    return epoch_loss / len(loader), epoch_acc / len(loader)


def evaluate(model, criterion, loader):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0
    
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            
            hypothesis = model(x_batch)
            loss = criterion(hypothesis, y_batch)
            
            y_predict = torch.argmax(hypothesis, 1)
            acc = (y_predict == y_batch).float().mean()
            
            epoch_loss += loss.item()
            epoch_acc += acc
        return epoch_loss / len(loader), epoch_acc / len(loader)
    
EPOCH = 100
for epoch in range(1, EPOCH+1):
    loss, acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'epoch : {epoch}, loss : {loss:.4f}, acc : {acc:.3f}, \
        val_loss : {val_loss:.4f}, val_acc : {val_acc:.3f}')
    
# 4. 평가, 예측
loss, acc = evaluate(model, criterion, test_loader)
print("=============================================")
print('최종 Loss : ', loss)
print('최종 acc : ', round(acc.item(), 4))
