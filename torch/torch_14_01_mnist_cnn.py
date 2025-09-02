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
import torchvision.transforms as tr
transf = tr.Compose([tr.Resize(56), tr.ToTensor()])
# to.Tensor = 토치텐서바꾸기 + minmaxScaler

path = './_data/torch'
train_dataset = MNIST(path, train=True, download=True, transform=transf)
test_dataset = MNIST(path, train=False, download=True, transform=transf)
# print(len(train_dataset)) # 60000
# print(train_dataset[0][0])
# print(train_dataset[0][1]) # 5

img_tensor, label = train_dataset[0]
# print(label) # 5
# print(img_tensor.shape) # torch.Size([1, 56, 56])
# print(img_tensor.min(), img_tensor.max()) # tensor(0.) tensor(0.9922)

########################### 이미 다 처리 됨 ############################
# x_train, y_train = train_dataset.data/255, train_dataset.targets
# x_test, y_test = test_dataset.data/255, test_dataset.targets

# x_train, x_test = x_train.view(-1, 28*28), x_test.reshape(-1, 784)

# train_dset = TensorDataset(x_train, y_train)
# test_dset = TensorDataset(x_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# print(len(train_loader)) # 1875
# print(len(test_loader)) # 1875


# 2. 모델
class CNN(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        # super(self, DNN).__init__() # 위와 동일
        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size=(3, 3), stride=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2), stride=2),
            nn.Dropout(0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=(3, 3), stride=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout(0.2)
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=(3, 3), stride=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)), # (n, 16, 5, 5)
            nn.Dropout(0.2)
        )
        
        self.flatten = nn.Flatten()
        
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*5*5, 64),
            nn.ReLU(),
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.output_layer = nn.Linear(32, 10)
        
        
    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        
        x = self.flatten(x)
        
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(1).to(DEVICE)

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

# ================================
# 최종 loss :  0.40428804600438506
# ================================
# acc :  0.8390761075350246
