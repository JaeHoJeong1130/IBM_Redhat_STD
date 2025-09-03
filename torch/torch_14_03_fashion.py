# TODO

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import random

# FashionMNIST를 import 합니다.
from torchvision.datasets import FashionMNIST

# 1. 기본 설정 및 시드 고정
SEED = 337
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch :', torch.__version__, '사용 device :', DEVICE)

# 1. 데이터
import torchvision.transforms as tr
transf = tr.Compose([tr.Resize(56), tr.ToTensor()])
# to.Tensor = 토치텐서바꾸기 + minmaxScaler

# 2. 데이터 준비 (MNIST -> FashionMNIST로 변경)
path = './_data/torch'
# MNIST 대신 FashionMNIST를 다운로드합니다.
train_dataset = FashionMNIST(path, train=True, download=True, transform=transf)
test_dataset = FashionMNIST(path, train=False, download=True, transform=transf)

img_tensor, label = train_dataset[0]

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False) # 평가 시에는 보통 shuffle하지 않습니다.

# 3. 모델 정의 (기존 코드와 동일)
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

# 4. 컴파일, 훈련 (기존 코드와 동일)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4) # 0.1e-4는 1e-5와 같습니다. 1e-4로 변경해도 좋습니다.

def train(model, criterion, optimizer, loader):
    model.train() # 훈련 모드로 전환
    epoch_loss = 0
    epoch_acc = 0
    
    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        
        optimizer.zero_grad()
        
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        
        loss.backward()
        optimizer.step()
        
        y_predict = torch.argmax(hypothesis, 1)
        acc = (y_predict == y_batch).float().mean()
        
        epoch_loss += loss.item()
        epoch_acc += acc.item() # .item()으로 스칼라 값을 가져옵니다.
    
    return epoch_loss / len(loader), epoch_acc / len(loader)

def evaluate(model, criterion, loader):
    model.eval() # 평가 모드로 전환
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
            epoch_acc += acc.item()
    return epoch_loss / len(loader), epoch_acc / len(loader)

EPOCH = 20 # FashionMNIST는 MNIST보다 조금 더 복잡하므로 Epoch를 조절해볼 수 있습니다.
for epoch in range(1, EPOCH + 1):
    loss, acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'Epoch: {epoch:02}, Loss: {loss:.4f}, Acc: {acc:.3f}, Val_Loss: {val_loss:.4f}, Val_Acc: {val_acc:.3f}')

# 5. 최종 평가
print("=============================================")
final_loss, final_acc = evaluate(model, criterion, test_loader)
print(f'최종 Loss: {final_loss:.4f}')
print(f'최종 Acc: {final_acc:.4f}')

# 최종 Loss: 0.3232
# 최종 Acc: 0.8826
