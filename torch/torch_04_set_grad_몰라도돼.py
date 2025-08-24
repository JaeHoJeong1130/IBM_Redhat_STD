import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch : ', torch.__version__, '사용 DEVICE : ', DEVICE)

# 1. data
x = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
              [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.5, 1.4, 1.3]]).transpose()
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x = torch.FloatTensor(x).to(DEVICE)
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)

mean = torch.mean(x)
std = torch.std(x)

####################### standard scaling ###########################
x = (x - mean) / std
###################################################################

# 2. model
model = nn.Sequential(
    nn.Linear(2, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)

# 3. compile, fit
criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    # model.train() # 이건 디폴트임 [훈련모드]드랍아웃, 배치정규화 적용
    optimizer.zero_grad() # 기울기 초기화
        # 각 배치마다 기울기를 초기화(0으로)하여, 기울기 누적에 의한 문제 해결
    hypothesis = model(x) # y = xw + b
    
    loss = criterion(hypothesis, y) # loss = mse() = 시그마(y - hypothesis)^2 / n
    
    loss.backward() # 기울기(gradient)값까지만 계산,
    optimizer.step() # 가중치 계산
    
    return loss.item() # 토치 형태에서 수치형태로 바꿔줘야 값을 볼 수 있음
    
epochs = 8000
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    print('epoch: {}, loss: {}'.format(epoch, loss))
    
print("========================================================")
# 4.eval, pred
def evaluate(model, criterion, x, y):
    model.eval() # 반드시 넣어야함
    # 평가에서는 드랍아웃, 배치정규화를 절대 쓰지않는다
    # model.eval()을 빼먹으면 드랍아웃 배치정규화가 다 적용되어버린다
    
    # with torch.no_grad(): # 기울기 갱신은 하지 않겠다
    #     y_predict = model(x)
    #     loss2 = criterion(y, y_predict) # loss의 최종값
        
    torch.set_grad_enabled(False)
    y_predict = model(x)
    loss2 = criterion(y_predict, y) # loss의 최종값 (예측값, 실제 정답)
    torch.set_grad_enabled(True)
    
    return loss2.item()

loss2 = evaluate(model, criterion, x, y)
print("최종 loss : ", loss2)

x_pred = (torch.Tensor([[11, 1.2]]).to(DEVICE) - mean) / std

result = model(x_pred)
print('4의 예측값 : ', result)
print('4의 예측값 : ', result.item())

# 최종 loss :  1.2278178473934531e-11
# 4의 예측값 :  tensor([[4.0000]], grad_fn=<AddmmBackward0>)
# 4의 예측값 :  4.000008583068848
