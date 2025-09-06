import torch
from torch.utils.data import Dataset, DataLoader

# 1. 커스텀 데이터셋 맹글기.
class MyDataset(Dataset):
    def __init__(self):
        self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
        self.y = [0, 1, 0, 1, 0]
        
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
        # return torch.tensor(self.x[idx]), torch.tensor(self.y[idx])
        return self.x[idx], self.y[idx]
    
# 2. 데이터셋의 인스턴스 생성
dataset = MyDataset()

# 3. DataLoader에 넣기
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# 4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print(batch_idx)
    print(xb)
    print(yb)
