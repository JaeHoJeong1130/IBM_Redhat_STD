"""
py 3.9.20
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
"""

import torch
import torch.version

print('torch 버전 : ', torch.version)

cuda_available = torch.cuda.is_available()
print('CUDA 사용 가능 여부 : ', cuda_available)

gpu_count = torch.cuda.device_count()
print('사용 가능 GPU 개수 : ', gpu_count)

if cuda_available:
    current_device = torch.cuda.current_device()
    print('현재 사용중인 GPU 장치 ID : ', current_device)
    print('현재 GPU 이름 : ', torch.cuda.get_device_name(current_device))
else:
    print("GPU 없음")
    
# CUDA 버전 확인
print('CUDA 버전 : ', torch.version.cuda)
# CUDNN 버전 확인
cudnn_version = torch.backends.cudnn.version()
if cudnn_version is not None:
    print("cuDNN 버전 : ", cudnn_version)
else:
    print('cuDNN 없음')
