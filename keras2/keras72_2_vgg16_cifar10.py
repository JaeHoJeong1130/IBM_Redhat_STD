import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, GlobalAveragePooling2D
from tensorflow.keras.applications import VGG16
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
import time
import random

# --- 하이퍼파라미터 및 시드 고정 ---
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

EPOCHS = 5      # 테스트를 위해 에포크 수를 줄입니다. 실제 학습 시에는 10 이상으로 설정하세요.
BATCH_SIZE = 32
DATA_NUM = 50000 # 테스트를 위해 데이터 수를 줄입니다. 전체 데이터 사용 시 주석 처리하거나 50000으로 설정하세요.

# --- 1. 데이터 로드 및 전처리 ---
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# 테스트를 위해 데이터 수 줄이기 (옵션)
x_train = x_train[:DATA_NUM]
y_train = y_train[:DATA_NUM]
x_test = x_test[:DATA_NUM//5]
y_test = y_test[:DATA_NUM//5]

# 정규화 (0~1 사이 값으로)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 원-핫 인코딩
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# VGG16 입력 크기에 맞게 이미지 리사이즈 함수
# (32, 32, 3) -> (224, 224, 3)
def resize_images(images):
    # GPU 사용 시 더 빠릅니다.
    return tf.image.resize(images, (224, 224))

x_train_resized = resize_images(x_train)
x_test_resized = resize_images(x_test)

print(f"Original shape: {x_train.shape}")
print(f"Resized shape: {x_train_resized.shape}")


# --- 2. 모델 생성 함수 ---
def build_model(trainable, pooling_layer='flatten'):
    """
    VGG16 기반의 모델을 생성하는 함수
    
    Args:
        trainable (bool): VGG16의 가중치를 동결할지(False) 또는 학습할지(True) 결정
        pooling_layer (str): 'flatten' 또는 'gap' 중 선택
    
    Returns:
        Keras Model 객체
    """
    vgg16 = VGG16(weights='imagenet',
                include_top=False,          # FC Layer는 직접 추가할 것이므로 False로 설정
                input_shape=(224, 224, 3))
    
    # VGG16의 가중치 동결 여부 설정
    vgg16.trainable = trainable
    
    model = Sequential()
    model.add(vgg16)
    
    # Pooling 레이어 추가
    if pooling_layer == 'flatten':
        model.add(Flatten())
    else: # 'gap'
        model.add(GlobalAveragePooling2D())
        
    # 직접 FC Layer 추가
    model.add(Dense(128, activation='relu'))
    model.add(Dense(10, activation='softmax'))
    
    return model

# --- 3. 모델 학습 및 평가 ---
results = {}

# 비교 시나리오 정의
scenarios = {
    "Trainable False + Flatten": {'trainable': False, 'pooling': 'flatten'},
    "Trainable True + Flatten": {'trainable': True, 'pooling': 'flatten'},
    "Trainable False + GAP": {'trainable': False, 'pooling': 'gap'},
    "Trainable True + GAP": {'trainable': True, 'pooling': 'gap'},
}

for name, config in scenarios.items():
    print(f"\n===== 시작: {name} =====")
    
    # 모델 생성 및 컴파일
    model = build_model(trainable=config['trainable'], pooling_layer=config['pooling'])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # 학습 시간 측정 시작
    start_time = time.time()
    
    # 모델 학습
    model.fit(x_train_resized, y_train,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            validation_split=0.2,
            verbose=1) # 학습 과정을 보려면 1로, 숨기려면 0으로 설정
    
    # 학습 시간 측정 종료
    end_time = time.time()
    training_time = end_time - start_time
    
    # 모델 평가
    loss, accuracy = model.evaluate(x_test_resized, y_test, verbose=0)
    
    # 결과 저장
    results[name] = {
        'loss': loss,
        'accuracy': accuracy,
        'training_time': training_time
    }
    
    print(f"===== 종료: {name} =====")
    print(f"테스트 정확도: {accuracy:.4f}")
    print(f"소요 시간: {training_time:.2f} 초")


# --- 4. 결과 종합 비교 ---
print("\n\n" + "="*50)
print(" VGG16 성능 비교 최종 결과".center(50))
print("="*50)
print(f"{'시나리오':<30} | {'정확도':<10} | {'소요 시간(초)':<15}")
print("-"*50)

for name, result in results.items():
    print(f"{name:<30} | {result['accuracy']:.4f}{'':<5} | {result['training_time']:.2f}")

print("="*50)

# 사용자의 이전 결과와 비교하라는 안내 메시지
print("\n📢 위 결과를 '이전에 본인이 기록한 최상의 결과'와 직접 비교해보세요.")
