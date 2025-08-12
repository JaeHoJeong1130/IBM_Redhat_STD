from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications import ResNet101
from tensorflow.keras.applications import InceptionV3, InceptionResNetV2
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications import NASNetMobile
from tensorflow.keras.applications import EfficientNetB0

################### GAP 쓰기, 기존꺼 최고 꺼랑 성능 비교 #############################

model_list = [
    VGG16(inlude_top=False, input_shape=(32, 32, 3)),
    Xception(inlude_top=False, input_shape=(32, 32, 3)),
    ResNet50(inlude_top=False, input_shape=(32, 32, 3)),
    ResNet101(inlude_top=False, input_shape=(32, 32, 3)),
    InceptionV3(inlude_top=False, input_shape=(32, 32, 3)),
    InceptionResNetV2(inlude_top=False, input_shape=(32, 32, 3)),
    DenseNet121(inlude_top=False, input_shape=(32, 32, 3)),
    MobileNetV2(inlude_top=False, input_shape=(32, 32, 3)),
    NASNetMobile(inlude_top=False, input_shape=(32, 32, 3)),
    EfficientNetB0(inlude_top=False, input_shape=(32, 32, 3))
]
