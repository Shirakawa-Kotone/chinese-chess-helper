import onnxruntime
import numpy as np
import cv2
from abc import ABC, abstractmethod
from typing import Any, Tuple, Union, List


class BaseONNX(ABC):
    def __init__(self, model_path: str, input_size: Tuple[int, int]):
        """初始化ONNX模型基类

        Args:
            model_path (str): ONNX模型路径
            input_size (tuple): 模型输入尺寸 (width, height)
        """
        self.session = onnxruntime.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size

    @abstractmethod
    def preprocess_image(self, img_bgr: cv2.UMat, *args, **kwargs) -> np.ndarray:
        pass

    @abstractmethod
    def run_inference(self, image: np.ndarray) -> Any:
        pass

    @abstractmethod
    def pred(self, image: Union[cv2.UMat, str], *args, **kwargs) -> Any:
        pass
