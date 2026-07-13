import onnxruntime
import numpy as np
import cv2
from typing import Tuple, List, Union
from .base_onnx import BaseONNX


def center_crop(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    h, w, _ = image.shape
    target_w, target_h = target_size
    center_x, center_y = w // 2, h // 2
    start_x = int(center_x - target_w // 2)
    start_y = int(center_y - target_h // 2)
    return image[start_y:start_y + target_h, start_x:start_x + target_w]


dict_cate_names = {
    'point': '.', 'other': 'x',
    'red_king': 'K', 'red_advisor': 'A', 'red_bishop': 'B',
    'red_knight': 'N', 'red_rook': 'R', 'red_cannon': 'C', 'red_pawn': 'P',
    'black_king': 'k', 'black_advisor': 'a', 'black_bishop': 'b',
    'black_knight': 'n', 'black_rook': 'r', 'black_cannon': 'c', 'black_pawn': 'p',
}


class FULL_CLASSIFIER_ONNX(BaseONNX):

    label_2_short = dict_cate_names
    classes_labels = list(dict_cate_names.keys())

    def __init__(self, model_path, input_size=(280, 315), crop_size=(400, 450)):
        super().__init__(model_path, input_size)
        self.crop_size = crop_size

    def preprocess_image(self, img_bgr, is_rgb=True):
        if not is_rgb:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = img_bgr

        if img_rgb.shape[:2] != self.crop_size:
            img_rgb = center_crop(img_rgb, self.crop_size)

        img_rgb = cv2.resize(img_rgb, self.input_size)
        img = (img_rgb - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
        img = img.astype(np.float32)
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img

    def run_inference(self, image: np.ndarray) -> np.ndarray:
        outputs, = self.session.run(None, {self.input_name: image})
        return outputs

    def pred(self, image: Union[cv2.UMat, str], is_rgb: bool = True) -> Tuple[List[List[str]], List[List[str]], List[List[float]], str]:
        if isinstance(image, str):
            img_bgr = cv2.imread(image)
            is_rgb = False
        else:
            img_bgr = image.copy()

        image = self.preprocess_image(img_bgr, is_rgb)
        labels = self.run_inference(image)
        assert labels.shape[1:] == (90, 16)

        first_batch_labels = labels[0]
        label_indexes = np.argmax(first_batch_labels, axis=-1).tolist()
        label_names = [self.classes_labels[index] for index in label_indexes]
        label_short = [self.label_2_short[name] for name in label_names]
        confidence = first_batch_labels[np.arange(first_batch_labels.shape[0]), label_indexes]

        label_short_10x9 = [label_short[i*9:(i+1)*9] for i in range(10)]
        confidence_10x9 = [confidence[i*9:(i+1)*9] for i in range(10)]
        layout_str = "\n".join(["".join(row) for row in label_short_10x9])

        return label_names, label_short, confidence.tolist(), layout_str
