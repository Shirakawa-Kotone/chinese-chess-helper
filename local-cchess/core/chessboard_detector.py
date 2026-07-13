import time
import numpy as np
import cv2
from typing import Tuple, Union
from .runonnx.rtmpose import RTMPOSE_ONNX
from .runonnx.full_classifier import FULL_CLASSIFIER_ONNX
from .helper_4_kpt import extract_chessboard


class ChessboardDetector:
    def __init__(self, pose_model_path: str, full_classifier_model_path: str = None):
        self.pose = RTMPOSE_ONNX(model_path=pose_model_path)
        self.full_classifier = FULL_CLASSIFIER_ONNX(model_path=full_classifier_model_path)

    def pred_keypoints(self, image_bgr: Union[np.ndarray, None] = None):
        height, width = image_bgr.shape[:2]
        bbox = [0, 0, width, height]
        keypoints, scores = self.pose.pred(image=image_bgr, bbox=bbox)
        return keypoints, scores

    def extract_chessboard_and_classifier_layout(self, image_rgb=None, keypoints=None):
        transformed_image, _transformed_keypoints, _corner_points = extract_chessboard(
            img=image_rgb, keypoints=keypoints)
        transformed_image_copy = transformed_image.copy()
        _, _, scores, pred_result = self.full_classifier.pred(transformed_image_copy, is_rgb=True)
        return transformed_image, pred_result, scores

    def pred_detect_board_and_classifier(self, image_rgb=None):
        if image_rgb is None:
            return None, None, [], [], ""

        image_rgb_for_extract = image_rgb.copy()
        image_rgb_for_draw = image_rgb.copy()
        start_time = time.time()

        try:
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            keypoints, scores = self.pred_keypoints(image_bgr)
            original_image_with_keypoints = self.pose.draw_pred(
                img=image_rgb_for_draw, keypoints=keypoints, scores=scores)
            transformed_image, cells_labels, scores = self.extract_chessboard_and_classifier_layout(
                image_rgb=image_rgb_for_extract, keypoints=keypoints)
        except Exception as e:
            print("检测棋盘失败", e)
            return None, None, None, None, ""

        use_time = time.time() - start_time
        time_info = f"推理用时: {use_time:.2f}s"
        return original_image_with_keypoints, transformed_image, cells_labels, scores, time_info
