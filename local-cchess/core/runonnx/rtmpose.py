import numpy as np
import cv2
from typing import Tuple, List, Union
from .base_onnx import BaseONNX


class RTMPOSE_ONNX(BaseONNX):

    bone_names = ["A0", "A8", "J0", "J8"]
    skeleton_links = ["A0-A8", "A8-J8", "J8-J0", "J0-A0"]

    def __init__(self, model_path, input_size=(256, 256), padding=1.25):
        super().__init__(model_path, input_size)
        self.padding = padding
        self.bone_colors = np.random.randint(0, 256, (len(self.bone_names), 3))

    def get_bbox_center_scale(self, bbox: List[int]):
        x1, y1, x2, y2 = bbox
        center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
        w, h = x2 - x1, y2 - y1
        scale = np.array([w, h]) * self.padding
        return center, scale

    @staticmethod
    def _rotate_point(pt: np.ndarray, angle_rad: float) -> np.ndarray:
        sn, cs = np.sin(angle_rad), np.cos(angle_rad)
        rot_mat = np.array([[cs, -sn], [sn, cs]])
        return rot_mat @ pt

    @staticmethod
    def _get_3rd_point(a: np.ndarray, b: np.ndarray):
        direction = a - b
        return b + np.r_[-direction[1], direction[0]]

    @staticmethod
    def get_warp_matrix(center, scale, rot, output_size, shift=(0., 0.), inv=False, fix_aspect_ratio=True):
        shift = np.array(shift)
        src_w, src_h = scale[:2]
        dst_w, dst_h = output_size[:2]
        rot_rad = np.deg2rad(rot)
        src_dir = RTMPOSE_ONNX._rotate_point(np.array([src_w * -0.5, 0.]), rot_rad)
        dst_dir = np.array([dst_w * -0.5, 0.])

        src = np.zeros((3, 2), dtype=np.float32)
        src[0, :] = center + scale * shift
        src[1, :] = center + src_dir + scale * shift
        dst = np.zeros((3, 2), dtype=np.float32)
        dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
        dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5]) + dst_dir

        if fix_aspect_ratio:
            src[2, :] = RTMPOSE_ONNX._get_3rd_point(src[0, :], src[1, :])
            dst[2, :] = RTMPOSE_ONNX._get_3rd_point(dst[0, :], dst[1, :])
        else:
            src_dir_2 = RTMPOSE_ONNX._rotate_point(np.array([0., src_h * -0.5]), rot_rad)
            dst_dir_2 = np.array([0., dst_h * -0.5])
            src[2, :] = center + src_dir_2 + scale * shift
            dst[2, :] = np.array([dst_w * 0.5, dst_h * 0.5]) + dst_dir_2

        if inv:
            warp_mat = cv2.getAffineTransform(np.float32(dst), np.float32(src))
        else:
            warp_mat = cv2.getAffineTransform(np.float32(src), np.float32(dst))
        return warp_mat

    def get_warp_size_with_input_size(self, bbox_center, bbox_scale, inv=False):
        w, h = self.input_size
        warp_size = self.input_size
        scale_w, scale_h = bbox_scale
        aspect_ratio = w / h
        if scale_w > scale_h * aspect_ratio:
            bbox_scale = [scale_w, scale_w / aspect_ratio]
        else:
            bbox_scale = [scale_h * aspect_ratio, scale_h]
        center = np.array(bbox_center, dtype=np.float32)
        scale = np.array(bbox_scale, dtype=np.float32)
        warp_mat = self.get_warp_matrix(center, scale, 0.0, output_size=warp_size, inv=inv)
        return warp_mat

    def topdown_affine(self, img, bbox_center, bbox_scale):
        warp_mat = self.get_warp_size_with_input_size(bbox_center, bbox_scale)
        dst_img = cv2.warpAffine(img, warp_mat, self.input_size, flags=cv2.INTER_LINEAR)
        return dst_img

    def get_simcc_maximum(self, simcc_x, simcc_y):
        x_indices = np.argmax(simcc_x[0], axis=1)
        y_indices = np.argmax(simcc_y[0], axis=1)
        input_w, input_h = self.input_size
        x_coords = x_indices / (input_w * 2)
        y_coords = y_indices / (input_h * 2)
        keypoints = np.stack([x_coords, y_coords], axis=1)
        scores = np.max(simcc_x[0], axis=1) * np.max(simcc_y[0], axis=1)
        return keypoints, scores

    def preprocess_image(self, img_bgr, bbox_center, bbox_scale):
        affine_img_bgr = self.topdown_affine(img_bgr, bbox_center, bbox_scale)
        affine_img_rgb = cv2.cvtColor(affine_img_bgr, cv2.COLOR_BGR2RGB)
        affine_img_rgb_norm = (affine_img_rgb - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
        img = affine_img_rgb_norm.astype(np.float32)
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img

    def run_inference(self, image: np.ndarray):
        outputs = self.session.run(None, {self.input_name: image})
        simcc_x, simcc_y = outputs
        return simcc_x, simcc_y

    def pred(self, image: Union[cv2.UMat, str], bbox: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        if isinstance(image, str):
            img_bgr = cv2.imread(image)
        else:
            img_bgr = image.copy()
        bbox_center, bbox_scale = self.get_bbox_center_scale(bbox)
        image = self.preprocess_image(img_bgr, bbox_center, bbox_scale)
        simcc_x, simcc_y = self.run_inference(image)
        keypoints, scores = self.get_simcc_maximum(simcc_x, simcc_y)
        keypoints = self.transform_keypoints_to_original(keypoints, bbox_center, bbox_scale, self.input_size)
        return keypoints, scores

    def transform_keypoints_to_original(self, keypoints, center, scale, output_size):
        target_coords = keypoints.copy()
        target_coords[:, 0] = target_coords[:, 0] * output_size[0]
        target_coords[:, 1] = target_coords[:, 1] * output_size[1]
        warp_mat = self.get_warp_size_with_input_size(center, scale, inv=True)
        ones = np.ones((len(target_coords), 1))
        target_coords_homogeneous = np.hstack([target_coords, ones])
        original_keypoints = target_coords_homogeneous @ warp_mat.T
        return original_keypoints

    def draw_pred(self, img, keypoints, scores, score_threshold=0.6):
        colors = self.bone_colors
        for i, (point, score) in enumerate(zip(keypoints, scores)):
            x, y = map(int, point)
            color = colors[i]
            cv2.circle(img, (x, y), 5, (int(color[0]), int(color[1]), int(color[2])), -1)
            if score < score_threshold:
                text = f"{self.bone_names[i]}: {score:.2f}"
            else:
                text = f"{self.bone_names[i]}"
            cv2.putText(img, text, (x+5, y+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (int(color[0]), int(color[1]), int(color[2])), 2)
        for link in self.skeleton_links:
            start_bone, end_bone = link.split("-")
            start_index = self.bone_names.index(start_bone)
            end_index = self.bone_names.index(end_bone)
            start_keypoint = keypoints[start_index]
            end_keypoint = keypoints[end_index]
            link_color = colors[start_index]
            if scores[start_index] > score_threshold and scores[end_index] > score_threshold:
                start_point = tuple(map(int, start_keypoint))
                end_point = tuple(map(int, end_keypoint))
                cv2.line(img, start_point, end_point,
                         (int(link_color[0]), int(link_color[1]), int(link_color[2])), thickness=2)
        return img
