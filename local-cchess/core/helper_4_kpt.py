import numpy as np
import cv2
from typing import Tuple

BONE_NAMES = ["A0", "A8", "J0", "J8"]


def check_keypoints(keypoints: np.ndarray):
    if keypoints.shape != (len(BONE_NAMES), 2):
        raise Exception(f"keypoints shape error: {keypoints.shape}")


def perspective_transform(image, src_points, keypoints, dst_size=(450, 500)):
    check_keypoints(keypoints)
    src = np.float32(src_points)
    padding = 50
    corner_points = np.float32([
        [padding, padding],
        [dst_size[0]-padding, padding],
        [padding, dst_size[1]-padding],
        [dst_size[0]-padding, dst_size[1]-padding],
    ])
    matrix = cv2.getPerspectiveTransform(src, corner_points)
    result = cv2.warpPerspective(image, matrix, dst_size)
    keypoints_reshaped = keypoints.reshape(-1, 1, 2).astype(np.float32)
    transformed_keypoints = cv2.perspectiveTransform(keypoints_reshaped, matrix)
    transformed_keypoints = transformed_keypoints.reshape(-1, 2)
    return result, transformed_keypoints, corner_points


def get_board_corner_points(keypoints: np.ndarray) -> np.ndarray:
    check_keypoints(keypoints)
    a0_index, a8_index = BONE_NAMES.index("A0"), BONE_NAMES.index("A8")
    j0_index, j8_index = BONE_NAMES.index("J0"), BONE_NAMES.index("J8")
    return np.array([
        keypoints[a0_index], keypoints[a8_index],
        keypoints[j0_index], keypoints[j8_index],
    ], dtype=np.float32)


def extract_chessboard(img, keypoints) -> Tuple:
    check_keypoints(keypoints)
    source_corner_points = get_board_corner_points(keypoints)
    transformed_image, transformed_keypoints, transformed_corner_points = \
        perspective_transform(img, source_corner_points, keypoints)
    return transformed_image, transformed_keypoints, transformed_corner_points
