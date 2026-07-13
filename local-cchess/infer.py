"""
命令行推理脚本 - 对单张图片进行棋盘识别

用法:
    uv run python infer.py 图片路径
    uv run python infer.py 图片路径 --out-dir output/
"""
import sys
import os
import argparse
import cv2
from core.chessboard_detector import ChessboardDetector


def format_fen(cells_labels):
    """将识别结果转换为 FEN 格式"""
    return "\n".join(cells_labels.split("\n"))


PIECE_NAMES = {
    'K': '红帅', 'A': '红士', 'B': '红相', 'N': '红马',
    'R': '红车', 'C': '红炮', 'P': '红兵',
    'k': '黑将', 'a': '黑仕', 'b': '黑象', 'n': '黑傌',
    'r': '黑車', 'c': '黑砲', 'p': '黑卒',
    '.': '空位', 'x': '遮挡',
}


def main():
    parser = argparse.ArgumentParser(description="中国象棋棋盘识别 - CLI")
    parser.add_argument("image", help="输入图片路径")
    parser.add_argument("--out-dir", default=None, help="输出目录 (保存结果图片)")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"错误: 图片不存在 - {args.image}")
        sys.exit(1)

    # 初始化检测器
    print("加载模型中...")
    detector = ChessboardDetector(
        pose_model_path="onnx/pose/4_v6-0301.onnx",
        full_classifier_model_path="onnx/layout_recognition/nano_v3-0319.onnx"
    )

    # 读取图片
    img = cv2.imread(args.image)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    print(f"推理中... ({args.image})")
    original_with_kpt, transformed, cells_labels, scores, time_info = \
        detector.pred_detect_board_and_classifier(img_rgb)

    if cells_labels is None:
        print("检测失败，请确保图片中有完整的棋盘")
        sys.exit(1)

    print(f"\n{'='*50}")
    print(f"  棋局识别结果 (10行 × 9列)")
    print(f"{'='*50}")

    layout = cells_labels.split("\n")
    header = "  " + " ".join([chr(ord('a')+c) for c in range(9)])
    print(f"\n{header}")
    print(f"  {'-'*17}")
    for i, row in enumerate(layout):
        row_display = " ".join(row)
        label = PIECE_NAMES.get(row[0], '?')
        print(f"{9-i} {row_display}")
    print(f"  {'-'*17}")
    print(f"  {header}")

    print(f"\n{'='*50}")
    print(f"  FEN 表示:")
    print(f"  {format_fen(cells_labels)}")
    print(f"  {time_info}")
    print(f"{'='*50}")

    # 输出详细置信度 (10行 x 9列)
    if scores:
        print(f"\n各位置置信度 (低于0.5用红色标记):")
        for i in range(10):
            row_scores = scores[i*9:(i+1)*9]
            row_str = ""
            for s in row_scores:
                if s >= 0.5:
                    row_str += f" {s:.2f}"
                else:
                    row_str += f" \033[31m{s:.2f}\033[0m"
            print(f"  {9-i}:{row_str}")

    # 保存结果
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        basename = os.path.splitext(os.path.basename(args.image))[0]
        if original_with_kpt is not None:
            out_kpt = cv2.cvtColor(original_with_kpt, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(args.out_dir, f"{basename}_keypoints.png"), out_kpt)
            print(f"\n关键点结果保存: {args.out_dir}/{basename}_keypoints.png")
        if transformed is not None:
            out_trans = cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(args.out_dir, f"{basename}_warped.png"), out_trans)
            print(f"拉伸棋盘保存: {args.out_dir}/{basename}_warped.png")


if __name__ == "__main__":
    main()
