"""
中国象棋识别 - 本地 Gradio 应用
基于 Hugging Face Space: yolo12138/Chinese_Chess_Recognition
"""

import gradio as gr
import os
import base64
from pathlib import Path
from core.chessboard_detector import ChessboardDetector

# 初始化检测器 (模型路径)
detector = ChessboardDetector(
    pose_model_path="onnx/pose/4_v6-0301.onnx",
    full_classifier_model_path="onnx/layout_recognition/nano_v3-0319.onnx"
)

# 类别映射
dict_cate_names = {
    '.': '.', 'x': 'x',
    '红帅': 'K', '红士': 'A', '红相': 'B', '红马': 'N', '红车': 'R', '红炮': 'C', '红兵': 'P',
    '黑将': 'k', '黑仕': 'a', '黑象': 'b', '黑傌': 'n', '黑車': 'r', '黑砲': 'c', '黑卒': 'p',
}

dict_cate_images = {
    'K': 'red_K.png', 'A': 'red_A.png', 'B': 'red_B.png', 'N': 'red_N.png',
    'R': 'red_R.png', 'C': 'red_C.png', 'P': 'red_P.png',
    'k': 'black_k.png', 'a': 'black_a.png', 'b': 'black_b.png', 'n': 'black_n.png',
    'r': 'black_r.png', 'c': 'black_c.png', 'p': 'black_p.png',
}

dict_cate_names_reverse = {v: k for k, v in dict_cate_names.items()}

image_base64_cache = {}

def get_image_base64(img_path):
    if img_path in image_base64_cache:
        return image_base64_cache[img_path]
    try:
        img_full_path = Path("resources") / img_path
        if not img_full_path.exists():
            return ""
        with open(img_full_path, "rb") as img_file:
            encoded = base64.b64encode(img_file.read()).decode('utf-8')
            data_url = f"data:image/png;base64,{encoded}"
            image_base64_cache[img_path] = data_url
            return data_url
    except Exception as e:
        print(f"Error loading image {img_path}: {e}")
        return ""


def build_examples():
    examples = []
    if os.path.exists("examples"):
        for file in sorted(os.listdir("examples")):
            if file.endswith(".jpg") or file.endswith(".png"):
                examples.append([os.path.join("examples", file)])
    return examples


def gen_table_html(annotation_arr_10_9):
    html = "<table border='1' style='margin: auto;'>"
    for row in annotation_arr_10_9:
        html += "<tr>"
        for cell in row:
            if cell == '.':
                html += "<td style='width: 60px; height: 60px; text-align: center;'></td>"
            elif cell == 'x':
                html += "<td style='width: 60px; height: 60px; text-align: center;'>x</td>"
            else:
                img_file = dict_cate_images.get(cell, '')
                img_data_base64 = get_image_base64(img_file)
                html += f"<td style='width: 60px; height: 60px; text-align: center; padding: 0;'><img src='{img_data_base64}' width='58' height='58'></td>"
        html += "</tr>"
    html += "</table>"
    return html


def detect_chessboard(image):
    if image is None:
        return None, None, None, None, None

    try:
        original_image_with_keypoints, transformed_image, cells_labels_str, scores, time_info = \
            detector.pred_detect_board_and_classifier(image)

        annotation_10_rows = [item for item in cells_labels_str.split("\n")]
        annotation_arr_10_9_short = [list(item) for item in annotation_10_rows]
        annotation_arr_10_9 = [[dict_cate_names_reverse[item] for item in row] for row in annotation_arr_10_9_short]

    except Exception as e:
        gr.Warning(f"检测失败: {e}")
        return None, None, None, None, None

    table_html = gen_table_html(annotation_arr_10_9_short)
    return original_image_with_keypoints, transformed_image, annotation_arr_10_9, table_html, time_info


full_examples = build_examples()

with gr.Blocks() as demo:
    gr.Markdown("""
    ## 🏆 中国象棋棋盘识别

    **功能**: 上传棋盘图片，自动检测棋盘位置、识别棋子布局

    **步骤**:
    1. 关键点检测 → 找到棋盘四个角
    2. 透视变换 → 拉伸棋盘为俯视图
    3. 多区域分类 → 识别每个位置的棋子

    **符号说明**:
    - `x` = 有遮挡位置
    - `.` = 空交叉点
    - 红方: 帅(K) 士(A) 相(B) 马(N) 车(R) 炮(C) 兵(P)
    - 黑方: 将(k) 仕(a) 象(b) 傌(n) 車(r) 砲(c) 卒(p)
    """)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="上传棋盘图片", type="numpy", elem_classes="image")

        with gr.Column():
            original_image_with_keypoints = gr.Image(
                label="step1: 原图 + 关键点", interactive=False, visible=True, elem_classes="image")

    with gr.Row():
        with gr.Column():
            transformed_image = gr.Image(
                label="step2: 拉伸棋盘 (俯视图)", interactive=False, visible=True, elem_classes="image")

        with gr.Column():
            use_time = gr.Textbox(label="用时", interactive=False, visible=True)

            with gr.Accordion("文字识别结果", open=False):
                layout_pred_info = gr.Dataframe(
                    label="棋子识别 (10行×9列)", interactive=False, visible=True)

            with gr.Accordion("棋子可视化", open=True):
                table_html = gr.HTML("<table></table>")

    with gr.Row():
        with gr.Column():
            if full_examples:
                gr.Examples(full_examples[:10], inputs=[image_input], label="示例图片", examples_per_page=10)

    image_input.change(
        fn=detect_chessboard,
        inputs=[image_input],
        outputs=[original_image_with_keypoints, transformed_image, layout_pred_info, table_html, use_time]
    )

if __name__ == "__main__":
    demo.launch(
        server_port=7860,
        server_name="127.0.0.1",
        css="""
        .image img { max-height: 512px; }
        """
    )
