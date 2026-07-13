# 中国象棋 AI 对弈助手 · Chinese Chess AI Assistant

> 基于计算机视觉的中国象棋局面识别与 AI 分析工具。支持 Android 端全离线识别 + 引擎分析，以及纯 Python 桌面端识别。

---

## 模块一览

| 模块 | 功能 | 技术栈 |
|------|------|--------|
| `android/` | **Android 原生 App** — 摄像头拍摄棋盘，ONNX 深度学习识别局面，本地 Pikafish 引擎分析，显示最佳走法 | Kotlin, CameraX, OpenCV, ONNX Runtime, Pikafish |
| `local-cchess/` | **纯 Python 本地识别** — 加载图片/视频识别棋盘，Gradio Web 界面，支持 PC 摄像头 | Python, ONNX, OpenCV, Gradio |
| `models/` | ONNX 深度学习模型 — 关节点检测 + 棋子分类 | ONNX Runtime |

---

## 快速开始

### Android 端（全离线模式 — 推荐）

无需 PC 配合，Android 设备独立运行识别与分析：

#### 环境准备

```bash
# 1. 安装 OpenCV Android SDK
#     下载: https://github.com/opencv/opencv/releases/download/4.9.0/opencv-4.9.0-android-sdk.zip
#     解压到项目目录，保持 OpenCV-android-sdk/sdk/build.gradle 结构

# 2. 配置签名（仅 release 需要，debug 可跳过）
cp .env.example .env
# 编辑 .env，填入自己的 keystore 密码
```

#### 构建运行

```bash
# debug 构建（不需要 .env / keystore）
cd android
./gradlew assembleDebug

# release 构建（需先配置 .env）
export KEYSTORE_PASS=<密码>
export KEY_PASS=<密码>
./gradlew assembleRelease
```

或用 **Android Studio Hedgehog+** 打开 `android/` 目录，Gradle 同步后直接运行。Android Studio 会自动识别 OpenCV SDK 模块。

App 内置：
- ONNX 模型文件（`assets/models/`）用于板上翻棋识别
- Pikafish 引擎（`assets/engine/`）用于本地 AI 分析

采用**分阶段加载**策略：识别阶段仅加载 ONNX 模型 → 释放后进入分析阶段再加载 Pikafish 引擎，避免两者同时占用内存。

### 纯 Python 桌面端识别

```bash
cd local-cchess
pip install -r requirements.txt

# 启动 Gradio Web 界面
python app.py
```

打开浏览器访问 `http://localhost:7860`，可上传图片或使用摄像头识别棋盘。

---

## 使用流程

```
1. 打开 App → 进入拍照界面
2. 将棋盘放入摄像头视野 → 拍照识别
3. 校对界面检查/修正棋子识别结果
4. 确认 → 自动调用本地引擎分析局面
5. 显示最佳走法箭头动画
6. 点击"重新识别"进行下一轮
```

---

## 技术说明

### 图像识别流程（深度学习 — 主力方案）

两步式 ONNX 推理：

1. **关节点检测** — RTMPose 模型检测棋盘四个角点 (A0, A8, J0, J8)
2. **透视变换** → 得到 450×500 俯视图
3. **棋子分类** — Swin Transformer 分类模型 → 90 个交叉点 × 16 类棋子 logits → 输出 FEN 字符串

### 图像识别流程（OpenCV 传统方法 — 辅助方案）

1. **棋盘定位**：Canny 边缘检测 + 最大四边形轮廓 → 透视变换
2. **网格检测**：霍夫变换检测横竖线 → 计算 9×10 交叉点
3. **棋子检测**：HSV 颜色分割 → 红/黑检测
4. **文字识别**：模板匹配 / Hu 矩匹配

### 引擎分析

Android 端使用内置的 **Pikafish** 引擎分析局面，通过 UCI 协议通信。

### 走法格式

UCI 格式：`<起点><终点>`，如 `h2e2` = 第6列第2行 → 第4列第2行。

---

## 项目结构

```
chess/
├── android/                          # Android 原生应用
│   ├── app/src/main/
│   │   ├── java/com/chess/assistant/
│   │   │   ├── MainActivity.kt         # 启动页
│   │   │   ├── CameraActivity.kt       # 摄像头预览 + 识别
│   │   │   ├── CorrectionActivity.kt   # 校对界面
│   │   │   ├── ResultActivity.kt       # 结果展示
│   │   │   ├── OfflineEngineManager.kt # 离线引擎调度（分阶段加载）
│   │   │   ├── engine/
│   │   │   │   └── LocalPikafishEngine.kt  # Pikafish UCI 引擎封装
│   │   │   ├── model/                    # 数据模型
│   │   │   ├── recognition/              # 图像识别
│   │   │   │   ├── OnnxRecognizer.kt     # ONNX 识别（RTMPose + Swin）
│   │   │   │   ├── BoardRecognizer.kt    # OpenCV 传统识别
│   │   │   │   └── PieceClassifier.kt    # 棋子分类
│   │   │   ├── network/                 # WebSocket 通信（备用）
│   │   │   └── ui/                      # UI 组件
│   │   ├── assets/engine/               # Pikafish 引擎 + NNUE
│   │   ├── assets/models/               # ONNX 模型文件
│   │   └── res/                         # 布局 / 资源 / 图标
│   ├── build.gradle.kts
│   └── settings.gradle.kts
│
├── local-cchess/                     # 纯 Python 本地识别（桌面端）
│   ├── app.py                        # Gradio Web 界面入口
│   ├── infer.py                      # 推理脚本
│   ├── core/                         # 识别核心
│   │   ├── chessboard_detector.py
│   │   ├── helper_4_kpt.py
│   │   └── runonnx/                 # ONNX 模型推理封装
│   ├── onnx/                         # ONNX 模型文件
│   │   ├── pose/                     # 关节点检测模型
│   │   └── layout_recognition/      # 版面分类模型
│   ├── resources/                    # 棋子模板图片
│   └── examples/                     # 示例图片
│
├── models/                           # ONNX 模型（共享）
│   ├── 4_v6-0301.onnx               # 关节点检测
│   └── nano_v3-0319.onnx            # 版面分类
│
└── README.md
```

---

## 依赖说明

### Android 端

- Android SDK 26+
- JDK 17
- OpenCV Android SDK 4.8+（[下载](https://opencv.org/releases/)）
- 其余依赖由 Gradle 自动管理

### Python 端

- Python 3.8+
- opencv-python, onnxruntime, numpy, gradio

---

## 常见问题

**OpenCV 初始化失败** → 检查 OpenCV Android SDK 是否正确导入。

**识别准确率低** → 保证棋盘完整可见、光照充足均匀、棋盘大致方正。

**棋子识别不准确** → 首次在标准开局位置拍照一次并在校对界面手动修正，后续越用越准。

---

## 架构决策

| 模块 | 选型 | 理由 |
|------|------|------|
| 摄像头 | CameraX | Jetpack 官方，生命周期感知 |
| 图像识别 | ONNX (RTMPose + Swin) | 深度学习，对倾斜/遮挡鲁棒 |
| 传统识别 | OpenCV | 作为轻量备选方案 |
| 引擎通信 | UCI 协议 | 标准象棋引擎通信协议 |
| 桌面端 UI | Gradio | 快速搭建，摄像头与上传皆支持 |
| UI 语言 | Kotlin | 现代、简洁、空安全 |

---

## 致谢

- [**Pikafish**](https://github.com/official-pikafish/Pikafish) — 强大的中国象棋 UCI 引擎，提供本地 AI 分析能力
- [**chinese-chess-recognition**](https://github.com/TheOne1006/chinese-chess-recognition) — `local-cchess` 模块基于该项目开发的深度学习棋盘识别管线（RTMPose + Swin Transformer）
