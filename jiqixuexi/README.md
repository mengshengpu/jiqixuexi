# 基于 YOLO 的自习室座位状态识别

使用 GitHub 开源项目 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) 的预训练模型，对自习室画面中的座位进行三状态识别：**空座 / 有人 / 物品占座**，并自动统计实时空位数量。

## 功能

- 调用 YOLOv8 检测 `person`、`book`、`laptop`、`backpack` 等 COCO 类别
- 支持**网格座位**与**多边形 ROI**两种座位区域配置方式
- 将检测结果映射到具体座位，判定三种状态并计数
- 提供 Streamlit 网页演示与命令行入口
- 预留训练脚本，便于后续接入自有数据集做增强与适配

## 目录结构

```text
config/seats.yaml      # 模型与座位区域配置
src/seat_monitor.py    # 检测、ROI 映射、状态判定、可视化核心逻辑
app.py                 # Streamlit 网页演示
cli.py                 # 命令行入口，支持图片/视频/摄像头
train.py               # 可选：基于自有数据集微调模型
requirements.txt       # 依赖
```

## 快速开始

```bash
# 1. 创建并激活虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行网页演示
streamlit run app.py

# 或运行命令行（处理一张图片）
python cli.py --source image --path your_photo.jpg --output result.jpg --show
```

首次运行时 `yolov8n.pt` 会自动从 Ultralytics 的 GitHub Release 下载并缓存到本地；也可手动下载后放在项目根目录。

## 座位配置

编辑 `config/seats.yaml`：

- `model.weights`：模型权重，默认 `yolov8n.pt`（nano 版，CPU 可运行）
- `model.conf`：置信度阈值，调低可提高召回、但误检会增加
- `seats.mode`：`grid` 适合规则排列的座位；`polygon` 适合异形区域
- `seats.grid.rows / cols`：按行列自动划分座位
- `seats.polygon`：自定义多边形顶点，坐标为归一化值

## 状态判定规则

1. 若座位 ROI 内检测到 `person`，判定为 **有人（PERSON）**，优先级最高
2. 否则若 ROI 内检测到书本、笔记本、背包、水杯等物品，判定为 **物品占座（OBJECT）**
3. 否则判定为 **空座（EMPTY）**

## 与课程创新点的对应

| 创新点 | 当前实现 |
| --- | --- |
| 细分空位 / 有人 / 物品占座三类状态 | 已实现，见 `src/seat_monitor.py` |
| 复杂干扰场景下的数据增强与模型适配 | 预留 `train.py`，接入自有数据集后可启用 Ultralytics 内置增强 |
| 座位 ROI 映射与自动统计 | 已实现，支持网格与多边形两种 ROI |

## 后续扩展

- 提供标注好的自习室数据集后，运行 `train.py` 微调模型
- 接入摄像头视频流与后端服务，实现桌面端大屏展示
- 增加空位变化提醒与历史统计图表
