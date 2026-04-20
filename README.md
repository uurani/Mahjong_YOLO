# Mahjong_YOLO

仅用于训练“麻将牌识别”模型，并导出 ONNX 供后端推理使用。

## 1. 环境要求

- Windows 10/11
- Python 3.10 或 3.11
- NVIDIA GPU + 已安装 CUDA 驱动

## 2. 安装步骤

在 **`Mahjong_YOLO` 项目根目录**（例如 `D:\Project\baseApp\Mahjong_YOLO`）下执行：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

GPU 检查：

```powershell
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

可视化面板（训练曲线）。**日志目录以本次训练实际输出为准**（见下方「训练输出目录」）：

```powershell
pip install tensorboard
yolo settings tensorboard=True
# 将 <run_name> 换成 runs\detect 下实际文件夹名，例如 mahjong_42cls_n 或 mahjong_42cls_n2
tensorboard --logdir runs\detect\<run_name> --port 6006
```

浏览器访问：`http://localhost:6006`

## 3. 类别定义（当前为 42 类）

你当前导入的是 Roboflow 数据集，类别来自 `dataset/data.yaml`（`nc: 42`）。
训练和体检请以 `dataset/data.yaml` 为准。

## 4. 数据目录规范（当前 Roboflow 结构）

`dataset/` 目录约定如下：

```text
dataset/
  train/
    images/
    labels/
  valid/
    images/
    labels/
  test/
    images/
    labels/
  data.yaml
```

标签格式（每行一个目标）：

```text
class_id x_center y_center width height
```

均为归一化坐标，范围 [0, 1]。

## 5. 训练前检查

你已经是标准的 Roboflow 切分数据（`train/valid/test`），一般**无需**再跑 `prepare_dataset` 切分。

在 **`Mahjong_YOLO` 根目录**执行标签体检（空标签 / 格式 / 类别分布）：

```powershell
python scripts/check_labels.py --data dataset/data.yaml --num-classes 42 --show-bad-samples 15
```

- 若 **`invalid_lines` 很高**（常见于误用**分割**标签当检测）：先转为检测框标签，再体检一次：

```powershell
python scripts/convert_seg_labels_to_det.py --dataset-root dataset
python scripts/check_labels.py --data dataset/data.yaml --num-classes 42 --show-bad-samples 15
```

最低建议数据量（起步）：

- 每类至少约 150–300 个实例（总实例量越大越稳）。
- 验证集与测试集尽量覆盖全部类别。

## 6. 训练与看指标（推荐顺序）

以下命令均在 **`Mahjong_YOLO` 根目录**、已激活 `.venv` 的前提下执行。

### 6.1 第一轮：YOLOv8n 快速跑通

```powershell
python scripts/train.py --data dataset/data.yaml --model yolov8n.pt --imgsz 960 --epochs 80 --batch 8 --workers 2 --device 0 --name mahjong_42cls_n
```

显存/内存不足时可用更稳参数：

```powershell
python scripts/train.py --data dataset/data.yaml --model yolov8n.pt --imgsz 640 --epochs 80 --batch 4 --workers 0 --device 0 --name mahjong_42cls_n_safe
```

### 6.2 训练输出目录（重要）

默认输出在：

```text
Mahjong_YOLO/runs/detect/<run_name>/
```

其中 `<run_name>` 为你传入的 `--name`。**若同一 `--name` 已存在**，Ultralytics 会自动顺延为 `mahjong_42cls_n2`、`mahjong_42cls_n3` 等，**请以终端里打印的 `save_dir` 或 `runs/detect` 下实际文件夹名为准**。

本仓库内相对路径示例：

- 指标曲线与表格：`runs/detect/<run_name>/results.csv`
- 最佳权重：`runs/detect/<run_name>/weights/best.pt`

### 6.3 训练结束后：最后一轮 + 全程最佳

将 `<run_name>` 换成你**实际**的训练目录名，例如 `mahjong_42cls_n` 或 `mahjong_42cls_n2`：

```powershell
python scripts/show_train_summary.py --results-csv runs/detect/<run_name>/results.csv
```

使用绝对路径时（把用户名与 run 名改成你的）：

```powershell
python scripts/show_train_summary.py --results-csv D:\Project\baseApp\Mahjong_YOLO\runs\detect\mahjong_42cls_n2\results.csv
```

### 6.4 训练中实时监控（可选，另开终端）

```powershell
python scripts/watch_train.py --results-csv runs/detect/<run_name>/results.csv --interval 5 --idle-timeout 180
```

### 6.5 第二轮：再提精度（YOLOv8s，可选）

第一轮满意后再跑，例如：

```powershell
python scripts/train.py --data dataset/data.yaml --model yolov8s.pt --imgsz 960 --epochs 150 --batch 8 --workers 2 --device 0 --name mahjong_42cls_s
```

仍可将 `show_train_summary.py` 的 `--results-csv` 指向 `runs/detect/mahjong_42cls_s/results.csv`（若重名同样可能带 `2` 后缀）。

训练期间终端会打印 **save_dir、results.csv、best.pt** 等路径；也可用 TensorBoard 指向 `runs/detect/<run_name>`。

## 7. 导出 ONNX

将 `--weights` 换成你**本次训练**的 `best.pt` 路径（与训练 `imgsz` 保持一致，便于和后端 `MAHJONG_OCR_IMGSZ` 对齐）：

```powershell
python scripts/export_onnx.py --weights runs/detect/mahjong_42cls_s/weights/best.pt --imgsz 960 --opset 12 --dynamic
```

示例：若最佳模型在 `runs/detect/mahjong_42cls_n2/weights/best.pt`，则：

```powershell
python scripts/export_onnx.py --weights runs/detect/mahjong_42cls_n2/weights/best.pt --imgsz 960 --opset 12 --dynamic
```

导出后产物：

- `artifacts/best.onnx`

同时复制类别文件用于后端：

```powershell
copy tools\label_classes.txt artifacts\classes.txt
```

## 8. ONNX 快速验证

```powershell
python scripts/predict_onnx_check.py --onnx artifacts/best.onnx --source dataset/test/images --imgsz 960 --conf 0.35 --iou 0.55 --device 0
```

可视化结果输出在：

`artifacts/onnx_check/pred/`

ONNX 验证会逐张打印检测数量，便于你快速判断是否“全空检”或“误检过多”。

