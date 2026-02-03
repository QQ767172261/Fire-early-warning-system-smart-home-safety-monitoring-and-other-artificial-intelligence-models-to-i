火灾预警系统、智能家居安全监控等 识别室内场景中的火灾与烟雾的人工智能模型 yolov8模型训练室内火灾烟雾检测数据集
@[toc]

数据集描述：
**室内场景火灾、烟雾检测数据集**

![【室内场景火灾烟雾检测（火灾、烟雾）】数据集共6500张](https://i-blog.csdnimg.cn/direct/94ca76c25bf1461b83333d98899f47ae.png)




### 室内场景火灾烟雾检测数据集

| 项目 | 内容 |
|------|------|
| **数据集名称** | 室内场景火灾烟雾检测数据集 |
| **总图像数量** | 6,500 张 |
| **训练集（Train）** | 3,900 张 |
| **验证集（Val）** | 1,300 张 |
| **测试集（Test）** | 1,300 张 |
| **总类别数** | 2 类 |
| **图像分辨率** | - （未提供具体分辨率信息） |

### 各类别详细信息

| 类别 | 图片数量 | 标注框数量 |
|------|----------|------------|
| fire（火灾） | 4,509 张 | 4,838 个标注框 |
| smoke（烟雾） | 2,909 张 | 3,140 个标注框 |

### 数据集划分详情表

| 数据集类型 | 图片数量 | 描述 |
|------------|----------|------|
| **总图像数** | 6,500 张 | 包含多种室内火灾及烟雾场景图片 |
| **训练集（Train）** | 3,900 张 | 主要用于模型训练 |
| **验证集（Val）** | 1,300 张 | 用于模型超参数调整及防止过拟合 |
| **测试集（Test）** | 1,300 张 | 用于评估模型性能 |

为了使用YOLOv8训练你的火灾烟雾检测数据集，你需要完成以下步骤：安装CUDA驱动、创建Python虚拟环境、安装必要的依赖项以及准备和处理数据集。以下是详细的步骤说明：

### 1. 安装CUDA驱动

首先确保你已经安装了适合你GPU型号的CUDA驱动。你可以从[NVIDIA官方网站](https://developer.nvidia.com/cuda-downloads)下载并安装最新的稳定版本。

### 2. 创建Anaconda虚拟环境

![接下来，我们](https://i-blog.csdnimg.cn/direct/0150976815e5451fb3beec0f2ee7deb8.png)
将创建一个新的Anaconda虚拟环境，并在其中安装所有必要的库。

```bash
# 创建新的Anaconda虚拟环境（例如名为yolov8-env）
conda create -n yolov8-env python=3.8

# 激活新创建的环境
conda activate yolov8-env
```

### 3. 安装必要的依赖项

在激活的环境中，安装所需的库，包括PyTorch和其他依赖项。

```bash
# 安装PyTorch（根据你的CUDA版本选择合适的命令）
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113

# 安装Ultralytics YOLOv8
pip install ultralytics

# 安装OpenCV
pip install opencv-python-headless
```

### 4. 准备数据集

确保你的数据集被正确地组织，并且符合YOLO格式要求。通常，这涉及到将图像文件和对应的标注文件整理到相应的目录结构中。

- 数据集应包含`train`, `val`, 和 `test`三个文件夹。
- 在每个文件夹下，分别有`images`和`labels`子文件夹，用于存放图片和标签文件。
- 标签文件应为`.txt`格式，每行代表一个对象，内容包括类别索引和边界框信息。

### 5. 调用预训练模型进行训练

下面是一个简单的脚本示例，展示如何加载预训练的YOLOv8模型并开始训练过程。

```python
from ultralytics import YOLO

# 加载预训练的YOLOv8模型
model = YOLO('yolov8n.yaml')  # 可以指定更大型号如'yolov8s', 'yolov8m'等

# 开始训练
results = model.train(data='path/to/your/dataset.yaml', epochs=100, imgsz=640)
```

请确保你有一个配置文件（如`dataset.yaml`），该文件定义了数据集的位置和类别信息。

### 6. 推理代码

使用训练好的模型进行推理的简单示例：

```python
# 加载训练好的模型
model = YOLO('runs/train/exp/weights/best.pt')

# 执行推理
results = model('path/to/test/image.jpg')
```

### 7. 评估代码

要评估模型性能，可以使用以下方法：

```python
# 加载模型
model = YOLO('runs/train/exp/weights/best.pt')

# 评估模型
metrics = model.val()
print(metrics.box.map)  # 打印mAP值
```

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f16e0804a5c643098ae51d29b99557ef.png)
使用YOLOv8进行火灾烟雾检测的基本流程。请根据自己的具体需求调整参数设置，比如训练的epoch数、学习率、批量大小等。同时，记得根据实际情况调整路径和文件名。
