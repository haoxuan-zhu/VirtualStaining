# VirtualStaining

作者 **朱昊轩（Haoxuan Zhu）** · Tensor Nexus · 2026 AIC 虚拟染色半决赛

输入一张 256 × 256 的 DAPI 荧光图像，模型根据器官生成对应的免疫组化标记图像。结肠和胃预测 CD68，肝脏预测 CD45RO。三个器官共用一个 ConvNeXt V2-Tiny 编码器和恢复解码器，每次推理生成一张 PNG。

半决赛提交 **015** 使用第 **52** 轮的指数移动平均权重（EMA），平台记录分数为 **73.9169**。开发阶段采用 8,180 对训练样本和 2,176 对验证样本。最终训练合并这两个子集，共 10,356 对，按 192 轮的余弦学习率计划运行 68 轮。

## 安装与检查

原实验使用 Linux x86_64、Python 3.11.13、PyTorch 2.8.0、CUDA 12.8 和单张 RTX 5090。训练使用 torch.compile，需要 C/C++ 编译器及 Python 开发头文件。

~~~bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python run.py check
~~~


aic_staining 的训练源码位于 [training/src](training/src)，最终导出使用的推理源码位于 [inference/src](inference/src)。检查命令校验仓库文件、推理方案和 2,186 个测试输入的清单。

## 训练

通过赛事授权渠道取得半决赛数据，将数据根目录设为 work/data，保留 colon、liver 和 stomach 的目录结构。已持有原交付数据归档的读者也可将其放到 data/official-semifinal.tar.gz 后运行以下命令。数据划分见 [数据说明](data/README.md)。

~~~bash
python run.py prepare-data --output work/data
~~~

下载 Meta 的公开初始化权重后运行最终训练配置。从断点恢复时，同一训练命令追加 --resume。

~~~bash
mkdir -p training/outputs/pretrained
curl -fL https://dl.fbaipublicfiles.com/convnext/convnextv2/im22k/convnextv2_tiny_22k_224_ema.pt -o training/outputs/pretrained/convnextv2_tiny_22k_224_ema.pt
python run.py train --data-root work/data --run-dir work/full-training --device cuda:0
~~~

训练保留第 52 轮的 EMA 权重和断点恢复状态。开发与最终训练的配置见 [training/configs/semifinal](training/configs/semifinal)。

## 复核提交 015

按原提交方案推理时，将原始第 52 轮权重放到 weights/model.pt。入口检查权重的 SHA-256，按原始分辨率、batch 1 和种子 2026 推理。verify 可独立检查已有预测包的成员、尺寸与编码。

~~~bash
python run.py predict --data-root work/data --run-dir work/predictions --output work/015.zip --device cuda:0
python run.py verify --package work/015.zip
~~~

公开仓库提供源码、配置、清单和测试。原始赛事图像、提交权重和预测包由持有者在本地提供。原提交权重与各项外部资源的哈希见 [assets.json](assets.json)。

## 许可

原创源码采用 [MIT License](LICENSE)。ConvNeXt V2 的代码归属及公开预训练权重的 CC BY-NC 4.0 条款见 [上游许可](licenses/convnext-v2-LICENSE.txt)。NAFNet 衍生模块保留原作者的 MIT 声明。
