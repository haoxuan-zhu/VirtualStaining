# 数据与划分

训练与推理使用赛事授权的图像。files.json 记录 22,898 张官方图像的相对路径、大小及 SHA-256。manifests/train.json 和 val.json 分别列出 8,180 与 2,176 对开发样本。full-training.json 包含合并后的 10,356 对，test.json 包含 2,186 张 DAPI 输入。

训练目标按器官固定为结肠 CD68、肝脏 CD45RO 和胃 CD68。清单中的路径以传给命令的 --data-root 为基准。
