# 验收记录
CPU 合成测试：PyTorch 测试用等价逐步递推、timm DropPath 替代件（非生产依赖）。E0 随机种子控制、原始键/形状严格加载、逐元素输出相等；8组均 64² 单通道九类缩小模型前向、loss、反传、所有新增参数非零梯度、AdamW一步、落盘、严格重载、再推理。
```text
261229_3M_17_ahs_bcf_lcg E0 000 PASS 2.371087
261229_3M_17_ahs_bcf_lcg E1 100 PASS 2.361117
261229_3M_17_ahs_bcf_lcg E2 010 PASS 2.360967
261229_3M_17_ahs_bcf_lcg E3 001 PASS 2.361123
261229_3M_17_ahs_bcf_lcg E4 110 PASS 2.360967
261229_3M_17_ahs_bcf_lcg E5 101 PASS 2.361123
261229_3M_17_ahs_bcf_lcg E6 011 PASS 2.361324
261229_3M_17_ahs_bcf_lcg E7 111 PASS 2.361324
```
RGB 二分类 E7 224²、256² batch2、352²、224×256 通过。完整宽度 8组前向、E7 反向通过（64²）。合成编码预训练权重 117 键映射，配置解析/恢复/冲突检查覆盖四数据集 train/val/test，非真实数据训练。统一脚本 mock 队列、单训练及测试四数据集共12入口通过。Synapse 公共路径合成IO/绘图测试输出：`descriptors 4 4 resource and Top-N checks PASS`。真实 CUDA、真实预训练文件、真实数据训练/验证/测试、AMP、GPU资源长跑均未验证。

复验：`BASE_DIR=/锁定基线目录 python check_innovations.py`，`python check_synapse_io.py`；具备原生依赖后 `CUDA_VISIBLE_DEVICES=0 python check_innovations.py --cuda`。先 SMOKE_TEST=1 前台，正式数据运行后才进行长训。Synapse Dice 选择使用 test_vol，ISIC val 与测试共享；保留基线协议和原指标，论文必须说明选择偏差，不能当独立测试。
