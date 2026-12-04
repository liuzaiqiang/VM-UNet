# 2026-12-04 阶段变更
新增 research_run.py、research_paths.py、research_topn.py、六个数据集启动脚本、共用入口、队列、安装脚本及榜单单元测试；修复 H5/NPZ 文件显式关闭；调整原配置数据/权重默认路径；保留原模型。ISIC 分割协议改变，指标不能直接与原论文比较；Synapse 增加可选监控排名。未做真实训练测试。

## last.pth 最后一轮保存修正
将 last.pth 保存移出 epoch 循环，放在正常完成所有训练轮次后、加载 best.pth 之前。SAVE_LAST=0 完全不生成，1 仅写一次；三个训练启动脚本显式设置并支持外部覆盖，共用启动器校验 0/1。保持 best.pth、TopN、网络和训练超参数不变。未进行 GPU 实机验证。
