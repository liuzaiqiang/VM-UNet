# 数据适配
Synapse 保持既有 18/12 病例、公共 train_npz/test_vol_h5/list 和器官标签，不改动。
ISIC17/18 恢复原作者 README 约7:3 的预划分：下载 https://pan.baidu.com/s/1Y0YupaH21yDN5uldl7IcZA?pwd=dybm ，原样解压到公共 data/isic/vmunet/ISIC2017 或 ISIC2018，或通过 ISIC_ROOT 显式指定。每个根目录仅需 train/images、train/masks、val/images、val/masks；不读取独立 test、不接受 EMCAD 三划分，不重新随机划分。val 与最终 test 共用同一数据对象和 loader。保留图片/掩膜 ID 配对、训练验证 ID 去重、内容 SHA256、配置及实际样本数记录。原数据包尚未取得，无法验证具体样本身份与数量；仅有约7:3不能证明划分一致。旧三划分权重需使用旧提交评测，不能无提示切换。
