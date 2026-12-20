# 261220 VM-UNet 研究分支
安装依赖遵循根 README 与 sh/install_vmunet.sh；先在已激活原环境执行 python -m unittest discover -s tests -p test_research_261220.py -v。四组合真实 GPU smoke：
```bash
for a in 0 1; do
  for b in 0 1; do
    use_module1=$a use_module2=$b bash sh/smoke_all_datasets.sh || exit $?
  done
done
```
配置 CONDA_BASE、CUDA_VISIBLE_DEVICES、DATA_ROOT、ISIC17_ROOT、ISIC18_ROOT、PRETRAINED_WEIGHT。真实 smoke 会使用三个合法数据集的短跑，不是正式指标。
模块默认关闭；增益 0.1、窗口3、温度1 是新研究设计默认（非作者超参）。窗口支持3/5/7；强度(0,1]、温度[0.05,10]。原基线训练默认保留，作者 batch32 用显式覆盖。完整训练及测试参见 ablation_commands.md。日志 logs/，模型目录含设计ID与 baseline/module_a/module_b/module_ab，秒级时间戳及冲突后缀。TopN 原有完整指标文件名保持。
