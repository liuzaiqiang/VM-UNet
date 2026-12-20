# 基线审计
锁定用户远程 all_dataset_support @ f8e193f8948aab068f302aedcc5354fa7fde7302（远程 API 已核验）。
本地既有 vm 工作区 HEAD 949e7eb，和远程内容树相同但提交历史分叉；未切换、未修改。作者代码本地 main @ b87827e；远程原始分支受保护。现有远程分支列表：main、VM-UNet-codex-comment-global、all_dataset_support（需注意服务端分页）。未发现已有 261220 组合。

核心入口 research_run.py 统一 train/val/test 三模式，sh/_launch.sh 和各数据集脚本、run_seed_queue.sh。VMUNet 包装 VSSM：灰度复制成 RGB，二分类 sigmoid，多分类 logits。无 EMCAD 的 MSCB/EUCB/MSRF。SS2D 四方向选择性扫描，VSS 块，patch merging/expanding，跳连直接相加。编码/解码深度 [2,2,2,2]/[2,2,2,1]，d_state=16。实际特征均 BHWC，输入大小必须为 32 倍数。
- 224 输入：patch embed 56×56×96；各级输入跳连 56×56×96、28×28×192、14×14×384、7×7×768；底层 7×7×768。解码先同尺度 VSS，后每次相加且2倍展开，最后56×56×96；final expand 224×224×24、1×1 head 9 类。
- 256 输入：对应64、32、16、8，末端256×256×24，1类。
- Synapse 18/12 病例，CE+Dice，3D病例聚合；ISIC17/18 作者 train/val 预划分，BCE+Dice，val/test共享。Synapse RandomGenerator；ISIC归一化、翻转、旋转及resize保持原流程。
- 预训练 VMamba-S encoder/decoder 按原映射严格加载；新增参数在 outer VMUNet 注册，原 vmunet 子树不变。训练保存模型 state_dict；原入口没有完整 optimizer/scheduler 断点续训机制，本次未擅自添加。
- AdamW lr=.001 wd=.01，300 epoch，eta_min=.00001，T_max 100/50；工程默认 batch8，作者32（显式设置32）。原作者 THOP cal_params_flops 保留；自定义张量/scan 运算未必计入，绝不冒称真实 FLOPs。
- CUDA selective scan 必需；当地 Python3.12，无 torch、GPU、权重和真实数据，不能真跑。原项目依赖 Python3.8/Torch1.13 CUDA11.7，使用现有安装说明。
