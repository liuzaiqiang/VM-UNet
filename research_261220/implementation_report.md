# 实现与验证
新增 models/vmunet/research_261220/{__init__,factory,ops,module1,module2,identity}.py；tests/test_research_261220.py；research_261220 九件套。修改 research_run.py（参数、配置恢复、输出目录、模型工厂）和 sh/_launch.sh（显式开关、参数传递）；原模型、TopN、数据、损失、训练循环、预训练、评估、队列不变。config.json 记录设计ID及全部开关并在 test/val 恢复。明确指定与权重不一致会拒绝。默认00直接返回原始类。RUN_DIR 显式指定时仍需要已存在空目录；不要复用于多个seed。
本环境只能做 Python 编译、Bash 语法及现有纯 Python 测试；真实 GPU 前/反向、baseline 数值相等、训练 checkpoint 保存/重载及全数据集 smoke 待用户服务器验收。研究测试包含独立模块梯度、状态载入和 4 GPU 组合。没有任何实测涨点。原作者 THOP 保留。

实际本地检查（共同入口及第一组合）：25 个 unittest，23 PASS、2 SKIP（缺 PyTorch），包含原模型保护 SHA、TopN 八器官命名、六入口及顺序队列 fake Python 参数传递。40 个生成模块源文件 AST 解析通过；全部 sh bash -n 通过。fake Python 测试不代表真实训练。模块测试 GPU 执行前需确认依赖和数据。
