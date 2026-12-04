# 验收记录
BLOCKED：当前执行环境无 CUDA、无用户服务器数据及预训练权重，无法执行 GPU 前向、反向、真实数据加载、训练、严格重载、测试、显存测量及可视化比对。NOT RUN：新增单元测试、Python/Shell 静态检查（远端文件尚未在本地运行）。不能标为 PASS。请先按 HOW_TO_RUN.md 冒烟命令检查。

补充：在当前 CPU 容器复制 research_topn.py 的纯函数逻辑执行断言，阈值、榜满严格比较、替换、同分早轮次、NaN 拒绝均 PASS；并非整个远程仓库的自动化测试。其余 GPU 验收仍 BLOCKED。
