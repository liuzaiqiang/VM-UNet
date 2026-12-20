# 数据流
Input BCHW → 原 patch embed → 原 VSS encoder → 原 bottleneck → 原第一解码层
→ (原加法或 module1 修正后加法，768) → 原 PatchExpand/VSS
→ (原加法或 module1，384) → 原 PatchExpand/VSS
→ (原加法或 module1，192) → 原 PatchExpand/VSS → 96通道低分辨率
→ 原 Final_PatchExpand (×4) → BCHW 24通道 → 可选 module2 → 原 final_conv
→ 9类 logits 或单类 sigmoid。
module1 不改变跳连空间尺寸或通道；module2 不改变输出头输入尺寸。
00 直接构建原始 VMUNet，不载入模块实现，不创建任何新增 parameter。01 沿用原 decoder；10 沿用原 forward_final。11 联合。原始文件字节不变。
