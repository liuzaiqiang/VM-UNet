# 复现参数
Synapse 224×224/9类，ISIC 256×256/1通道概率输出；共同 batch32、300 epoch、seed42、AdamW lr0.001 wd0.01、Cosine eta_min1e-5、drop_path0.2，encoder 2222 decoder 2221。Synapse T_max100（论文50），ISIC 50。默认不使用AMP。VMamba-S 预训练。GPU、依赖实际兼容性未验收。详见 HOW_TO_RUN.md 和 config.json。
