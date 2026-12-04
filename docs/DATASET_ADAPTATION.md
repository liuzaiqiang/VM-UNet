# 数据适配
Synapse 使用 EMCAD 的 train_npz、test_vol_h5、lists/lists_Synapse；18/12 病例、患者列表不交叉，标签0–8，前景映射 aorta/gallbladder/left kidney/right kidney/liver/pancreas/spleen/stomach。ISIC 使用 EMCAD data/isic/target/ISIC2017 或 ISIC2018 的已生成 split_manifest.csv、split_summary.json 与 train/val/test 下 images/masks；核对版本、协议、文件配对和集合交叉。尚未读取服务器真实文件，也未核对 manifest 每行与目录的完整一致性。默认权重目录上四级 pretrained_pth/vmamba；可覆盖。
