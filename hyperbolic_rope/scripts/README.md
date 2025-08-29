# H2-RoPE 数据集下载脚本

这个脚本自动下载H2-RoPE研究项目所需的所有数据集，无需手动选择。

## 支持的数据集

### 文本数据集
- **WikiText-103**: 长文本语言建模数据集 (~180MB)
- **The Pile**: 大规模文本数据集样本 (~11GB)  
- **LongBench**: 长上下文评测基准 (~50MB)

### 视觉数据集
- **ImageNet-1K**: 图像分类数据集 (~150GB, 需手动下载)
- **COCO 2017**: 目标检测数据集 (~25GB)
- **ADE20K**: 语义分割数据集 (~1GB)

### 多模态数据集
- **Flickr30K**: 图文匹配数据集 (~13GB)
- **MS-COCO Captions**: 图文描述数据集 (~25GB)

## 使用方法

### 基本用法

```bash
# 进入项目根目录
cd hyperbolic_rope

# 下载所有数据集到默认目录 ./data
python scripts/data_download.py

# 下载所有数据集到指定目录
python scripts/data_download.py --data_dir /path/to/data

# 强制重新下载所有数据集
python scripts/data_download.py --data_dir ./data --force
```

### 参数说明

- `--data_dir`: 数据存储目录 (默认: `./data`)
- `--force`: 强制重新下载已存在的文件

## 存储需求

- **最小配置** (仅文本数据): ~250MB
- **中等配置** (文本+小型视觉): ~15GB  
- **完整配置** (所有数据集): ~200GB+

建议使用SSD存储以提高I/O性能。

## 手动下载说明

某些数据集需要手动下载：

### ImageNet-1K
1. 访问 https://image-net.org/
2. 注册并申请下载权限
3. 下载训练和验证数据
4. 按照生成的说明文件进行解压

## 数据集结构

下载完成后，数据将按以下结构组织：

```
data/
├── text/
│   ├── wikitext-103/
│   ├── pile/
│   └── longbench/
├── vision/
│   ├── imagenet/
│   ├── coco/
│   └── ade20k/
├── multimodal/
│   ├── flickr30k/
│   └── mscoco_captions/
└── dataset_summary.json
```

## 故障排除

1. **下载失败**: 检查网络连接，某些数据集可能需要VPN
2. **磁盘空间不足**: 确保有足够的存储空间
3. **权限问题**: 确保对目标目录有写权限
4. **网络超时**: 使用 `--force` 参数重试下载

## 注意事项

1. 某些数据集有使用许可限制，请遵守相关条款
2. 下载时间取决于网络速度，大型数据集可能需要数小时
3. 建议在稳定的网络环境下进行批量下载
4. 定期检查数据集的官方更新