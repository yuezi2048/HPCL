# 项目名称 (Project Name)

本项目基于 PyTorch 和 PyTorch Geometric (PyG) 构建。由于图神经网络底层依赖对 PyTorch 版本和 CUDA 版本要求极其严格，请严格按照以下步骤配置虚拟环境。

## 环境要求 (Prerequisites)

- **OS**: Ubuntu22.04
- **Conda**: Anaconda
- **CUDA**: 11.3+

---

## 快速安装指南 (Installation Guide)

### 1. 创建并激活虚拟环境

我们建议将环境安装在项目目录下的 `envs/` 文件夹中：

```bash
conda create -p envs/python39_env python=3.9.7 -y
conda activate ./envs/python39_env

# 创建 python 软链接
ln -s ./envs/python39_env/bin/python python

# 创建 pip 软链接
ln -s ./envs/python39_env/bin/pip pip
```

### 配置国内镜像加速 (可选，针对国内网络)

为了加速 Conda 包的下载，建议配置清华大学开源软件镜像站：

```bash
# 添加主通道镜像
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free

# 设置显示包来源 URL
conda config --set show_channel_urls yes
```
### 4. 安装 PyTorch (CUDA 11.3)

本项目依赖 `PyTorch 1.11.0` 及其对应的视觉和音频库：

```bash
conda install pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch
```


### 5. 安装 PyTorch Geometric (PyG) 底层依赖

> **注意**：PyG 的底层 C++ 拓展包必须与 PyTorch 和 CUDA 版本严丝合缝。
>
> 如果你更改了前一步的 PyTorch/CUDA 版本，请务必前往 [PyG 官方数据源](https://data.pyg.org/whl/) 寻找对应版本的 whl 文件。

对于 `PyTorch 1.11.0 + cu113` 和 `Python 3.9`，请执行以下脚本离线下载并安装：

```bash
# 创建临时目录
mkdir -p tmp/pyg_whl && cd tmp/pyg_whl

# 下载对应的 whl 包
wget https://data.pyg.org/whl/torch-1.11.0%2Bcu113/pyg_lib-0.2.0%2Bpt111cu113-cp39-cp39-linux_x86_64.whl
wget https://data.pyg.org/whl/torch-1.11.0%2Bcu113/torch_cluster-1.6.0-cp39-cp39-linux_x86_64.whl
wget https://data.pyg.org/whl/torch-1.11.0%2Bcu113/torch_scatter-2.0.9-cp39-cp39-linux_x86_64.whl
wget https://data.pyg.org/whl/torch-1.11.0%2Bcu113/torch_sparse-0.6.15-cp39-cp39-linux_x86_64.whl
wget https://data.pyg.org/whl/torch-1.11.0%2Bcu113/torch_spline_conv-1.2.1-cp39-cp39-linux_x86_64.whl

# 批量安装
../../pip install *.whl

# 清理临时文件
cd ../../
rm -rf tmp
```

### 6. 安装常规 Python 依赖

最后，使用 `requirements.txt` 一键安装剩余的通用依赖包（包括数据处理、可视化模块和 PyG 的高级 API）：

```bash
./pip install -r requirements.txt
```

> ⚠️ 仓库当前**没有提交 `requirements.txt`**，上面这句会报 `Could not open requirements file`。
> 请改用文末「踩坑与补充」的 A 节依赖列表（含漏写的 `igraph`/`leidenalg`）。

运行
./python main.py


### 7. 修复 MKL 相关的 JIT 报错

如果出现了底层 C++ 库冲突导致的 `undefined symbol: iJIT_NotifyEvent` 错误，请强制安装指定版本的 MKL：

```bash
conda install mkl==2024.0 -c conda-forge
```

---

## 踩坑与补充（实测记录）

本节是一次完整复现的实测记录：Ubuntu 24.04 / RTX 4090（24G）/ OpenBayes 容器，
Python 3.9.7 + torch 1.11.0+cu113 + PyG 2.5.1，三个数据集（baby / clothing / sports）跑通。

### A. 仓库没有 requirements.txt

见第 6 步的提示。实际需要安装的通用依赖（照抄可用）：

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    tqdm==4.67.3 numpy==1.26.4 pandas==2.3.2 scipy==1.13.1 pyyaml==6.0.2 lmdb==1.7.3 \
    torch-geometric==2.5.1 matplotlib==3.9.4 seaborn==0.13.2 \
    igraph leidenalg networkx python-louvain
```

- `igraph` + `leidenalg`：**必需**，`process_hierarchical_community_pro.py` 依赖，原 README 与
  `install_env.sh` 均未列出。
- `networkx` + `python-louvain`：`process_macro_community.py` 依赖。

### B. 漏装 igraph 会静默出错（最容易坑人的一条）

缺 `igraph` 时，TT6PRO 的社区标签自动构建会失败，但程序**不会中断**：
它只打印一行 `[自动构建] 失败: ...`，随后回退到**随机社区标签**（`randint(0, 100)`），
训练与评估指标照常打印。结果完全不可信却没有任何硬报错。

装好 `igraph`/`leidenalg` 后，正常日志应包含（以 baby 为例）：

```
后处理后有效子社区数量: 186（ID 已连续 0~185）
最终子社区大小统计: min=3（已无 size=1/2）, max=536, avg=37.9
```

### C. 用 pip 装 torch 时会缺 libcusparse.so.11

国内网络 `conda install -c pytorch` 常失败，可改用 pip 官方 wheel
（版本与 README 第 4 步完全一致）：

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 \
  -f https://download.pytorch.org/whl/cu113/torch_stable.html
```

但 pip 版 wheel 不带独立的 CUDA 运行时库，之后 `import torch_sparse` 会报：

```
OSError: libcusparse.so.11: cannot open shared object file: No such file or directory
```

**修法**：用 conda 补一份 `cudatoolkit`（它只在 env 的 `lib/` 放 .so，不会替换 pip 的 torch），
并让该目录进 `LD_LIBRARY_PATH`：

```bash
conda install cudatoolkit=11.3 -y

# 固化到环境激活脚本，省得每次手动 export（把 $ENV 换成你的环境路径，如 envs/python39_env）
mkdir -p $ENV/etc/conda/activate.d
echo 'export LD_LIBRARY_PATH='"$ENV"'/lib:${LD_LIBRARY_PATH}' \
  > $ENV/etc/conda/activate.d/env_vars.sh
```

### D. RTX 4090 等新卡也能跑 CUDA 11.3

4090 是 sm_89（capability 8.9），比 CUDA 11.3 新，常见说法会 `no kernel image is available`。
**实测**：torch 1.11.0+cu113 + PyG 2.5.1 在 4090 上 matmul / torch_scatter / PyG 导入全部通过
（PTX JIT 兜底），**不需要**升级 CUDA 或换 torch 版本。装完环境后先跑这段自检：

```bash
python - <<'EOF'
import torch, torch_scatter, torch_sparse, torch_geometric
print("torch", torch.__version__, "| cuda", torch.version.cuda, "| avail", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0), "| capability", torch.cuda.get_device_capability(0))
x = torch.randn(1024, 64, device="cuda")
print("matmul ok:", float(torch.matmul(x, x.T).sum()))
idx = torch.randint(0, 1024, (4096,), device="cuda")
print("scatter ok:", tuple(torch_scatter.scatter_add(x[idx], idx, dim=0, dim_size=1024).shape))
from torch_geometric.nn import MessagePassing
print("pyg ok:", torch_geometric.__version__)
EOF
```

### E. 数据目录与配置文件的加载口径

- `data_path` 来自 `configs/overall.yaml` 的 `data_path: './data/'`，**相对当前工作目录**。
  从项目根目录运行 `main.py` 时，需要有 `项目根/data/<dataset>/`，否则就是
  `ln -sfn /path/to/data ./data` 建软链。
- **根目录的 `config.yaml` 不参与加载**：`utils/configurator.py` 只读
  `configs/overall.yaml` + `configs/dataset/<d>.yaml` + `configs/model/<m>.yaml`。
  要改 `epochs` / `stopping_step` / `tsne_enabled`，改 `configs/overall.yaml`。
- 每个数据集目录需含：`<name>.inter`、`image_feat.npy`、`text_feat.npy`、`user_graph_dict.npy`
  （文件名由 `configs/dataset/<name>.yaml` 指定）。

### F. mm_adj_10.pt 的版本坑

- 该文件缺失时会由模型现算并保存（在 GPU 上建 KNN 图），不用手工准备；
  但 `process_hierarchical_community_pro.py` 运行**要求它已存在**——先跑一次 `main.py` 即可。
- 若某数据集的 `mm_adj_10.pt` 是 torch 2.x 保存的，在 torch 1.11 下 `torch.load` 会报
  `ValueError: too many values to unpack (expected 3)`。**删掉旧文件重跑**，让它用当前环境重算。

### G. 冒烟测试（2 个 epoch 验证全链路）

正式跑之前先做一次短跑：临时把 `configs/overall.yaml` 改成

```yaml
epochs: 2
stopping_step: 1
tsne_enabled: False
```

然后 `python main.py -m TT6PRO -d baby`，跑通后**把这三个值还原**。

注意 `hyper_parameters` 里的每个参数若给的是列表，会按笛卡尔积展开成网格搜索（串行跑很久）；
`configs/model/TT6PRO.yaml` 里各参数已是单值，默认只有 1 组组合。

### H. 非交互 ssh 下 `conda activate` 报 `Run 'conda init' before 'conda activate'`

`conda init` 写进 `~/.bashrc` 的初始化块位于 Ubuntu 的 interactive guard 之后，
`ssh host 'conda activate xxx && ...'` 这种非交互调用不会执行到它。
修法：在 `~/.bashrc` **顶部**加一行：

```bash
[ -f /opt/miniconda3/etc/profile.d/conda.sh ] && . /opt/miniconda3/etc/profile.d/conda.sh
```
