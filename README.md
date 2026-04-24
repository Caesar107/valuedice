# valuedice
Fork of ValueDICE code that supports discrete action spaces, PyBullet, and is truly off-policy.

## Setup
To install dependencies, run:
```bash
conda env create -f environment.yml
```

**注意：** 

1. **Linux 系统配置**：如果在 Linux 系统上使用，请在 `environment.yml` 中取消注释以下行：
   - `libcxx=10.0.0=1` (第9行)
   - `ptyprocess=0.6.0=py37_0` (第35行)
   同时注释掉 `ptyprocess` (第36行，Windows版本)。

2. **Nightly 包安装**：`tf-agents-nightly` 和 `tfp-nightly` 的旧版本可能已不可用。如果环境创建后运行代码时提示缺少这些包，请手动安装：
   ```bash
   conda activate valuedice
   pip install tf-agents-nightly==0.2.0.dev20191125
   # 或者尝试安装兼容的稳定版本
   ```
## Expert Data

### Pillbox 格式（原始格式）
To download expert data, run:
```bash
cd ..
git clone https://github.com/gkswamy98/pillbox.git
```

## Running Experiments
To train a learner:

**Linux/macOS:**
```bash
# 使用 D4RL 数据集（推荐）
./value_dice/run_experiments.sh "hopper" "medium" "../expert_data"

# 使用原始 pillbox 格式
./value_dice/run_experiments.sh "hopper" "" "./datasets"
```

**Windows (PowerShell):**
```powershell
# 使用 D4RL 数据集（推荐）
.\value_dice\run_experiments.ps1 "hopper" "medium" "../expert_data"

# 使用原始 pillbox 格式
.\value_dice\run_experiments.ps1 "hopper" "" "./datasets"
```

**直接运行 Python 命令：**
```bash
# D4RL 格式
python -m value_dice.train_eval --expert_dir ../expert_data --dataset_type medium --save_dir ./save/ --algo value_dice --env_name "hopper" --seed 0 --num_trajectories 5 --alsologtostderr

# 原始格式
python -m value_dice.train_eval --expert_dir ./datasets/ --save_dir ./save/ --algo value_dice --env_name "env_name" --seed 0 --num_trajectories 5 --alsologtostderr
```
