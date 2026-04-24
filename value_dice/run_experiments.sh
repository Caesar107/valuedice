# Copyright 2021 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#!/bin/bash
# ValueDICE 实验运行脚本
# 运行 18 个实验（3个环境 × 3种数据集 × 2个种子）
# 支持并行：同时运行 MAX_PARALLEL 个实验
# Usage: ./run_experiments.sh [expert_dir] [max_parallel]
# Example: ./run_experiments.sh "./expert_data" 2

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=========================================="
echo "ValueDICE 实验运行脚本（并行版）"
echo "==========================================${NC}"

# 参数设置
expert_dir=${1:-"./expert_data"}
MAX_PARALLEL=${2:-2}
save_dir="./save/"

# 创建必要的目录
mkdir -p "${save_dir}logs"

# 定义实验配置
ENVIRONMENTS=("walker2d" "hopper" "halfcheetah")
DATA_TYPES=("medium" "medexp" "medrep")
SEEDS=(666 999)

# 收集所有实验任务到数组
TASKS=()
for env in "${ENVIRONMENTS[@]}"; do
    for data_type in "${DATA_TYPES[@]}"; do
        for seed in "${SEEDS[@]}"; do
            TASKS+=("${env}|${data_type}|${seed}")
        done
    done
done

TOTAL_EXPERIMENTS=${#TASKS[@]}

echo -e "${GREEN}总共将运行 ${TOTAL_EXPERIMENTS} 个实验，并行数: ${MAX_PARALLEL}${NC}"
echo -e "环境: ${ENVIRONMENTS[*]}"
echo -e "数据集类型: ${DATA_TYPES[*]}"
echo -e "种子: ${SEEDS[*]}"
echo -e "专家数据目录: ${expert_dir}"
echo ""

# 存放每个后台任务的 PID 和实验名
declare -A PID_MAP
RUNNING=0
LAUNCHED=0
SUCCESS_COUNT=0
FAIL_COUNT=0

run_one() {
    local env="$1" data_type="$2" seed="$3"
    local exp_name="${env}_${data_type}_seed${seed}"
    local log_file="${save_dir}logs/${exp_name}.log"

    mkdir -p "../pillbox/learners/$env"

    echo -e "${BLUE}[启动] ${exp_name}${NC}  (日志: ${log_file})"

    python -m value_dice.train_eval \
        --expert_dir "$expert_dir" \
        --save_dir "$save_dir" \
        --algo value_dice \
        --env_name "$env" \
        --seed "$seed" \
        --num_trajectories 5 \
        --max_expert_steps 50000 \
        --dataset_type "$data_type" \
        --alsologtostderr \
        >"${log_file}" 2>&1
}

# 等待任意一个后台任务结束，回收并更新计数
wait_for_slot() {
    while (( RUNNING >= MAX_PARALLEL )); do
        for pid in "${!PID_MAP[@]}"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                wait "$pid"
                local exit_code=$?
                local name="${PID_MAP[$pid]}"
                unset "PID_MAP[$pid]"
                RUNNING=$((RUNNING - 1))

                if (( exit_code == 0 )); then
                    SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
                    echo -e "${GREEN}[完成 ✓] ${name}${NC}"
                else
                    FAIL_COUNT=$((FAIL_COUNT + 1))
                    echo -e "${RED}[失败 ✗] ${name} (exit=${exit_code})${NC}"
                fi
            fi
        done
        sleep 1
    done
}

# 主循环：分发任务
for task in "${TASKS[@]}"; do
    IFS='|' read -r env data_type seed <<< "$task"
    exp_name="${env}_${data_type}_seed${seed}"

    wait_for_slot

    LAUNCHED=$((LAUNCHED + 1))
    echo -e "${YELLOW}[${LAUNCHED}/${TOTAL_EXPERIMENTS}] 提交: ${exp_name}${NC}"

    run_one "$env" "$data_type" "$seed" &
    PID_MAP[$!]="$exp_name"
    RUNNING=$((RUNNING + 1))
done

# 等待剩余任务全部完成
for pid in "${!PID_MAP[@]}"; do
    wait "$pid"
    exit_code=$?
    name="${PID_MAP[$pid]}"

    if (( exit_code == 0 )); then
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
        echo -e "${GREEN}[完成 ✓] ${name}${NC}"
    else
        FAIL_COUNT=$((FAIL_COUNT + 1))
        echo -e "${RED}[失败 ✗] ${name} (exit=${exit_code})${NC}"
    fi
done

# 输出总结
echo ""
echo -e "${BLUE}=========================================="
echo "实验运行总结"
echo "==========================================${NC}"
echo -e "${GREEN}成功: ${SUCCESS_COUNT}${NC}"
echo -e "${RED}失败: ${FAIL_COUNT}${NC}"
echo -e "总计: ${TOTAL_EXPERIMENTS}"
echo -e "并行数: ${MAX_PARALLEL}"
echo ""
echo "日志目录: ${save_dir}logs/"
echo ""
echo -e "${GREEN}所有实验完成！${NC}"
