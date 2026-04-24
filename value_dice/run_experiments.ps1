# PowerShell version of run_experiments.sh for Windows
# Usage: .\run_experiments.ps1 "hopper" [dataset_type] [expert_dir]
# Example: .\run_experiments.ps1 "hopper" "medium" "../expert_data"

param(
    [Parameter(Mandatory=$true)]
    [string]$env_name,
    
    [Parameter(Mandatory=$false)]
    [string]$dataset_type = $null,
    
    [Parameter(Mandatory=$false)]
    [string]$expert_dir = "./expert_data"
)

$save_dir = "./save/"

# Create directory for learners
$learner_dir = "../pillbox/learners/$env_name"
if (-not (Test-Path $learner_dir)) {
    New-Item -ItemType Directory -Path $learner_dir -Force | Out-Null
    Write-Host "Created directory: $learner_dir"
}

# 只运行一次实验用于调试
$seed = 0
$nt = 5

Write-Host "Running single experiment: env=$env_name, seed=$seed, num_trajectories=$nt, dataset_type=$dataset_type"

$cmd_args = @(
    "-m", "value_dice.train_eval",
    "--expert_dir", $expert_dir,
    "--save_dir", $save_dir,
    "--algo", "value_dice",
    "--env_name", $env_name,
    "--seed", $seed,
    "--num_trajectories", $nt,
    "--alsologtostderr"
)

if ($dataset_type) {
    $cmd_args += "--dataset_type"
    $cmd_args += $dataset_type
}

python $cmd_args
