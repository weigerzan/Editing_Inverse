import itertools
import subprocess
import re
import json
import os
import math

def run_algorithm(algo_name, deg, sigma_0, params):
    """
    调用 main.py 并返回最后一个 PSNR
    """
    args = ["python", "main.py", "--ni", "--subset_start=0", "--subset_end=2", "--config=ffhq-ldm-vq-4.yaml", "-i=search_temp_sr4", f"--algo={algo_name}", f"--deg={deg}", f"--sigma_0={sigma_0}", "--stable"]
    for k, v in params.items():
        args.append(f"--{k}={v}")

    result = subprocess.run(args, stdout=subprocess.PIPE, text=True)

    # 找到最后一个 PSNR
    matches = re.findall(r"PSNR:\s*([0-9.]+)", result.stdout)
    if not matches:
        raise RuntimeError(f"{algo_name} 没有输出 PSNR")
    return float(matches[-1])   # 取最后一个


def grid_search(algo_name, deg, sigma_0, param_space):
    """
    遍历参数空间，返回最佳参数和PSNR
    """
    best_score = -float("inf")
    best_params = None

    for combo in itertools.product(*param_space.values()):
        params = dict(zip(param_space.keys(), combo))
        # score = run_algorithm(algo_name, deg, sigma_0, params)
        try:
            score = run_algorithm(algo_name, deg, sigma_0, params)
        except Exception as e:
            print(f"[{algo_name}] 参数 {params} 出错: {e}")
            continue

        if math.isnan(score):
            print(f"[{algo_name}] 参数 {params} 得到 NaN，跳过。")
            continue
        print(f"[{algo_name}] 测试参数: {params}, PSNR: {score}")

        if score > best_score:
            best_score, best_params = score, params

    return {"best_params": best_params, "best_psnr": best_score}


if __name__ == "__main__":
    deg = 'cs2'
    sigma_0 = 0.05
    # 定义每个算法的参数空间
    algo_param_spaces = {
        # "latent_dps": {
        #     # "lr": [0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        #     "lr": [0.02, 0.01, 0.005, 0.002, 0.001],
        #     "timesteps": [1000],
        # },
        # "resample": {
        #     "lr": [0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
        #     # "lr": [0.02, 0.01, 0.005, 0.002, 0.001],
        #     "timesteps": [500],
        # },
        # "psld": {
        #     "timesteps": [1000],
        #     "lr": [0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     # "lr": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     "lam": [0.1]
        # },
        # "stsl":{
        #     "timesteps": [100],
        #     "lr": [0.01],
        #     "lam": [0.005, 0.01, 0.02, 0.04, 0.08, 0.1],
        # },
        # "ldir": {
        #     "timesteps": [1000],
        #     # "lr": [0.02, 0.04, 0.06, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        #     "lr": [0.02, 0.01, 0.005, 0.002, 0.001],
        #     # "lr": [0.1],
        # },
        # "daps":{
        #     "timesteps": [50],
        #     "lr": [5e-5, 1e-4, 2e-4, 5e-4, 1e-3],
        #     # "lr": [2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1],
        # },
        # "dcdp":{
        #     "timesteps": [10],
        #     # "lr": [1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1],
        #     "lr": [0.1, 0.2, 0.3, 0.4, 0.5],
        #     "optimize_iters": [100, 200, 300],
        # },
        # "dmap":{
        #     "timesteps": [500],
        #     "lr": [0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     "N": [2],
        # },
        # "sitcom":{
        #     "timesteps": [20],
        #     "lr": [1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1],
        #     # "optimize_iters": [30, 40, 50],
        #     "optimize_iters": [50, 75, 100],
        # },
        # test
        # "psld": {
        #     "lr": [0.02],
        #     "timesteps": [2],
        # }
        "vae": {
            "timesteps": [1000],
            "lr": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0],
            "vae_lr": [0.5],
            "optimize_iters": [300],
            "w_prior": [0.005], 
            "noise_t": [50],
            "renoise_t": [600],
            "lam": [0.1],
            "eta_min": [1e-2],
        }
    }
    result_file = "hyperparameters/{}_{}.json".format(deg, sigma_0)
    if os.path.exists(result_file):
        with open(result_file, "r") as f:
            all_results = json.load(f)
    else:
        all_results = {}

    for algo, space in algo_param_spaces.items():
        if algo in all_results and "best_params" in all_results[algo]:
            print(f"⏭️ {algo} 已完成，跳过。最优参数: {all_results[algo]['best_params']}, 最优PSNR: {all_results[algo]['best_psnr']}")
            continue

        # 否则重新运行
        result = grid_search(algo, deg, sigma_0, space)
        all_results[algo] = result

        # 保存文件（避免中途crash丢失）
        with open(result_file, "w") as f:
            json.dump(all_results, f, indent=4)
        print(f"✅ {algo} 最优参数: {result['best_params']}, 最优PSNR: {result['best_psnr']}")

    print("🎯 所有算法调参完成，结果已保存到 {}".format(result_file))
