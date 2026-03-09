import itertools
import subprocess
import re
import json
import os
import math

def run_algorithm(algo_name, deg, sigma_0, params):
    """
    调用 main.py 并返回最后一个 LPIPS
    """
    args = ["python", "main.py", "--ni", "--subset_start=0", "--subset_end=2", "--config=ffhq-ldm-vq-4.yaml", "-i=search_temp", f"--algo=vae", f"--deg={deg}", f"--sigma_0={sigma_0}"]
    for k, v in params.items():
        args.append(f"--{k}={v}")

    result = subprocess.run(args, stdout=subprocess.PIPE, text=True)

    # 找到最后一个 LPIPS
    # matches = re.findall(r"LPIPS:\s*([0-9.]+)", result.stdout)
    # print(result.stdout)
    matches = re.findall(r"LPIPS:\s*([0-9.eE+-]+)", result.stdout)
    if not matches:
        raise RuntimeError(f"{algo_name} 没有输出 LPIPS")
    return float(matches[-1])   # 取最后一个


def grid_search(algo_name, deg, sigma_0, param_space):
    """
    遍历参数空间，返回最佳参数和LPIPS
    """
    best_score = +float("inf")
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
        print(f"[{algo_name}] 测试参数: {params}, LPIPS: {score}")

        if score < best_score:
            best_score, best_params = score, params

    return {"best_params": best_params, "best_lpips": best_score}


if __name__ == "__main__":
    deg = 'sr8'
    sigma_0 = 0.0
    # 定义每个算法的参数空间
    # algo_param_spaces = {
    #     "vsdps_lam1.0": {
    #         "lam": [1.0],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.9": {
    #         "lam": [0.9],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.8": {
    #         "lam": [0.8],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.7":{
    #         "lam": [0.7],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.6":{
    #         "lam": [0.6],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.5": {
    #         "lam": [0.5],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.4":{
    #         "lam": [0.4],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.3":{
    #         "lam": [0.3],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.2": {
    #         "lam": [0.2],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.1":{
    #         "lam": [0.1],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     "vsdps_lam0.0":{
    #         "lam": [0.0],
    #         "xi": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0],
    #         "timesteps": [1000],
    #     },
    #     # test
    #     # "vsdps_lam0.6":{
    #     #     "lam": [0.6],
    #     #     "xi": [1.5, 2.0],
    #     #     "timesteps": [1000],
    #     # },
    # }
    algo_param_spaces = {
        "vae_0": {
            'lr': [1.0],
            "vae_lr": [0.5],
            "optimize_iters": [200],
            "timesteps": [500],
            "w_prior": [0.02],
            "noise_t": [50],
            "renoise_t": [0]
        },
        "vae_100": {
            'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "vae_lr": [0.5],
            "optimize_iters": [200],
            "timesteps": [500],
            "w_prior": [0.02],
            "noise_t": [50],
            "renoise_t": [100]
        },
        "vae_200": {
            'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "vae_lr": [0.5],
            "optimize_iters": [200],
            "timesteps": [500],
            "w_prior": [0.02],
            "noise_t": [50],
            "renoise_t": [200]
        },
        "vae_300":{
            'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "vae_lr": [0.5],
            "optimize_iters": [200],
            "timesteps": [500],
            "w_prior": [0.02],
            "noise_t": [50],
            "renoise_t": [300]
        },
        "vae_400":{
            'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "vae_lr": [0.5],
            "optimize_iters": [200],
            "timesteps": [500],
            "w_prior": [0.02],
            "noise_t": [50],
            "renoise_t": [400]
        },
        # "vae_500": {
        #     'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     "vae_lr": [0.5],
        #     "optimize_iters": [300],
        #     "timesteps": [500],
        #     "w_prior": [0.6],
        #     "noise_t": [50],
        #     "renoise_t": [500]
        # },
        # "vae_600":{
        #     'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     "vae_lr": [0.5],
        #     "optimize_iters": [300],
        #     "timesteps": [500],
        #     "w_prior": [0.6],
        #     "noise_t": [50],
        #     "renoise_t": [600]
        # },
        # "vae_700":{
        #     'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     "vae_lr": [0.5],
        #     "optimize_iters": [300],
        #     "timesteps": [500],
        #     "w_prior": [0.6],
        #     "noise_t": [50],
        #     "renoise_t": [700]
        # },
        # "vae_800": {
        #     'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     "vae_lr": [0.5],
        #     "optimize_iters": [300],
        #     "timesteps": [500],
        #     "w_prior": [0.6],
        #     "noise_t": [50],
        #     "renoise_t": [800]
        # },
        # "vae_900":{
        #     'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     "vae_lr": [0.5],
        #     "optimize_iters": [300],
        #     "timesteps": [500],
        #     "w_prior": [0.6],
        #     "noise_t": [50],
        #     "renoise_t": [900]
        # },
        # "vae_1000":{
        #     'lr': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        #     "vae_lr": [0.5],
        #     "optimize_iters": [300],
        #     "timesteps": [500],
        #     "w_prior": [0.6],
        #     "noise_t": [50],
        #     "renoise_t": [1000]
        # },
        # test
        # "vsdps_lam0.6":{
        #     "lam": [0.6],
        #     "xi": [1.5, 2.0],
        #     "timesteps": [1000],
        # },
    }
    result_file = "hyperparameters/vae_{}_{}.json".format(deg, sigma_0)
    if os.path.exists(result_file):
        with open(result_file, "r") as f:
            all_results = json.load(f)
    else:
        all_results = {}

    for algo, space in algo_param_spaces.items():
        if algo in all_results and "best_params" in all_results[algo]:
            print(f"⏭️ {algo} 已完成，跳过。最优参数: {all_results[algo]['best_params']}, 最优PSNR: {all_results[algo]['best_lpips']}")
            continue

        # 否则重新运行
        result = grid_search(algo, deg, sigma_0, space)
        all_results[algo] = result

        # 保存文件（避免中途crash丢失）
        with open(result_file, "w") as f:
            json.dump(all_results, f, indent=4)
        print(f"✅ {algo} 最优参数: {result['best_params']}, 最优PSNR: {result['best_lpips']}")

    print("🎯 所有算法调参完成，结果已保存到 {}".format(result_file))
