import csv
from typing import List, Dict
from cp_files import cal_metrics
# 假设cal_metrics函数已经定义
# def cal_metrics(path: str) -> Dict[str, float]:
#     # 这里应该是计算指标的逻辑
#     # 返回一个包含PSNR, SSIM, LPIPS, FID的字典
#     pass

def generate_path(path: str, algorithm: str) -> str:
    # 根据算法名称、是否为learned、steps以及noise的情况生成路径
    # 这里只是一个示例，具体路径生成逻辑需要根据实际情况调整
    # noise_type = 'noiseless' if noiseless else 'noisy'
    # learned_suffix = '_learned' if learned else ''
    # return f"exp/image_samples/rebuttal/more_algos/{dataset}/{task}_{noise_type}/{algorithm}/{steps}steps{learned_suffix}"
    return f"{path}/{algorithm}"

    # return f"exp/image_samples/ablation/more_steps/{task}/{algorithm}/{steps}steps{learned_suffix}"
    # return f"exp/image_samples/rebuttal/fix_dmps/{task}_noisy/{algorithm}/{steps}steps{learned_suffix}"

def calculate_and_format_metrics(path: str, algorithm: str) -> Dict[str, float]:
    # 计算noiseless和noisy情况下的指标
    metrics_noiseless = cal_metrics(generate_path(path, algorithm))
    # metrics_noisy = cal_metrics(generate_path(algorithm, learned, steps, False))
    
    # 格式化指标
    formatted_metrics = {
        'PSNR': round(metrics_noiseless['PSNR'], 2),
        'SSIM': round(metrics_noiseless['SSIM'], 4),
        'LPIPS': round(metrics_noiseless['LPIPS'], 4),
        'FID': round(metrics_noiseless['FID'], 2),
    }
    return formatted_metrics

def compare_and_bold(metrics_a: Dict[str, float], metrics_b: Dict[str, float]) -> Dict[str, str]:
    # 比较两个算法的指标，将更好的值加粗
    better_metrics = {}
    for key in metrics_a:
        if key.startswith('PSNR') or key.startswith('SSIM'):
            # PSNR和SSIM越高越好
            if metrics_a[key] > metrics_b[key]:
                better_metrics[key] = f"<b>{metrics_a[key]}</b>"
            else:
                better_metrics[key] = f"{metrics_a[key]}"
        elif key.startswith('LPIPS') or key.startswith('FID'):
            # LPIPS和FID越低越好
            if metrics_a[key] < metrics_b[key]:
                better_metrics[key] = f"<b>{metrics_a[key]}</b>"
            else:
                better_metrics[key] = f"{metrics_a[key]}"
    return better_metrics

def write_metrics_to_html(path: str, algorithms: List[str], output_file: str):
    with open(output_file, mode='w', encoding='utf-8') as file:
        # 写入HTML文件头
        file.write("<html><body>\n")
        file.write("<table border='1'>\n")
        # 写入表头
        file.write("<tr><th>algorithm</th><th>PSNR</th><th>SSIM</th><th>LPIPS</th><th>FID</th></tr>\n")
        
        for algorithm in algorithms:
            print(algorithm)
            # 计算原始算法和增强算法的指标
            # metrics_original = calculate_and_format_metrics(algorithm, False, steps)
            # metrics_learned = calculate_and_format_metrics(algorithm, True, steps)
            metrics = calculate_and_format_metrics(path, algorithm)
            
            # 比较并加粗更好的值
            # better_original = compare_and_bold(metrics_original, metrics_learned)
            
            # better_learned = compare_and_bold(metrics_learned, metrics_original)
            
            # 写入原始算法的行
            file.write(f"><td>{algorithm}</td><td>{metrics['PSNR']}</td><td>{metrics['SSIM']}</td>"
                        f"<td>{metrics['LPIPS']}</td><td>{metrics['FID']}</td></tr>\n")

        
        # 写入HTML文件尾
        file.write("</table>\n")
        file.write("</body></html>\n")

# 示例使用
path = 'exp/image_samples/ffhq/inp_noisy'
# dataset = 'ffhq'
# algorithms = ['ddnm', 'ddrm', 'pigdm', 'dps', 'reddiff', 'diffpir', 'dmps', 'resample', 'daps']  # 算法名称列表
# algorithms = ['ddnm', 'ddrm', 'pigdm', 'dps', 'reddiff', 'diffpir', 'dmps', 'resample']  # 算法名称列表
algorithms = ['latent_dps', 'ldir', 'psld', 'resample', 'stsl']
# steps_list = [3, 4, 5, 7, 10]  # 复杂度列表
# steps_list = [25, 50, 100]
# output_file = 'results/metrics_{}_{}.html'.format(dataset, task)  # 输出文件名
# output_file = 'results/more_steps_{}.html'.format(task)  # 输出文件名
output_file = 'results/ffhq_inp_noisy.html'  # 输出文件名

write_metrics_to_html(path, algorithms, output_file)