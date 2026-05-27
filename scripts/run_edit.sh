# conda activate /nas/datasets/zjw/conda_envs/z_image/

CUDA_VISIBLE_DEVICES=3 python main.py --algo simple_edit --config sd15.yaml --ni --timesteps 50 --deg sr4 --sigma_0 0.0