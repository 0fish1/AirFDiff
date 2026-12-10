import argparse
import torch
import numpy as np

from utils import fix_seed, load_config, ConfigDict, parsing_syntax, update_config
from trainer import Exp_Fre


def configure_gpu_environment(gpu_args):
    gpu_args.use_multi_gpu = False
    gpu_args.gpu = int(gpu_args.gpu)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AirFDiff evaluation')

    parser.add_argument('--config_filename', type=str, default='./configs/knowair.yaml',
                        help='Configuration yaml file')
    parser.add_argument('--random_seed', type=int, default=2024, help='Random seed.')
    parser.add_argument('--num_nodes', type=int, default=184, help='num_nodes')
    parser.add_argument('--model_name', type=str, default='AirFDiff', help='model name')
    parser.add_argument('--itr', type=int, default=1, help='Number of experiments.')

    args, unknown = parser.parse_known_args()
    unknown = parsing_syntax(unknown)

    config = load_config(args.config_filename)
    config = ConfigDict(config)
    config = update_config(config, unknown)
    for attr, value in config.items():
        setattr(args, attr, value)

    args.GPU.use_gpu = True if torch.cuda.is_available() and args.GPU.use_gpu else False
    configure_gpu_environment(args.GPU)
    fix_seed(args.random_seed)

    exp = Exp_Fre(args)

    mae_list, smape_list, rmse_list = [], [], []
    for _ in range(args.itr):
        mae, smape, rmse = exp.test()
        mae_list.append(mae)
        smape_list.append(smape)
        rmse_list.append(rmse)

    mae_list = np.array(mae_list)   # num_exp x num_seq (4: 3 segments + all)
    smape_list = np.array(smape_list)
    rmse_list = np.array(rmse_list)

    seq_len = [(0, 8), (8, 16), (16, 24)]
    print('\n\nFinal Results:')
    for i, (start, end) in enumerate(seq_len):
        print('Evaluation seq {}h-{}h:'.format(start * 3, end * 3))
        print('MAE | mean: {:.4f} +/- {:.4f}'.format(mae_list[:, i].mean(), mae_list[:, i].std()))
        print('SMAPE | mean: {:.4f} +/- {:.4f}'.format(smape_list[:, i].mean(), smape_list[:, i].std()))
        print('RMSE | mean: {:.4f} +/- {:.4f}'.format(rmse_list[:, i].mean(), rmse_list[:, i].std()))
        print()

    print('Evaluation all:')
    print('MAE | mean: {:.4f} +/- {:.4f}'.format(mae_list[:, 3].mean(), mae_list[:, 3].std()))
    print('SMAPE | mean: {:.4f} +/- {:.4f}'.format(smape_list[:, 3].mean(), smape_list[:, 3].std()))
    print('RMSE | mean: {:.4f} +/- {:.4f}'.format(rmse_list[:, 3].mean(), rmse_list[:, 3].std()))
