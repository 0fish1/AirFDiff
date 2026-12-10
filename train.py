import argparse
import torch

from utils import fix_seed, load_config, ConfigDict, parsing_syntax, update_config
from trainer import Exp_Fre


def configure_gpu_environment(gpu_args):
    gpu_args.use_multi_gpu = False
    gpu_args.gpu = int(gpu_args.gpu)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AirFDiff training')

    parser.add_argument('--config_filename', type=str, default='./configs/knowair.yaml',
                        help='Configuration yaml file')
    parser.add_argument('--itr', type=int, default=1, help='Number of experiments.')
    parser.add_argument('--random_seed', type=int, default=2024, help='Random seed.')
    parser.add_argument('--des', type=str, default='1', help='description of experiment.')
    parser.add_argument('--num_nodes', type=int, default=184, help='num_nodes')
    parser.add_argument('--model_name', type=str, default='AirFDiff', help='model name')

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

    for exp_idx in range(args.itr):
        args.exp_idx = exp_idx
        if args.to_stdout:
            print('\nNo%d experiment ~~~' % exp_idx)

        exp = Exp_Fre(args)
        exp.train()
        torch.cuda.empty_cache()
