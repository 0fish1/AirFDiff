import math
import os
import time

import numpy as np
import torch
from torch import optim

from data_loader import data_provider
from model import FreModel
from utils import *



class Exp_Fre:
    def __init__(self, args):
        adj_mx, edge_index, edge_attr, node_attr = load_graph_data(args.data.root_path)
        args.adj_mx = adj_mx
        args.edge_index = edge_index
        args.edge_attr = edge_attr
        args.node_attr = node_attr

        self._log_dir = self._get_log_dir(args) if args.to_log_file else None
        self._logger = get_logger(
            self._log_dir,
            args.model_name,
            'info.log',
            level=args.log_level,
            to_stdout=args.to_stdout,
        )
        args.logger = self._logger

        self.args = args
        self.device = self._acquire_device(args)

        dataset, _ = data_provider(args, 'val')
        args.data.mean_ = dataset.scaler.mean_
        args.data.std_ = dataset.scaler.scale_

        self.model = self._build_model().to(self.device)
        self.num_nodes = adj_mx.shape[0]
        self.seq_len = int(args.model.seq_len)
        self.horizon = int(args.model.horizon)
        self.output_dim = int(args.model.X_dim)
        self.grad_accum_steps = int(getattr(args.train, 'grad_accum_steps', 1))
        self.val_every = int(getattr(args.train, 'val_every', 1))
        self.use_amp = bool(getattr(args.train, 'use_amp', True))
        self.grad_clip = float(getattr(args.train, 'grad_clip', 0.0))
        self.empty_cache_per_step = bool(getattr(args.train, 'empty_cache_per_step', False))

    def _acquire_device(self, args):
        if args.GPU.use_gpu and torch.cuda.is_available():
            device = torch.device(f'cuda:{args.GPU.gpu}')
            print(f'Use GPU: cuda:{args.GPU.gpu}')
            return device
        print('Use CPU')
        return torch.device('cpu')

    def _build_model(self):
        decomp_args = getattr(self.args, 'decomposition', {})
        physics_args = getattr(self.args, 'physics', {})
        lambda_phy = float(getattr(self.args.loss, 'lambda_phy', 0.0))
        model = FreModel(
            adj_mx=self.args.adj_mx,
            edge_index=self.args.edge_index,
            edge_attr=self.args.edge_attr,
            node_attr=self.args.node_attr,
            wind_mean=self.args.data.mean_,
            wind_std=self.args.data.std_,
            num_nodes=int(self.args.num_nodes),
            input_dim=int(self.args.model.input_dim),
            output_dim=int(self.args.model.X_dim),
            horizon=int(self.args.model.horizon),
            rnn_units=int(self.args.model.rnn_units),
            gnn_out=int(self.args.model.gnn_out),
            seq_len=int(self.args.model.seq_len),
            d_model=int(self.args.unet.d_model),
            diff_timesteps=int(self.args.diffusion.T),
            beta_start=float(self.args.diffusion.beta_start),
            beta_end=float(self.args.diffusion.beta_end),
            diff_schedule=self.args.diffusion.schedule,
            ddim_steps=int(self.args.diffusion.ddim_steps),
            ddim_eta=float(self.args.diffusion.ddim_eta),
            train_sampling_requires_grad=bool(
                getattr(self.args.diffusion, 'train_sampling_requires_grad', True)
            ),
            lambda1=float(self.args.loss.lambda1),
            lambda2=float(self.args.loss.lambda2),
            num_down_layers=int(self.args.unet.num_down_layers),
            num_up_layers=int(self.args.unet.num_up_layers),
            num_res_blocks=int(self.args.unet.num_res_blocks),
            decomp_method=decomp_args.get('method', 'precomputed'),
            decomp_kernel_sizes=decomp_args.get('kernel_sizes', (4, 8, 16)),
            decomp_trend_kernel_sizes=decomp_args.get(
                'trend_kernel_sizes',
                decomp_args.get('kernel_sizes', (8, 16, 24)),
            ),
            decomp_init=decomp_args.get('init', 'ema'),
            decomp_pad_mode=decomp_args.get('pad_mode', 'replicate'),
            decomp_target_detach=bool(decomp_args.get('target_detach', True)),
            decomp_daily_period=int(decomp_args.get('daily_period', 8)),
            decomp_periodic_lags=int(decomp_args.get('periodic_lags', 2)),
            decomp_high_freq_cutoff=float(decomp_args.get('high_freq_cutoff', 0.35)),
            decomp_fft_bins=int(decomp_args.get('fft_bins', 64)),
            decomp_freq_reg_weight=float(decomp_args.get('freq_reg_weight', 0.001)),
            decomp_smooth_reg_weight=float(decomp_args.get('smooth_reg_weight', 0.001)),
            decomp_decorrelation_reg_weight=float(
                decomp_args.get('decorrelation_reg_weight', 0.0001)
            ),
            decomp_periodic_reg_weight=float(decomp_args.get('periodic_reg_weight', 0.001)),
            decomp_event_sparsity_reg_weight=float(
                decomp_args.get('event_sparsity_reg_weight', 0.0)
            ),
            physics_enabled=bool(physics_args.get('enabled', False)) and lambda_phy > 0,
            physics_diff_coeff=float(physics_args.get('diff_coeff', 0.1)),
            physics_adv_coeff=float(physics_args.get('adv_coeff', 0.1)),
            device=self.device,
        ).float()
        self._logger.info('Model created')
        self._logger.info('Decomposition method {}'.format(decomp_args.get('method', 'precomputed')))
        self._logger.info(
            'Low-frequency physics regularization {}'.format(
                'enabled' if bool(physics_args.get('enabled', False)) and lambda_phy > 0 else 'disabled'
            )
        )
        self._logger.info('Total trainable parameters {}'.format(count_parameters(model)))
        return model

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.train.lr, eps=1e-8)

    def _select_lr_scheduler(self, optimizer, train_loader):
        if self.args.train.lradj == 'TST':
            steps = math.ceil(len(train_loader) / self.grad_accum_steps)
            steps = max(steps, 1)
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer=optimizer,
                steps_per_epoch=steps,
                pct_start=self.args.train.pct_start,
                epochs=self.args.train.epochs,
                max_lr=self.args.train.lr,
            )
        if self.args.train.lradj == 'MultiStep':
            return torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=self.args.train.steps,
                gamma=self.args.train.lr_decay_ratio,
            )
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )

    @staticmethod
    def _get_log_dir(args):
        log_dir = args.train.get('log_dir')
        if log_dir is None:
            run_id = f'{args.model_name}_{time.strftime("%m-%d-%H-%M-%S")}/'
            log_dir = os.path.join(args.log_base_dir, run_id)
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        return log_dir

    def _prepare_data(self, x, y, y_mask):
        x = x.float()
        y = y.float()
        y_mask = y_mask.float()
        return x.to(self.device), y.to(self.device), y_mask.to(self.device)

    def train(self):
        self._logger.info('Model mode: train')
        self._logger.info('Gradient accumulation steps: {}'.format(self.grad_accum_steps))
        self._logger.info(
            'Effective batch size: {}'.format(self.args.data.batch_size * self.grad_accum_steps)
        )

        train_data, train_loader = self._get_data('train')
        vali_data, vali_loader = self._get_data('val')
        self.inverse_transform = train_data.inverse_transform

        model_save_path = os.path.join(self.args.checkpoints, self.model.setting)
        if not os.path.exists(model_save_path):
            os.makedirs(model_save_path)

        optimizer = self._select_optimizer()
        scaler = torch.amp.GradScaler('cuda') if self.device.type == 'cuda' and self.use_amp else None
        early_stopping = EarlyStopping(
            patience=self.args.train.patience, verbose=True, logger=self._logger
        )
        lr_scheduler = self._select_lr_scheduler(optimizer, train_loader)

        self._logger.info('Start training ...')
        time_now = time.time()
        train_steps = len(train_loader)

        for epoch_num in range(1, self.args.train.epochs + 1):
            self.model.train()
            losses = []
            optimizer.zero_grad()

            for i, (batch_x, batch_y, batch_y_mask) in enumerate(train_loader):
                batch_x, batch_y, batch_y_mask = self._prepare_data(batch_x, batch_y, batch_y_mask)
                use_amp = scaler is not None

                with torch.amp.autocast('cuda', enabled=use_amp):
                    output, loss_gen_low, loss_gen_high, loss_decomp, loss_phy = self.model(
                        batch_x, batch_y, mode='train'
                    )
                    forecast_mask = batch_y_mask[:, :, :, 0]
                    loss_forecast = masked_loss(output, batch_y[:, :, :, 0], MAE, mask=forecast_mask)
                    loss_diff = (
                        self.args.loss.lambda1 * loss_gen_low
                        + self.args.loss.lambda2 * loss_gen_high
                    )
                    loss = (
                        loss_forecast
                        + loss_diff
                        + loss_decomp
                        + float(getattr(self.args.loss, 'lambda_phy', 0.0)) * loss_phy
                    )
                    loss = loss / self.grad_accum_steps

                if not torch.isfinite(loss):
                    self._logger.warning(
                        'Skip non-finite loss at epoch %d iter %d: forecast=%.6f low=%.6f high=%.6f decomp=%.6f phy=%.6f',
                        epoch_num,
                        i + 1,
                        float(loss_forecast.detach().cpu()),
                        float(loss_gen_low.detach().cpu()),
                        float(loss_gen_high.detach().cpu()),
                        float(loss_decomp.detach().cpu()),
                        float(loss_phy.detach().cpu()),
                    )
                    optimizer.zero_grad(set_to_none=True)
                    continue

                losses.append(loss.item() * self.grad_accum_steps)

                if use_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (i + 1) % self.grad_accum_steps == 0 or (i + 1) == train_steps:
                    if use_amp:
                        if self.grad_clip > 0:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        skip_lr_sched = scaler.get_scale() < scale_before
                    else:
                        if self.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                        optimizer.step()
                        skip_lr_sched = False

                    optimizer.zero_grad()

                    if self.args.train.lradj == 'TST' and not skip_lr_sched:
                        lr_scheduler.step()

                del output, loss, batch_x, batch_y, batch_y_mask
                if self.device.type == 'cuda' and self.empty_cache_per_step:
                    torch.cuda.empty_cache()

            if epoch_num % self.val_every == 0:
                val_loss = self.vali(vali_data, vali_loader)
            else:
                val_loss = float('nan')

            speed = (time.time() - time_now) / max(len(losses), 1)
            left_time = speed * ((self.args.train.epochs - epoch_num) * train_steps)
            self._logger.info(
                'Epoch [{}/{}] train_loss: {:.4f}, val_loss: {:.4f}, lr: {:.6f}'.format(
                    epoch_num,
                    self.args.train.epochs,
                    np.mean(losses),
                    val_loss,
                    optimizer.param_groups[0]['lr'],
                )
            )
            self._logger.info('speed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
            time_now = time.time()

            if self.args.train.lradj == 'MultiStep':
                lr_scheduler.step()
            elif self.args.train.lradj != 'TST' and not np.isnan(val_loss):
                lr_scheduler.step(val_loss)

            if not np.isnan(val_loss):
                early_stopping(val_loss, self.model, model_save_path)
                if early_stopping.early_stop:
                    print('Early stopping')
                    break

            self._logger.info('---' * 30)


    def vali(self, vali_data, vali_loader):
        with torch.no_grad():
            self.model.eval()
            preds = []
            truths = []
            masks = []

            for x, gt, gt_mask in vali_loader:
                x, gt, gt_mask = self._prepare_data(x, gt, gt_mask)
                use_amp = self.device.type == 'cuda'
                with torch.amp.autocast('cuda', enabled=use_amp):
                    output = self.model(x, mode='test')

                preds.append(output.cpu())
                truths.append(gt[:, :, :, 0].cpu())
                masks.append(gt_mask[:, :, :, 0].cpu())

            truths = torch.cat(truths, dim=0)
            preds = torch.cat(preds, dim=0)
            masks = torch.cat(masks, dim=0)

            truths_real = vali_data.inverse_transform(truths)
            preds_real = vali_data.inverse_transform(preds)
            val_loss = masked_loss(preds_real, truths_real, MAE, mask=masks)

            truths_real = truths_real.permute(1, 0, 2) if truths_real.dim() == 3 else truths_real
            preds_real = preds_real.permute(1, 0, 2) if preds_real.dim() == 3 else preds_real
            masks = masks.permute(1, 0, 2) if masks.dim() == 3 else masks

            mae, smape, rmse = compute_all_metrics(preds_real, truths_real, mask=masks)
            self._logger.info(
                'Evaluation: - mae - {:.4f} - smape - {:.4f} - rmse - {:.4f}'.format(
                    mae, smape, rmse
                )
            )
            return val_loss.item()

    def test(self):
        self._logger.info('Model mode: test')
        test_data, test_loader = self._get_data('test')

        model_path = os.path.join(self.args.checkpoints, self.model.setting, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))

        with torch.no_grad():
            self.model.eval()
            preds = []
            truths = []
            masks = []

            for x, gt, gt_mask in test_loader:
                x, gt, gt_mask = self._prepare_data(x, gt, gt_mask)
                use_amp = self.device.type == 'cuda'
                with torch.amp.autocast('cuda', enabled=use_amp):
                    output = self.model(x, mode='test')

                preds.append(output.cpu())
                truths.append(gt[:, :, :, 0].cpu())
                masks.append(gt_mask[:, :, :, 0].cpu())

            truths = torch.cat(truths, dim=0)
            preds = torch.cat(preds, dim=0)
            masks = torch.cat(masks, dim=0)

            truths = test_data.inverse_transform(truths)
            preds = test_data.inverse_transform(preds)

            truths = truths.permute(1, 0, 2) if truths.dim() == 3 else truths
            preds = preds.permute(1, 0, 2) if preds.dim() == 3 else preds
            masks = masks.permute(1, 0, 2) if masks.dim() == 3 else masks

            all_mae, all_smape, all_rmse = [], [], []
            assert self.horizon == 24
            for i in range(0, self.horizon, 8):
                pred = preds[i: i + 8]
                truth = truths[i: i + 8]
                mask = masks[i: i + 8]
                mae, smape, rmse = compute_all_metrics(pred, truth, mask=mask)
                all_mae.append(mae)
                all_smape.append(smape)
                all_rmse.append(rmse)
                self._logger.info(
                    'Evaluation {}h-{}h: - mae - {:.4f} - smape - {:.4f} - rmse - {:.4f}'.format(
                        i * 3, (i + 8) * 3, mae, smape, rmse
                    )
                )

            mae, smape, rmse = compute_all_metrics(preds, truths, mask=masks)
            all_mae.append(mae)
            all_smape.append(smape)
            all_rmse.append(rmse)
            self._logger.info(
                'Evaluation all: - mae - {:.4f} - smape - {:.4f} - rmse - {:.4f}'.format(
                    mae, smape, rmse
                )
            )
            return all_mae, all_smape, all_rmse
