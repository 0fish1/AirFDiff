import os
import warnings
from typing import List, Union

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings(
    'ignore',
    message=r"Pandas requires version .* of 'numexpr'.*",
    category=UserWarning,
)
warnings.filterwarnings(
    'ignore',
    message=r"Pandas requires version .* of 'bottleneck'.*",
    category=UserWarning,
)


CHINESE_HOLIDAYS = {
    2014: [
        '01-01',
        '01-31', '02-01', '02-02', '02-03', '02-04', '02-05', '02-06',
        '04-05', '04-06', '04-07',
        '05-01', '05-02', '05-03',
        '05-31', '06-01', '06-02',
        '09-06', '09-07', '09-08',
        '10-01', '10-02', '10-03', '10-04', '10-05', '10-06', '10-07',
    ],
    2015: [
        '01-01', '01-02', '01-03',
        '02-18', '02-19', '02-20', '02-21', '02-22', '02-23', '02-24',
        '04-04', '04-05', '04-06',
        '05-01', '05-02', '05-03',
        '06-20', '06-21', '06-22',
        '09-26', '09-27',
        '10-01', '10-02', '10-03', '10-04', '10-05', '10-06', '10-07',
    ],
    2016: [
        '01-01', '01-02', '01-03',
        '02-07', '02-08', '02-09', '02-10', '02-11', '02-12', '02-13',
        '04-02', '04-03', '04-04',
        '05-01', '05-02',
        '06-09', '06-10', '06-11',
        '09-15', '09-16', '09-17',
        '10-01', '10-02', '10-03', '10-04', '10-05', '10-06', '10-07',
    ],
    2017: [
        '01-01', '01-02',
        '01-27', '01-28', '01-29', '01-30', '01-31', '02-01', '02-02',
        '04-02', '04-03', '04-04',
        '05-01', '05-02', '05-03',
        '05-28', '05-29', '05-30',
        '10-01', '10-02', '10-03', '10-04', '10-05', '10-06', '10-07', '10-08',
    ],
    2018: [
        '01-01',
        '02-15', '02-16', '02-17', '02-18', '02-19', '02-20', '02-21',
        '04-05', '04-06', '04-07',
        '05-01', '05-02', '05-03',
        '06-16', '06-17', '06-18',
        '09-22', '09-23', '09-24',
        '10-01', '10-02', '10-03', '10-04', '10-05', '10-06', '10-07',
    ],
}


def is_holiday(date):
    date_str = date.strftime('%m-%d')
    year = date.year
    holidays = CHINESE_HOLIDAYS.get(year, [])
    return date_str in holidays


class _Dataset_CausalMAMixin:
    split_ratios = (0.5, 0.75)
    use_time_index_file = False
    drop_missing_for_scaler = False
    skip_missing_windows = False

    def __init__(
        self,
        root_path,
        flag='train',
        seq_len=24,
        pred_len=24,
        freq='3h',
        scale=True,
        embed=0,
        trend_window=8,
        normalized_col: Union[str, List[int]] = 'default',
    ):
        self.normalized_col = np.arange(0, 8) if normalized_col == 'default' else normalized_col
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.window_size = seq_len + pred_len
        self.freq = freq.lower()
        self.scale = scale
        self.embed = embed
        self.trend_window = int(trend_window)
        self.split_ratios = tuple(self.split_ratios)
        self.scaler = StandardScaler() if scale else None

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.root_path = root_path
        self.station_info = pd.read_csv(os.path.join(self.root_path, 'station.csv'))
        self.stations_npy = os.path.join(self.root_path, 'KnowAir.npy')

        metero_var = [
            '100m_u_component_of_wind', '100m_v_component_of_wind',
            '2m_dewpoint_temperature', '2m_temperature', 'boundary_layer_height',
            'k_index', 'relative_humidity+950', 'relative_humidity+975',
            'specific_humidity+950', 'surface_pressure', 'temperature+925',
            'temperature+950', 'total_precipitation', 'u_component_of_wind+950',
            'v_component_of_wind+950', 'vertical_velocity+950', 'vorticity+950',
        ]
        metero_use = [
            '2m_temperature',
            'surface_pressure',
            'relative_humidity+950',
            '100m_u_component_of_wind',
            '100m_v_component_of_wind',
        ]
        self.metero_idx = [metero_var.index(var) for var in metero_use]
        time_index_path = os.path.join(self.root_path, 'time_index.csv')
        if self.use_time_index_file and os.path.exists(time_index_path):
            self.time_idx = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(time_index_path)['time']))
        else:
            self.time_idx = pd.date_range(
                start='2015-01-01',
                end='2018-12-31 21:00',
                freq=self.freq,
            )

        self.__process_raw_data__()
        if self.use_time_index_file and len(self.time_idx) != len(self.pm25):
            raise ValueError(
                f'time_index length {len(self.time_idx)} does not match data length {len(self.pm25)}'
            )
        self.__read_data__()

    def __process_raw_data__(self):
        raw_data = np.load(self.stations_npy)
        self.pm25 = raw_data[:, :, -1:]       # (T_total, N, 1)
        self.feature = raw_data[:, :, :-1]
        self.feature = self.feature[:, :, self.metero_idx]

        u = self.feature[:, :, -2]
        v = self.feature[:, :, -1]
        speed = np.sqrt(u ** 2 + v ** 2) * 3.6
        direc = np.arctan2(v, u) * 180 / np.pi
        direc = (direc + 360) % 360
        self.feature[:, :, -2] = speed
        self.feature[:, :, -1] = direc

        pm25_2d = self.pm25.squeeze(-1)
        self.pm25_finite_mask = np.isfinite(pm25_2d)
        self.pm25_valid_mask = self.pm25_finite_mask & (pm25_2d > 1e-4)

        # Trend/residual components are built later for each split with a causal filter.

    def _causal_ma_on_split(self, pm25_split, valid_mask):
        """Build trend/residual components with only current and past PM2.5 values."""
        values = np.asarray(pm25_split, dtype=np.float32)
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(values)
        clean = np.where(valid, values, 0.0).astype(np.float64)

        padded_sum = np.concatenate(
            [np.zeros((1, clean.shape[1]), dtype=np.float64), np.cumsum(clean, axis=0)],
            axis=0,
        )
        padded_count = np.concatenate(
            [
                np.zeros((1, clean.shape[1]), dtype=np.float64),
                np.cumsum(valid.astype(np.float64), axis=0),
            ],
            axis=0,
        )

        end = np.arange(1, values.shape[0] + 1)
        start = np.maximum(0, end - self.trend_window)
        window_sum = padded_sum[end] - padded_sum[start]
        window_count = padded_count[end] - padded_count[start]

        trend = np.divide(
            window_sum,
            np.maximum(window_count, 1.0),
            out=np.zeros_like(window_sum, dtype=np.float64),
            where=window_count > 0,
        ).astype(np.float32)
        source = np.where(valid, values, trend).astype(np.float32)
        residual = source - trend
        return trend, residual.astype(np.float32)

    def __read_data__(self):
        T_total = len(self.pm25)
        train_end_ratio, val_end_ratio = self.split_ratios
        train_end = int(T_total * train_end_ratio)
        val_end = int(T_total * val_end_ratio)
        border1s = [0, train_end, val_end]
        border2s = [train_end, val_end, T_total]
        self.train_border = (border1s[0], border2s[0])
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        # Current split data.
        pm25_split = self.pm25[border1:border2].squeeze(-1)     # (T_split, N)
        feature_split = self.feature[border1:border2]            # (T_split, N, D_feat)
        self.finite_mask = self.pm25_finite_mask[border1:border2].copy()
        self.valid_mask = self.pm25_valid_mask[border1:border2].copy()

        # Causal trend/residual decomposition. Each timestamp uses only current/past PM2.5.
        pm25_low, pm25_high = self._causal_ma_on_split(pm25_split, self.valid_mask)

        # Assemble split data while preserving the feature order expected by model.py.
        self.data = np.concatenate(
            [
                self.pm25[border1:border2],                # (T, N, 1)
                pm25_low[:, :, np.newaxis],                # causal trend, (T, N, 1)
                pm25_high[:, :, np.newaxis],               # causal residual, (T, N, 1)
                feature_split,                             # (T, N, D_feat)
            ],
            axis=-1,
        )

        if self.embed:
            self.time_info = self.cal_time_info(self.time_idx[border1:border2]).values

        if self.scale:
            if self.set_type == 0:
                train_data = self.data
            else:
                train_b1, train_b2 = self.train_border
                pm25_train = self.pm25[train_b1:train_b2].squeeze(-1)
                valid_train = self.pm25_valid_mask[train_b1:train_b2]
                train_low, train_high = self._causal_ma_on_split(pm25_train, valid_train)
                train_data = np.concatenate(
                    [
                        self.pm25[train_b1:train_b2],
                        train_low[:, :, np.newaxis],
                        train_high[:, :, np.newaxis],
                        self.feature[train_b1:train_b2],
                    ],
                    axis=-1,
                )

            T, N, D = self.data.shape
            train_for_scaler = train_data.reshape(-1, D)[:, self.normalized_col]
            if self.drop_missing_for_scaler:
                train_for_scaler = train_for_scaler[np.isfinite(train_for_scaler).all(axis=1)]
                if train_for_scaler.size == 0:
                    raise ValueError('No finite training rows are available for scaling.')
            self.scaler.fit(train_for_scaler)
            self.data = self.data.reshape(-1, D)
            self.data[:, self.normalized_col] = self.scaler.transform(self.data[:, self.normalized_col])
            self.data = self.data.reshape(T, N, D)
        if self.skip_missing_windows:
            self.valid_indices = self._get_valid_indices()

    def _get_valid_indices(self):
        missing_by_time = ~self.finite_mask.all(axis=1)
        valid_indices = []
        start = 0
        while start + self.window_size <= len(self.data):
            if not missing_by_time[start:start + self.window_size].any():
                valid_indices.append(start)
            start += 1
        return valid_indices

    def cal_time_info(self, time_idx):
        time_info = pd.DataFrame(
            {
                'time': time_idx,
                'hour_of_day': time_idx.hour,
                'day_of_week': time_idx.dayofweek,
                'day_of_month': time_idx.day - 1,
                'month_of_year': time_idx.month - 1,
            }
        )
        time_info['is_holiday'] = [1 if is_holiday(d) else 0 for d in time_idx]
        time_info.set_index('time', inplace=True)
        return time_info

    def __len__(self):
        if self.skip_missing_windows:
            return len(self.valid_indices)
        return len(self.data) - self.window_size + 1

    def __getitem__(self, idx):
        x_start = self.valid_indices[idx] if self.skip_missing_windows else idx
        x_end = x_start + self.seq_len
        y_start = x_start + self.seq_len
        y_end = y_start + self.pred_len

        seq_x = self.data[x_start:x_end]
        seq_y = self.data[y_start:y_end]
        seq_y_mask = self.valid_mask[y_start:y_end][..., np.newaxis].astype(np.float32)

        if self.embed:
            seq_x_time_info = self.time_info[x_start:x_end]
            seq_x_time_info = np.expand_dims(seq_x_time_info, axis=1).repeat(seq_x.shape[1], axis=1)
            seq_x = np.concatenate([seq_x, seq_x_time_info], axis=2)

            seq_y_time_info = self.time_info[y_start:y_end]
            seq_y_time_info = np.expand_dims(seq_y_time_info, axis=1).repeat(seq_x.shape[1], axis=1)
            seq_y = np.concatenate([seq_y, seq_y_time_info], axis=2)

        return seq_x, seq_y, seq_y_mask

    def inverse_transform(self, data):
        assert self.scale is True
        pm25_mean = self.scaler.mean_[0]
        pm25_std = self.scaler.scale_[0]
        return (data * pm25_std) + pm25_mean


class Dataset_KnowAir(_Dataset_CausalMAMixin, Dataset):
    split_ratios = (0.5, 0.75)


class Dataset_Beijing1718(_Dataset_CausalMAMixin, Dataset):
    split_ratios = (0.7, 0.8)
    use_time_index_file = True
    drop_missing_for_scaler = True
    skip_missing_windows = True


class Dataset_Shanghai(_Dataset_CausalMAMixin, Dataset):
    split_ratios = (0.7, 0.8)
    use_time_index_file = True
    drop_missing_for_scaler = True
    skip_missing_windows = True


def data_provider(args, flag):
    data_args = args.data
    model_args = args.model
    decomp_args = getattr(args, 'decomposition', {})
    data_dict = {
        'KnowAir': Dataset_KnowAir,
        'Beijing1718': Dataset_Beijing1718,
        'Shanghai': Dataset_Shanghai,
    }
    Data = data_dict[data_args.data_name]

    if flag == 'train':
        shuffle_flag = True
        drop_last = True
    else:
        shuffle_flag = False
        drop_last = False

    data_set = Data(
        root_path=data_args.root_path,
        flag=flag,
        seq_len=model_args.seq_len,
        pred_len=model_args.horizon,
        freq=data_args.interval,
        embed=data_args.embed,
        trend_window=decomp_args.get('trend_window', data_args.get('trend_window', 8)),
        scale=True,
        normalized_col=data_args.normalized_columns,
    )
    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=data_args.batch_size,
        shuffle=shuffle_flag,
        num_workers=data_args.num_workers,
        drop_last=drop_last,
        pin_memory=bool(args.GPU.use_gpu),
        persistent_workers=bool(data_args.num_workers > 0),
    )
    return data_set, data_loader
