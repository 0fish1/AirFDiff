# AirFDiff

PyTorch implementation accompanying the paper accepted at AAAI 2027
**AirFDiff: Frequency-Aware Timestep Assignment in Conditional Diffusion for Air Quality Forecasting**.

## Repository layout

```text
AirFDiff/
|-- configs/
|   |-- knowair.yaml
|   |-- beijing1718.yaml
|   `-- shanghai.yaml
|-- data_loader.py
|-- frequency_decomp.py
|-- graph_module.py
|-- diffusion.py
|-- unet.py
|-- model.py
|-- trainer.py
|-- train.py
|-- test.py
|-- utils.py
|-- requirements.txt
`-- LICENSE
```

The internal class names `FreModel` and `Exp_Fre` are retained from the experiment implementation. They implement the complete AirFDiff model.

## Environment

The reference environment uses Python 3.9.13.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Datasets

Download the data from the original public sources:

- **KnowAir (default; PM2.5-GNN):**
  https://github.com/shuowang-ai/PM2.5-GNN
- **Beijing air quality (KDD Cup 2018):**
  https://www.biendata.xyz/competition/kdd_2018/
- **Shanghai:** CNEMC PM2.5 data from the [Xiaolei Wang archive](https://quotsoft.net/air/#archive) and meteorological data from [Meteomanz](https://www.meteomanz.com/).

## Training

Run from the `AirFDiff` directory. KnowAir is used by default:

```bash
python train.py
```

The explicit command is:

```bash
python train.py --config_filename ./configs/knowair.yaml
```

Other included configurations can be selected with:

```bash
python train.py --config_filename ./configs/beijing1718.yaml
python train.py --config_filename ./configs/shanghai.yaml
```

## Evaluation

After training with the selected configuration, run:

```bash
python test.py --config_filename ./configs/knowair.yaml
```

## License and citation

The source code is released under the MIT License. Citation and author metadata will be updated with the final publication information.
