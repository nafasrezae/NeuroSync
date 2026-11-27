from pathlib import Path
import yaml


def load_config(path):
    path = Path(path).expanduser().resolve()
    with path.open(encoding='utf8') as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError('Config must contain a YAML mapping')
    for key in ('dataset_dir', 'output_dir'):
        raw = Path(str(cfg[key])).expanduser()
        # config.yaml will be installed in project_root/preprocessing/
        # but paths always resolve relative to project root.
        cfg[key] = raw
    if not (0 < cfg['final_highpass_hz'] < cfg['final_lowpass_hz']):
        raise ValueError('Bad final filter cutoff')
    if cfg['ica_lowpass_hz'] >= cfg['resample_hz'] / 2:
        raise ValueError('ICA lowpass must be lower than resample Nyquist')
    if cfg['window_stride_seconds'] > cfg['window_seconds']:
        raise ValueError('Stride must be <= window width')
    return cfg


def paths_from_config(cfg, project_root):
    root = Path(project_root).expanduser().resolve()
    dataset = cfg['dataset_dir']
    output = cfg['output_dir']
    if not dataset.is_absolute():
        dataset = root / dataset
    if not output.is_absolute():
        output = root / output
    return dataset.resolve(), output.resolve()
