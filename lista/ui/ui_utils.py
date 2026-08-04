import importlib.util
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import yaml

CURRENT_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils import (  # noqa: E402
    LISTANetwork,
    build_convolution_matrix,
    build_ista_initialization,
    save_signal_comparison_plot,
)

ISTA_FNS_PATH = os.path.abspath(os.path.join(PROJECT_ROOT, '..', 'ista', 'ista_fns', 'script.py'))
ista_fns_spec = importlib.util.spec_from_file_location('ista_fns_script', ISTA_FNS_PATH)
ista_fns_module = importlib.util.module_from_spec(ista_fns_spec)
assert ista_fns_spec is not None and ista_fns_spec.loader is not None
ista_fns_spec.loader.exec_module(ista_fns_module)

convt = ista_fns_module.convt
ista_fns = ista_fns_module.ista_fns

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 420
CANVAS_LEFT = 70
CANVAS_RIGHT = 25
CANVAS_TOP = 40
CANVAS_BOTTOM = 55
CANVAS_X_MIN = 0
CANVAS_X_MAX = 99
CANVAS_Y_MIN = -2.0
CANVAS_Y_MAX = 2.0


def _load_font(size=16):
    try:
        return ImageFont.truetype('arial.ttf', size=size)
    except Exception:
        return ImageFont.load_default()


def _data_to_canvas(x_value, y_value):
    plot_width = CANVAS_WIDTH - CANVAS_LEFT - CANVAS_RIGHT
    plot_height = CANVAS_HEIGHT - CANVAS_TOP - CANVAS_BOTTOM
    x_pixel = CANVAS_LEFT + (x_value - CANVAS_X_MIN) / (CANVAS_X_MAX - CANVAS_X_MIN) * plot_width
    y_pixel = CANVAS_TOP + (CANVAS_Y_MAX - y_value) / (CANVAS_Y_MAX - CANVAS_Y_MIN) * plot_height
    return x_pixel, y_pixel


def points_to_signal(points, signal_length=100):
    x_signal = np.zeros(signal_length, dtype=np.float32)
    for x_value, y_value in points.items():
        if 0 <= int(x_value) < signal_length:
            x_signal[int(x_value)] = float(np.clip(y_value, CANVAS_Y_MIN, CANVAS_Y_MAX))
    return x_signal


def random_signal_points(seed, max_points=10):
    rng = np.random.default_rng(int(seed))
    point_count = int(rng.integers(1, max_points + 1))
    positions = rng.choice(np.arange(CANVAS_X_MIN, CANVAS_X_MAX + 1), size=point_count, replace=False)
    amplitudes = rng.uniform(CANVAS_Y_MIN, CANVAS_Y_MAX, size=point_count)
    return {int(position): float(amplitude) for position, amplitude in zip(positions, amplitudes, strict=False)}


def render_signal_canvas(points, title, observed_signal=None):
    image = Image.new('RGB', (CANVAS_WIDTH, CANVAS_HEIGHT), color='white')
    draw = ImageDraw.Draw(image)
    font = _load_font(16)
    small_font = _load_font(12)

    plot_left = CANVAS_LEFT
    plot_top = CANVAS_TOP
    plot_right = CANVAS_WIDTH - CANVAS_RIGHT
    plot_bottom = CANVAS_HEIGHT - CANVAS_BOTTOM

    draw.rectangle([plot_left, plot_top, plot_right, plot_bottom], outline='#334155', width=2)

    for tick in range(0, 101, 10):
        x_pixel, _ = _data_to_canvas(tick, CANVAS_Y_MIN)
        draw.line([(x_pixel, plot_top), (x_pixel, plot_bottom)], fill='#e2e8f0', width=1)
        draw.text((x_pixel - 8, plot_bottom + 8), str(tick), fill='#334155', font=small_font)

    for tick in [-2, -1, 0, 1, 2]:
        _, y_pixel = _data_to_canvas(CANVAS_X_MIN, tick)
        draw.line([(plot_left, y_pixel), (plot_right, y_pixel)], fill='#e2e8f0', width=1)
        draw.text((12, y_pixel - 8), f'{tick:g}', fill='#334155', font=small_font)

    zero_y = _data_to_canvas(CANVAS_X_MIN, 0)[1]
    draw.line([(plot_left, zero_y), (plot_right, zero_y)], fill='#94a3b8', width=2)

    title_text = title
    draw.text((plot_left, 10), title_text, fill='#0f172a', font=font)
    draw.text((CANVAS_WIDTH - 160, CANVAS_HEIGHT - 24), 'x: 0..99', fill='#475569', font=small_font)
    draw.text((18, 18), 'y', fill='#475569', font=small_font)

    source_signal = observed_signal if observed_signal is not None else points_to_signal(points)
    color = '#0f172a' if observed_signal is None else '#1d4ed8'

    for index, value in enumerate(source_signal):
        if abs(float(value)) < 1e-6:
            continue
        x_pixel, y_pixel = _data_to_canvas(index, float(value))
        draw.line([(x_pixel, zero_y), (x_pixel, y_pixel)], fill=color, width=3)
        draw.ellipse([(x_pixel - 5, y_pixel - 5), (x_pixel + 5, y_pixel + 5)], fill=color, outline=color)

    if observed_signal is None:
        for x_value, y_value in points.items():
            x_pixel, y_pixel = _data_to_canvas(float(x_value), float(y_value))
            draw.ellipse([(x_pixel - 7, y_pixel - 7), (x_pixel + 7, y_pixel + 7)], outline='#ef4444', width=2)

    return image


def load_project_assets():
    config_path = os.path.join(PROJECT_ROOT, 'config.yaml')
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    pd = cfg['prepare_data']
    tr = cfg['train']

    n_dim = int(pd['N'])
    h = np.asarray(pd['h'], dtype=float)
    h = h / h.sum()
    h_matrix = build_convolution_matrix(pd['h'], n_dim)
    ny_dim = h_matrix.shape[0]

    lambda_param = float(tr.get('lambda_param', 0.1))
    alpha = float(tr.get('alpha', 1.5))
    num_layers = int(tr.get('num_layers', 6))
    b_init, s_init, t_init = build_ista_initialization(h_matrix, lambda_param, alpha)

    checkpoint_dir = os.path.join(PROJECT_ROOT, tr.get('checkpoint_dir', 'checkpoints'))
    checkpoint_file = tr.get('checkpoint_file', 'lista_checkpoint.pth')
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found at {checkpoint_path}. Run lista/2_train_lista.py first.')

    model = LISTANetwork(
        x_dim=n_dim,
        y_dim=ny_dim,
        B_init=b_init,
        S_init=s_init,
        T_init=t_init,
        num_layers=num_layers,
    )

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    return {
        'config': cfg,
        'prepare_data': pd,
        'train': tr,
        'n_dim': n_dim,
        'ny_dim': ny_dim,
        'h': h,
        'h_matrix': h_matrix,
        'alpha': alpha,
        'lambda_param': lambda_param,
        'num_layers': num_layers,
        'checkpoint_path': checkpoint_path,
        'device': device,
        'model': model,
    }


def save_signal_plot(x_true, y_obs, x_ista, x_lista, output_path, noise_std, sparsity, ista_time=None, lista_time=None):
    title_suffix = f'noise={float(noise_std):.3f}, sparsity={int(sparsity)}'
    save_signal_comparison_plot(
        x_true,
        y_obs,
        x_ista,
        x_lista,
        output_path,
        title_suffix=title_suffix,
        ista_time=ista_time,
        lista_time=lista_time,
    )


def reconstruct_with_latency(x_true, assets, noise_std, seed, ista_tol=1e-5, ista_max_iters=5000):
    import time

    rng = np.random.default_rng(int(seed))
    y_clean = assets['h_matrix'] @ x_true
    y_obs = y_clean + rng.normal(0.0, float(noise_std), size=y_clean.shape).astype(np.float32)

    h = np.asarray(assets['h'], dtype=float)
    h = h / h.sum()
    H_func = lambda x: np.convolve(h, x)
    Ht_func = lambda g: convt(h, g)

    start = time.perf_counter()
    x_ista, _ = ista_fns(
        y_obs,
        H_func,
        Ht_func,
        None,
        assets['alpha'],
        ista_max_iters,
        tol=ista_tol,
        noise_std=float(noise_std),
    )
    ista_time = time.perf_counter() - start

    with torch.no_grad():
        y_tensor = torch.tensor(y_obs, dtype=torch.float32).unsqueeze(0).to(assets['device'])
        start = time.perf_counter()
        x_lista = assets['model'](y_tensor).squeeze(0).cpu().numpy()
        lista_time = time.perf_counter() - start

    return y_obs, x_ista, x_lista, ista_time, lista_time