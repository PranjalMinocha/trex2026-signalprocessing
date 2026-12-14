"""Export the existing trained LISTA checkpoint and Python parity fixtures.

Configuration comes from lista/config.yaml; no command-line arguments.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

FAMILY = Path(__file__).resolve().parent
sys.path.insert(0, str(FAMILY))
from utils import LISTANetwork, build_convolution_matrix, build_ista_initialization


def main():
    cfg = yaml.safe_load((FAMILY / 'config.yaml').read_text())
    pd, tr = cfg['prepare_data'], cfg['train']
    checkpoint = FAMILY / tr['checkpoint_dir'] / tr['checkpoint_file']
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict']
    n = int(pd['N'])
    h_matrix = build_convolution_matrix(pd['h'], n)
    b, s, threshold = build_ista_initialization(h_matrix, tr['lambda_param'], tr['alpha'])
    network = LISTANetwork(n, h_matrix.shape[0], b, s, threshold, tr['num_layers'])
    network.load_state_dict(state, strict=True)
    network.eval()
    output = FAMILY / 'web'
    output.mkdir(exist_ok=True)
    chunks = []
    for layer in network.layers:
        chunks.extend([layer.B.weight.detach().numpy().ravel(), layer.S.weight.detach().numpy().ravel(), np.array([layer.thr.item()])])
    binary = np.concatenate(chunks).astype('<f4').tobytes()
    (output / 'model.bin').write_bytes(binary)
    model = {
        'format': 'little-endian float32: per layer B row-major, S row-major, scalar threshold',
        'n': n, 'observedLength': h_matrix.shape[0], 'layers': len(network.layers),
        'h': (np.array(pd['h']) / np.sum(pd['h'])).tolist(),
        'alpha': float(tr['alpha']), 'trainingNoiseRange': pd['noise_std_range'],
        'trainingMagnitudeRange': pd['magnitude_range'], 'trainingMaxSpikes': pd['nonzero_max'],
        'modelSha256': hashlib.sha256(binary).hexdigest(),
        'checkpointSha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    (output / 'model.json').write_text(json.dumps(model, indent=2) + '\n')
    spec = importlib.util.spec_from_file_location('shared_ista', FAMILY.parent / 'ista/ista_fns/script.py')
    shared_ista = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared_ista)
    h = np.array(model['h'])
    rng = np.random.default_rng(42)
    fixtures = []
    for sigma, spikes in [(0, 0), (0, 1), (.03, 5), (.1, 10), (.2, 8), (.03, 3)]:
        x = np.zeros(n)
        positions = rng.choice(n, size=spikes, replace=False)
        x[positions] = rng.uniform(-2, 2, size=spikes)
        y = (h_matrix @ x + rng.normal(0, sigma, h_matrix.shape[0])).astype(np.float32)
        with torch.no_grad():
            lista = network(torch.from_numpy(y).unsqueeze(0)).squeeze().numpy()
        ista, objective, iterations = shared_ista.ista_fns(y, lambda z: np.convolve(h, z), lambda z: shared_ista.convt(h, z), None, model['alpha'], 1000, tol=1e-5, noise_std=sigma, return_iters=True)
        fixtures.append({'sigma': sigma, 'x': x.tolist(), 'y': y.tolist(), 'lista': lista.tolist(), 'ista': ista.tolist(), 'iterations': iterations})
    (output / 'reference.json').write_text(json.dumps(fixtures, separators=(',', ':')) + '\n')
    print(f'Exported {len(network.layers)} trained layers, {len(binary):,} bytes, {len(fixtures)} reference cases.')


if __name__ == '__main__':
    main()
