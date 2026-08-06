import os
import sys

import numpy as np
import streamlit as st

CURRENT_DIR = os.path.dirname(__file__)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from ui_utils import (  # noqa: E402
    CANVAS_X_MAX,
    CANVAS_X_MIN,
    CANVAS_Y_MAX,
    CANVAS_Y_MIN,
    load_project_assets,
    points_to_signal,
    random_signal_points,
    reconstruct_with_latency,
    render_signal_canvas,
    save_signal_plot,
)

st.set_page_config(page_title='TREx LISTA UI', layout='wide')

DEFAULT_NOISE_STD = 0.03
MAX_POINTS = 10
SIGNAL_LENGTH = 100


def _reset_point_widget_keys():
    stale_keys = [
        key
        for key in st.session_state
        if key.startswith(('point_use_', 'point_x_', 'point_y_'))
    ]
    for key in stale_keys:
        del st.session_state[key]
    st.session_state.point_table_version += 1


@st.cache_resource
def get_assets():
    return load_project_assets()


assets = get_assets()

st.title('TREx LISTA Interactive Signal Editor')
st.write(
    'Use the controls to place up to 10 spikes on a signal canvas, create the observed signal, '
    'and compare LISTA against ISTA with measured latency.'
)

if 'observed_signal' not in st.session_state:
    st.session_state.observed_signal = None

if 'last_x_true' not in st.session_state:
    st.session_state.last_x_true = None

if 'last_y_obs' not in st.session_state:
    st.session_state.last_y_obs = None

if 'last_x_ista' not in st.session_state:
    st.session_state.last_x_ista = None

if 'last_x_lista' not in st.session_state:
    st.session_state.last_x_lista = None

if 'last_ista_time' not in st.session_state:
    st.session_state.last_ista_time = None

if 'last_lista_time' not in st.session_state:
    st.session_state.last_lista_time = None

if 'last_ista_mse' not in st.session_state:
    st.session_state.last_ista_mse = None

if 'last_lista_mse' not in st.session_state:
    st.session_state.last_lista_mse = None

if 'last_plot_path' not in st.session_state:
    st.session_state.last_plot_path = None

if 'randomize_click_count' not in st.session_state:
    st.session_state.randomize_click_count = 0

if 'point_table_version' not in st.session_state:
    st.session_state.point_table_version = 0

if 'point_table' not in st.session_state:
    st.session_state.point_table = [
        {'active': True, 'x': 12, 'y': -1.25},
        {'active': True, 'x': 25, 'y': 1.18},
        {'active': True, 'x': 41, 'y': -1.55},
        {'active': True, 'x': 68, 'y': 1.88},
        {'active': False, 'x': 0, 'y': 0.0},
        {'active': False, 'x': 0, 'y': 0.0},
        {'active': False, 'x': 0, 'y': 0.0},
        {'active': False, 'x': 0, 'y': 0.0},
        {'active': False, 'x': 0, 'y': 0.0},
        {'active': False, 'x': 0, 'y': 0.0},
    ]

sidebar = st.sidebar
sidebar.header('Controls')
noise_std = sidebar.slider('Noise std', 0.0, 0.1, DEFAULT_NOISE_STD, 0.005)
seed = sidebar.number_input('Random seed', min_value=0, max_value=100000, value=42, step=1)

left_col, right_col = st.columns([1.35, 1])

with left_col:
    st.subheader('Signal Editor')
    st.caption('Edit up to 10 points. Use the table to set x positions and amplitudes, then generate the observed signal.')

    row_header = st.columns([0.7, 1, 1])
    row_header[0].markdown('**Use**')
    row_header[1].markdown('**x**')
    row_header[2].markdown('**y**')

    edited_table = []
    table_version = int(st.session_state.point_table_version)
    for row_index, row in enumerate(st.session_state.point_table):
        row_cols = st.columns([0.7, 1, 1])
        with row_cols[0]:
            active = st.checkbox(' ', value=bool(row['active']), key=f'point_use_{row_index}_v{table_version}', label_visibility='collapsed')
        with row_cols[1]:
            x_value = st.number_input(
                ' ',
                min_value=CANVAS_X_MIN,
                max_value=CANVAS_X_MAX,
                value=int(row['x']),
                step=1,
                key=f'point_x_{row_index}_v{table_version}',
                label_visibility='collapsed',
            )
        with row_cols[2]:
            y_value = st.number_input(
                ' ',
                min_value=float(CANVAS_Y_MIN),
                max_value=float(CANVAS_Y_MAX),
                value=float(row['y']),
                step=0.05,
                format='%.2f',
                key=f'point_y_{row_index}_v{table_version}',
                label_visibility='collapsed',
            )
        edited_table.append({'active': active, 'x': int(x_value), 'y': float(y_value)})

    st.session_state.point_table = edited_table

    active_points = {}
    for row in edited_table:
        if not row['active']:
            continue
        x_value = int(row['x'])
        y_value = float(row['y'])
        x_value = max(0, min(SIGNAL_LENGTH - 1, x_value))
        if x_value in active_points:
            st.warning(f'Duplicate x={x_value} found. Only the last active entry for each x is used.')
        active_points[x_value] = y_value

    if len(active_points) > MAX_POINTS:
        st.warning('Only the first 10 active points are used.')
        active_points = dict(list(active_points.items())[:MAX_POINTS])

    canvas_image = render_signal_canvas(
        active_points,
        'Observed signal' if st.session_state.observed_signal is not None else 'Original sparse signal',
        observed_signal=st.session_state.observed_signal[:SIGNAL_LENGTH] if st.session_state.observed_signal is not None else None,
    )
    st.image(canvas_image, width='stretch')

    action_col1, action_col2, action_col3 = st.columns(3)
    with action_col1:
        if st.button('Randomize signal'):
            random_seed = int(seed) + int(st.session_state.randomize_click_count)
            st.session_state.randomize_click_count += 1
            random_points = random_signal_points(random_seed, max_points=MAX_POINTS)

            # Sort points and pad up to MAX_POINTS
            sorted_points = sorted(random_points.items())
            new_table = []
            for index in range(MAX_POINTS):
                if index < len(sorted_points):
                    x_val, y_val = sorted_points[index]
                    new_table.append({'active': True, 'x': int(x_val), 'y': float(y_val)})
                else:
                    new_table.append({'active': False, 'x': 0, 'y': 0.0})
            st.session_state.point_table = new_table
            _reset_point_widget_keys()

            # Reset the signal outputs
            st.session_state.observed_signal = None
            st.session_state.last_plot_path = None
            st.session_state.last_x_true = None
            st.session_state.last_y_obs = None
            st.session_state.last_x_ista = None
            st.session_state.last_x_lista = None
            st.session_state.last_ista_time = None
            st.session_state.last_lista_time = None
            st.session_state.last_ista_mse = None
            st.session_state.last_lista_mse = None

            st.rerun()
    with action_col2:
        if st.button('Clear signal'):
            st.session_state.point_table = [
                {'active': False, 'x': 0, 'y': 0.0}
                for _ in range(MAX_POINTS)
            ]
            _reset_point_widget_keys()
            st.session_state.observed_signal = None
            st.session_state.last_plot_path = None
            st.session_state.last_x_true = None
            st.session_state.last_y_obs = None
            st.session_state.last_x_ista = None
            st.session_state.last_x_lista = None
            st.session_state.last_ista_time = None
            st.session_state.last_lista_time = None
            st.rerun()
    with action_col3:
        if st.button('Undo last point'):
            for row in reversed(st.session_state.point_table):
                if row['active']:
                    row['active'] = False
                    break
            _reset_point_widget_keys()
            st.session_state.observed_signal = None
            st.session_state.last_plot_path = None
            st.session_state.last_x_true = None
            st.session_state.last_y_obs = None
            st.session_state.last_x_ista = None
            st.session_state.last_x_lista = None
            st.session_state.last_ista_time = None
            st.session_state.last_lista_time = None
            st.rerun()

    st.caption(f'Current points: {len(active_points)} / {MAX_POINTS}')

    st.divider()
    observed_disabled = len(active_points) == 0
    if st.button('Create observed signal', disabled=observed_disabled):
        x_true = points_to_signal(active_points, SIGNAL_LENGTH)
        y_clean = assets['h_matrix'] @ x_true
        rng = np.random.default_rng(int(seed))
        observed_signal = y_clean + rng.normal(0.0, float(noise_std), size=y_clean.shape).astype(np.float32)

        st.session_state.observed_signal = observed_signal
        st.session_state.last_x_true = x_true
        st.session_state.last_y_obs = observed_signal
        st.session_state.last_x_ista = None
        st.session_state.last_x_lista = None
        st.session_state.last_ista_time = None
        st.session_state.last_lista_time = None
        st.session_state.last_ista_mse = None
        st.session_state.last_lista_mse = None
        st.session_state.last_plot_path = None
        st.rerun()

    run_disabled = st.session_state.observed_signal is None
    if st.button('Run inference', disabled=run_disabled):
        x_true = st.session_state.last_x_true
        if x_true is None:
            x_true = points_to_signal(active_points, SIGNAL_LENGTH)

        y_obs, x_ista, x_lista, ista_time, lista_time = reconstruct_with_latency(
            x_true,
            assets,
            noise_std=noise_std,
            seed=seed,
            ista_tol=1e-5,
            ista_max_iters=5000,
        )

        output_dir = os.path.abspath(os.path.join(CURRENT_DIR, '..', 'outputs', 'ui'))
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, 'SignalPlot.png')
        save_signal_plot(
            x_true,
            y_obs,
            x_ista,
            x_lista,
            output_path,
            noise_std=noise_std,
            sparsity=len(active_points),
            ista_time=ista_time,
            lista_time=lista_time,
        )

        st.session_state.last_y_obs = y_obs
        st.session_state.last_x_ista = x_ista
        st.session_state.last_x_lista = x_lista
        st.session_state.last_ista_time = ista_time
        st.session_state.last_lista_time = lista_time
        st.session_state.last_ista_mse = float(np.mean((x_ista - x_true) ** 2))
        st.session_state.last_lista_mse = float(np.mean((x_lista - x_true) ** 2))
        st.session_state.last_plot_path = output_path
        st.rerun()

with right_col:
    st.subheader('Reconstruction Controls')
    st.metric('Noise std', f'{noise_std:.3f}')
    st.metric('Signal length', SIGNAL_LENGTH)
    st.metric('Max points', MAX_POINTS)
    if st.session_state.last_ista_mse is not None:
        st.metric('ISTA reconstruction MSE', f'{st.session_state.last_ista_mse:.6f}')
    if st.session_state.last_lista_mse is not None:
        st.metric('LISTA reconstruction MSE', f'{st.session_state.last_lista_mse:.6f}')
    if st.session_state.last_ista_time is not None:
        st.metric('ISTA latency', f'{st.session_state.last_ista_time:.6f} s')
    if st.session_state.last_lista_time is not None:
        st.metric('LISTA latency', f'{st.session_state.last_lista_time:.6f} s')

if st.session_state.last_plot_path is not None:
    st.divider()
    st.subheader('LISTA vs ISTA')
    st.image(st.session_state.last_plot_path, caption='Original, observed, ISTA, and LISTA reconstruction with measured latencies', width='stretch')
    with open(st.session_state.last_plot_path, 'rb') as plot_file:
        st.download_button(
            'Download comparison plot',
            data=plot_file.read(),
            file_name='SignalPlot.png',
            mime='image/png',
        )
