import json

import modal

APP_NAME = "stbr-repro"
VOL_NAME = "stbr-repro-out"
STBR_COMMIT = "c47ebe2bf1c4bc801a225c8b86ae00917e7e706a"
SPOT_COMMIT = "4be91cce407e93a8631043328f868b1b7abb86ba"
D4RL_COMMIT = "4aff6f8c46f62f9a57f79caa9287efefa45b6688"
REPO_BASE = "https://huggingface.co/datasets/ggigelmo1/hopper-medium-v2-subsets/resolve/main"
CODE_URL = REPO_BASE + "/code"
OFFICIAL_VAE_URL = REPO_BASE + "/official_vae/vae_model_hopper_medium.pt"
PY = "/opt/conda/envs/stbr/bin/python"

# Same stack as code/Dockerfile (kept in lockstep deliberately).
APP_IMAGE = (
    modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
    .apt_install("python3", "git", "curl", "wget", "bzip2", "ca-certificates", "build-essential",
                 "pkg-config", "libgl1-mesa-dev", "libosmesa6-dev", "libglew-dev",
                 "libglfw3", "libglfw3-dev", "patchelf", "libegl1")
    .run_commands(
        "mkdir -p /root/.mujoco && wget -q https://mujoco.org/download/mujoco210-linux-x86_64.tar.gz "
        "-O /tmp/mujoco210.tar.gz && tar -zxf /tmp/mujoco210.tar.gz -C /root/.mujoco/",
        "wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh "
        "-O /tmp/miniconda.sh && bash /tmp/miniconda.sh -b -p /opt/conda",
    )
    .run_commands(
        # newer conda requires accepting Anaconda's ToS for the `defaults` channel
        "/opt/conda/bin/conda tos accept --override-channels "
        "--channel https://repo.anaconda.com/pkgs/main --channel https://repo.anaconda.com/pkgs/r || true",
        "/opt/conda/bin/conda create -y -n stbr python=3.8.5",
    )
    .run_commands(
        "/opt/conda/envs/stbr/bin/pip install --upgrade pip==24.0 setuptools==59.5.0 wheel==0.37.1",
        "/opt/conda/envs/stbr/bin/pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121",
    )
    .run_commands(
        # core deps from the authors' conda_env.yml (+ imageio 2.9.0, see notes)
        "/opt/conda/envs/stbr/bin/pip install numpy==1.23.5 gym==0.18.3 'cython<3' mujoco-py==2.1.2.14 "
        "pyyaml==5.4.1 coolname==1.1.0 termcolor==1.1.0 tensorboard==2.7.0 protobuf==3.17.3 "
        "tqdm==4.61.2 imageio==2.9.0 h5py==3.8.0 click cloudpickle==1.6.0 pyglet==1.5.0 "
        "scipy matplotlib==3.7.5",
        # modern gymnasium + mujoco: Step-3 MP4 rendering ONLY, never used by training
        "/opt/conda/envs/stbr/bin/pip install gymnasium==0.29.1 mujoco==2.3.7 imageio-ffmpeg",
        f"/opt/conda/envs/stbr/bin/pip install --no-deps "
        f"git+https://github.com/rail-berkeley/d4rl.git@{D4RL_COMMIT}",
    )
    .run_commands(
        # precompile mujoco-py (LD_LIBRARY_PATH inline: .env() is not visible at build time)
        "LD_LIBRARY_PATH=/root/.mujoco/mujoco210/bin:/usr/lib/x86_64-linux-gnu "
        f"{PY} -c \"import mujoco_py; print('mujoco-py OK', mujoco_py.__version__)\"",
    )
    .env({
        "LD_LIBRARY_PATH": "/root/.mujoco/mujoco210/bin:/usr/lib/nvidia:/usr/lib/x86_64-linux-gnu",
        "MUJOCO_PY_MUJOCO_PATH": "/root/.mujoco/mujoco210",
        "D4RL_SUPPRESS_IMPORT_ERROR": "1",
    })
)

out_volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
out_volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
app = modal.App('stbr-eval-metrics', image=APP_IMAGE)

@app.function(image=APP_IMAGE, gpu='T4', cpu=4, timeout=3600,
              volumes={'/out': out_volume}, max_containers=10,
              name='eval-metrics-t4')
def eval_metrics_run(policy_repo: str, specs_json: str, n_episodes: int = 10) -> dict:
    """10 eval episodes per policy (authors' eval protocol: subset mean/std,
    env.seed(seed+100)); per-episode D4RL score, length, forward distance,
    speed, fell-flag. Runs eval_metrics_impl.py in the conda env via subprocess."""
    import os
    import subprocess
    import time

    t0 = time.time()
    os.makedirs('/root/code', exist_ok=True)
    os.makedirs('/root/repos', exist_ok=True)
    os.makedirs('/out/videos', exist_ok=True)
    for f in ('eval_metrics_impl.py', 'subset_loader.py'):
        subprocess.run(['curl', '-fsSL', f'{CODE_URL}/{f}', '-o', f'/root/code/{f}'], check=True)
    for name, url, commit in (
        ('StBR', 'https://github.com/DarrenJum/StBR', STBR_COMMIT),
        ('SPOT', 'https://github.com/thuml/SPOT', SPOT_COMMIT),
    ):
        repo_dir = f'/root/repos/{name}'
        if not os.path.isdir(repo_dir):
            subprocess.run(['git', 'clone', '-q', url, repo_dir], check=True)
        subprocess.run(['git', '-C', repo_dir, 'checkout', '-q', commit], check=True)
    log_path = '/out/videos/eval_metrics_log.txt'
    with open(log_path, 'w') as fh:
        p = subprocess.run(
            [PY, '/root/code/eval_metrics_impl.py', '--policy-repo', policy_repo,
             '--specs-json', specs_json, '--n-episodes', str(n_episodes)],
            stdout=fh, stderr=subprocess.STDOUT)
    metrics = None
    mp = '/out/videos/rollout_metrics.json'
    if os.path.exists(mp):
        with open(mp) as fh:
            metrics = json.load(fh)
    out = {'rc': p.returncode, 'wall_sec': round(time.time() - t0, 1), 'metrics': metrics}
    print(json.dumps(out))
    return out
