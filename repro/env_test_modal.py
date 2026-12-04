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

out_volume_unused = None
app = modal.App('stbr-openenv-test', image=APP_IMAGE)


@app.function(image=APP_IMAGE, cpu=8, timeout=1800, name='openenv-selftest')
def run_test(policy_repo: str = 'ggigelmo1/stbr-hopper-policies',
             task: str = 'hopper-medium-v2-subset25', seed: int = 3) -> dict:
    import os
    import subprocess
    import time

    t0 = time.time()
    os.makedirs('/root/app', exist_ok=True)
    os.makedirs('/app', exist_ok=True)
    os.makedirs('/root/repos', exist_ok=True)
    base = 'https://huggingface.co/datasets/ggigelmo1/hopper-medium-v2-subsets/resolve/main/env'
    for f in ('server.py', 'subset_loader.py', 'selftest.py'):
        subprocess.run(['curl', '-fsSL', f'{base}/{f}', '-o', f'/app/{f}'], check=True)
    stbr_dir = '/root/repos/StBR'
    if not os.path.isdir(stbr_dir):
        subprocess.run(['git', 'clone', '-q', 'https://github.com/DarrenJum/StBR', stbr_dir], check=True)
    subprocess.run(['git', '-C', stbr_dir, 'checkout', '-q', 'c47ebe2bf1c4bc801a225c8b86ae00917e7e706a'], check=True)
    p = subprocess.run(['/opt/conda/envs/stbr/bin/python', '/app/selftest.py',
                        '--policy-repo', policy_repo, '--task', task, '--seed', str(seed)],
                       capture_output=True, text=True)
    out = (p.stdout or '') + (p.stderr or '')
    result = None
    for line in out.splitlines():
        if line.startswith('TEST_RESULT '):
            result = json.loads(line[len('TEST_RESULT '):])
    return {'rc': p.returncode, 'wall_sec': round(time.time() - t0, 1),
            'result': result, 'log_tail': out[-1500:]}


@app.local_entrypoint()
def main():
    print(run_test.remote())
