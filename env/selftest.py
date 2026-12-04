"""One-episode HTTP test of the OpenEnv hopper server with the published
StBR 25% seed 3 checkpoint (the agent side — NOT part of the environment).

Starts server.py, plays one episode over the HTTP API, prints
TEST_RESULT <json> with the final D4RL normalized score (expected ~95).
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--policy-repo', default='ggigelmo1/stbr-hopper-policies')
ap.add_argument('--task', default='hopper-medium-v2-subset25')
ap.add_argument('--seed', type=int, default=3)
ap.add_argument('--port', type=int, default=8000)
a = ap.parse_args()
BASE = f'http://127.0.0.1:{a.port}'


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def get(path):
    return json.loads(urllib.request.urlopen(BASE + path, timeout=30).read())


server = subprocess.Popen([sys.executable, '/app/server.py', '--port', str(a.port)],
                          stdout=open('/tmp/server.log', 'w'), stderr=subprocess.STDOUT)
try:
    for _ in range(60):
        try:
            print('HEALTH', get('/health'))
            break
        except Exception:
            time.sleep(2)
    else:
        raise SystemExit('server did not start: see /tmp/server.log')

    ck_base = f'https://huggingface.co/{a.policy_repo}/resolve/main/stbr/fraction_0.25/seed_{a.seed}/model'
    ck_dir = '/root/ck/stbr_s3'
    import os
    os.makedirs(ck_dir, exist_ok=True)
    for n in ('actor', 'actor_target', 'actor_optimizer', 'critic', 'critic_target',
              'critic_optimizer', 'vib', 'vib_optimizer'):
        urllib.request.urlretrieve(f'{ck_base}/{n}_s1000000.pth', f'{ck_dir}/{n}_s1000000.pth')

    sys.path.insert(0, '/root/repos/StBR')
    import StBR
    from vib import VIB
    vib = VIB(11, 3, 1.0, 13, 0.001, 0.1, 1e-10, 'cpu').to('cpu')
    vib_opt = torch.optim.Adam(vib.parameters(), lr=1e-3, weight_decay=0)
    policy = StBR.StBR(device='cpu', env='hopper-medium-v2', state_dim=11, action_dim=3,
                       max_action=1.0, latent_dim=13, vib=vib, vib_optimizer=vib_opt)
    policy.load(ck_dir, 1000000)

    r = post('/reset', {'task': a.task, 'seed': a.seed})
    print('RESET', {k: r['info'][k] for k in ('fraction', 'subset_seed', 'n_trajs_selected',
                                              'n_transitions_subset', 'recipe_match')})
    obs, done, steps = r['observation'], False, 0
    while not done and steps < 1000:
        act = policy.select_action(np.asarray(obs, dtype=np.float32).reshape(1, -1))
        r2 = post('/step', {'action': [float(x) for x in act]})
        obs, done, steps = r2['observation'], r2['done'], r2['steps']
    print('TEST_RESULT', json.dumps({'task': a.task, 'subset_seed': a.seed, 'steps': steps,
                                     'score': r2.get('score'),
                                     'episode_return': r2.get('episode_return')}))
finally:
    server.terminate()
