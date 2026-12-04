import argparse
import json
import os
import statistics as st
import sys
import time
import traceback
import urllib.request

import gym
import d4rl
import d4rl.gym_mujoco  # noqa: F401 - env registration (same fix as launch.py)
import numpy as np
import torch
import subset_loader

ap = argparse.ArgumentParser()
ap.add_argument('--policy-repo', required=True)
ap.add_argument('--specs-json', required=True)
ap.add_argument('--n-episodes', type=int, default=10)
ap.add_argument('--out-dir', default='/out/videos')
a = ap.parse_args()

out_dir = a.out_dir
os.makedirs(out_dir, exist_ok=True)
results = {}


def fetch_ckpt(ckpt_dir):
    base = f'https://huggingface.co/{a.policy_repo}/resolve/main/{ckpt_dir}/model'
    local = '/root/ck/' + ckpt_dir.replace('/', '_')
    os.makedirs(local, exist_ok=True)
    names = ['actor', 'actor_target', 'actor_optimizer', 'critic', 'critic_target', 'critic_optimizer']
    if ckpt_dir.startswith('stbr'):
        names += ['vib', 'vib_optimizer']
    for n in names:
        urllib.request.urlretrieve(f'{base}/{n}_s1000000.pth', f'{local}/{n}_s1000000.pth')
    return local


def load_policy(kind, ckpt_dir):
    local = fetch_ckpt(ckpt_dir)
    if kind == 'stbr':
        sys.path.insert(0, '/root/repos/StBR')
        import StBR
        from vib import VIB
        vib = VIB(11, 3, 1.0, 13, 0.001, 0.1, 1e-10, 'cuda').to('cuda')
        vib_optimizer = torch.optim.Adam(vib.parameters(), lr=1e-3, weight_decay=0)
        policy = StBR.StBR(device='cuda', env='hopper-medium-v2', state_dim=11,
                           action_dim=3, max_action=1.0, latent_dim=13,
                           vib=vib, vib_optimizer=vib_optimizer)
        policy.load(local, 1000000)
    else:
        sys.path.insert(0, '/root/repos/SPOT')
        from vae import VAE
        import SPOT as SPOT_mod
        vae = VAE(11, 3, 6, 1.0).to('cuda')
        policy = SPOT_mod.SPOT_TD3(
            state_dim=11, action_dim=3, max_action=1.0, discount=0.99, tau=0.005,
            policy_noise=0.2, noise_clip=0.5, policy_freq=2, lambd=0.1, lr=3e-4,
            actor_lr=None, without_Q_norm=False, num_samples=1, iwae=False,
            actor_hidden_dim=256, critic_hidden_dim=256, actor_dropout=0.1,
            actor_init_w=None, critic_init_w=None, vae=vae, beta=0.5)
        policy.load(local, 1000000)
    return policy


for spec in json.loads(a.specs_json):
    tag = spec['tag']
    t0 = time.time()
    r = {'tag': tag, 'ckpt': spec['ckpt_dir'], 'n_episodes': a.n_episodes, 'episodes': []}
    try:
        env = gym.make('hopper-medium-v2')
        env.seed(spec['seed'] + 100)  # authors' eval convention
        subset_loader.set_original(d4rl.qlearning_dataset)
        subset_loader.configure(fraction=spec['fraction'], seed=spec['seed'], out_dir=None)
        ql = subset_loader.patched_qlearning_dataset(env)
        mean = ql['observations'].mean(0)
        std = ql['observations'].std(0)
        policy = load_policy(spec['kind'], spec['ckpt_dir'])

        for ep in range(a.n_episodes):
            state = env.reset()
            if isinstance(state, tuple):
                state = state[0]
            x0 = float(env.unwrapped.sim.data.qpos[0])
            ep_ret, steps = 0.0, 0
            while True:
                s_n = (np.asarray(state).reshape(1, -1) - mean) / std
                action = policy.select_action(s_n)
                state, reward, done, _ = env.step(action)
                ep_ret += float(reward)
                steps += 1
                if done:
                    break
            x1 = float(env.unwrapped.sim.data.qpos[0])
            dist = x1 - x0
            dur = steps * 0.008  # hopper: 0.002 timestep x frame_skip 4
            score = env.get_normalized_score(ep_ret) * 100.0
            r['episodes'].append({
                'episode': ep,
                'd4rl_normalized_score': round(score, 1),
                'steps': steps,
                'forward_distance': round(float(dist), 2),
                'avg_forward_speed': round(float(dist / dur), 1),
                'fell': bool(steps < 1000),
                'episode_return': round(ep_ret, 1),
            })
        try:
            env.close()
        except Exception:
            pass
        eps = r['episodes']
        scores = [e['d4rl_normalized_score'] for e in eps]
        r['summary'] = {
            'score_mean': round(st.mean(scores), 1),
            'score_std': round(st.stdev(scores), 1),
            'steps_mean': round(st.mean([e['steps'] for e in eps]), 1),
            'forward_distance_mean': round(st.mean([e['forward_distance'] for e in eps]), 2),
            'speed_mean': round(st.mean([e['avg_forward_speed'] for e in eps]), 1),
            'fell_count': sum(1 for e in eps if e['fell']),
        }
    except Exception as e:
        traceback.print_exc()
        r['status'] = f'failed: {type(e).__name__}: {e}'
    results[tag] = r
    print(json.dumps(r)[:400], flush=True)

with open(os.path.join(out_dir, 'rollout_metrics.json'), 'w') as fh:
    json.dump(results, fh, indent=2)
print('METRICS_WRITTEN')
