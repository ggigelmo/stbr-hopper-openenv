"""Render rollout MP4s + 10-episode replay metrics for FINAL (1M-step) checkpoints
read directly from the Modal volume (/out/<run_id>/runs/...), for runs whose
checkpoints were never uploaded to the policies repo. Same protocol as
render_rollout.py (10 s video, env.seed(seed+100)) and eval_metrics_impl.py
(10 episodes, subset obs mean/std normalisation, fell = episode < 1000 steps)."""
import argparse, json, os, statistics as st, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument('--specs-json', required=True)
ap.add_argument('--gl', default='egl')
ap.add_argument('--out-dir', default='/out/videos_v5')
ap.add_argument('--n-episodes', type=int, default=10)
a = ap.parse_args()
os.environ['MUJOCO_GL'] = a.gl

import imageio
import numpy as np
import gym
import d4rl
import d4rl.gym_mujoco  # noqa: F401
import torch
import subset_loader

os.makedirs(a.out_dir, exist_ok=True)


def load_policy(kind, model_dir):
    if kind == 'stbr':
        sys.path.insert(0, '/root/repos/StBR')
        import StBR
        from vib import VIB
        vib = VIB(11, 3, 1.0, 13, 0.001, 0.1, 1e-10, 'cuda').to('cuda')
        vib_optimizer = torch.optim.Adam(vib.parameters(), lr=1e-3, weight_decay=0)
        policy = StBR.StBR(device='cuda', env='hopper-medium-v2', state_dim=11,
                           action_dim=3, max_action=1.0, latent_dim=13,
                           vib=vib, vib_optimizer=vib_optimizer)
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
    policy.load(model_dir, 1000000)
    return policy


results = {}
for spec in json.loads(a.specs_json):
    t0 = time.time()
    tag = spec['out_name']
    r = {'tag': tag, 'run_id': spec['run_id'], 'model_dir': spec['model_dir'], 'episodes': []}
    try:
        subset_loader.set_original(d4rl.qlearning_dataset)
        subset_loader.configure(fraction=spec['fraction'], seed=spec['seed'], out_dir=None)
        env = gym.make('hopper-medium-v2')
        ql = subset_loader.patched_qlearning_dataset(env)
        mean = ql['observations'].mean(0); std = ql['observations'].std(0)
        r['n_transitions'] = int(len(ql['rewards']))
        policy = load_policy(spec['kind'], '/out/' + spec['model_dir'])
        act = lambda s: policy.select_action((np.asarray(s).reshape(1, -1) - mean) / std)
        # --- 10-episode replay metrics (eval_metrics_impl.py protocol) ---
        env.seed(spec['seed'] + 100)
        for ep in range(a.n_episodes):
            state = env.reset()
            if isinstance(state, tuple): state = state[0]
            x0 = float(env.unwrapped.sim.data.qpos[0]); ep_ret, steps = 0.0, 0
            while True:
                state, reward, done, _ = env.step(act(state)); ep_ret += float(reward); steps += 1
                if done: break
            dist = float(env.unwrapped.sim.data.qpos[0]) - x0
            r['episodes'].append({'episode': ep, 'd4rl_normalized_score': round(env.get_normalized_score(ep_ret) * 100, 1),
                                  'steps': steps, 'forward_distance': round(dist, 2),
                                  'avg_forward_speed': round(dist / (steps * 0.008), 1),
                                  'fell': bool(steps < 1000), 'episode_return': round(ep_ret, 1)})
        eps = r['episodes']; sc = [e['d4rl_normalized_score'] for e in eps]
        r['summary'] = {'score_mean': round(st.mean(sc), 1), 'score_std': round(st.stdev(sc), 1),
                        'steps_mean': round(st.mean([e['steps'] for e in eps]), 1),
                        'forward_distance_mean': round(st.mean([e['forward_distance'] for e in eps]), 2),
                        'speed_mean': round(st.mean([e['avg_forward_speed'] for e in eps]), 1),
                        'fell_count': sum(1 for e in eps if e['fell'])}
        try: env.close()
        except Exception: pass
        # --- 10 s video (render_rollout.py protocol, fresh env) ---
        env = gym.make('hopper-medium-v2'); env.seed(spec['seed'] + 100)
        frames, ep_ret, sim_t, neps, steps = [], 0.0, 0.0, 0, 0
        state = env.reset()
        if isinstance(state, tuple): state = state[0]
        while sim_t < 10.0 and neps < 3 and steps < 2000:
            frames.append(env.render(mode='rgb_array'))
            state, reward, done, _ = env.step(act(state))
            ep_ret += float(reward); sim_t += 0.008; steps += 1
            if done:
                state = env.reset(); neps += 1
                if isinstance(state, tuple): state = state[0]
            if done and neps >= 3: break
        fps = max(10, int(round(len(frames) / 10)))
        imageio.mimsave(os.path.join(a.out_dir, tag + '.mp4'), frames, fps=fps)
        r['video'] = {'frames': len(frames), 'fps': fps, 'falls_in_clip': neps, 'clip_return': round(ep_ret, 1)}
        r['status'] = 'completed'
    except Exception as e:
        traceback.print_exc(); r['status'] = f'failed: {type(e).__name__}: {e}'
    r['sec'] = round(time.time() - t0, 1)
    results[tag] = r
    print(json.dumps({k: v for k, v in r.items() if k != 'episodes'}), flush=True)

with open(os.path.join(a.out_dir, 'rollout_metrics_v5.json'), 'w') as fh:
    json.dump(results, fh, indent=2)
print('DONE')
