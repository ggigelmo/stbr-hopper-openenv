"""OpenEnv-style HTTP server for the StBR hopper environments.

Startup contract: the HTTP server binds 0.0.0.0:8000 IMMEDIATELY using only the
standard library, and reports its own state on /health:
  - {"status": "ok"}       once gym/d4rl/MuJoCo have been imported (background thread)
  - {"status": "loading"}  before that
  - {"status": "error", "traceback": "..."} if the imports failed
gym, d4rl and mujoco-py are imported lazily inside that thread, so a broken stack
never stops the server from answering /health with the exact traceback.

API (available once status == 'ok'):
GET  /health  -> {"status": ...}  (see above)
POST /reset   {"task": "hopper-medium-v2-subset25" | "hopper-medium-v2-subset10",
               "seed": int (subset recipe seed, default 0)}
              -> {"observation": [11 floats, normalized],
                  "info": {"fraction", "subset_seed", "n_trajs_selected",
                           "n_transitions_subset", "recipe_match", "mean", "std"}}
POST /step    {"action": [a0, a1, a2]}  (clipped to [-1, 1])
              -> {"observation": [...], "reward": float, "done": bool,
                  "score": float|null (D4RL normalized score x100 at episode end),
                  "episode_return": float|null, "steps": int}

Observations are normalized with the subset's mean/std — exactly what the StBR and
SPOT training code saw. Tasks map to our saved subset recipes and are verified
against the recipe JSON from the dataset repo.
"""
import argparse
import json
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TASKS = {'hopper-medium-v2-subset25': 0.25, 'hopper-medium-v2-subset10': 0.10}
RECIPE_BASE = ('https://huggingface.co/datasets/ggigelmo1/hopper-medium-v2-subsets'
               '/resolve/main/subsets')

_lock = threading.Lock()
S = {'status': 'loading', 'traceback': None, 'gym': None, 'd4rl': None,
     'subset_loader': None, 'env': None, 'mean': None, 'std': None,
     'task': None, 'seed': None, 'ep_ret': 0.0, 'steps': 0, 'ep_idx': 0,
     'last_done': False, 'info': {}, 'recipe_match': None}


def _load():
    t0 = time.time()
    try:
        import gym
        import d4rl
        import d4rl.gym_mujoco  # noqa: F401  (registers the hopper-*-v2 envs)
        import subset_loader
        S['gym'] = gym
        S['d4rl'] = d4rl
        S['subset_loader'] = subset_loader
        S['status'] = 'ok'
        print(f'[server] lazy imports done in {time.time() - t0:.1f}s: '
              f'gym {gym.__version__}, d4rl ready', flush=True)
    except Exception:
        S['status'] = 'error'
        S['traceback'] = traceback.format_exc()
        print('[server] IMPORT FAILED:\n' + S['traceback'], flush=True)


threading.Thread(target=_load, daemon=True).start()


def build(task, seed):
    gym = S['gym']
    d4rl = S['d4rl']
    subset_loader = S['subset_loader']
    frac = TASKS[task]
    env = gym.make('hopper-medium-v2')
    env.seed(seed + 100)  # authors' eval convention
    subset_loader.set_original(d4rl.qlearning_dataset)
    subset_loader.configure(fraction=frac, seed=seed, out_dir=None)
    ql = subset_loader.patched_qlearning_dataset(env)
    mean = ql['observations'].mean(0)
    std = ql['observations'].std(0)
    recipe_match = None
    try:
        url = f'{RECIPE_BASE}/subset_f{frac}_seed{seed}.json'
        rec = json.loads(urllib.request.urlopen(url, timeout=60).read())
        key = (round(float(frac), 4), int(seed))
        built = subset_loader._CACHE[key][2]
        recipe_match = bool(built['n_trajs_selected'] == rec['n_trajs_selected'] and
                            built['n_transitions_subset'] == rec['n_transitions_subset'])
    except Exception as e:
        print('recipe verification skipped:', e, flush=True)
    return env, mean, std, recipe_match


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == '/health':
            return self._send(200, {'status': S['status'],
                                    'traceback': S['traceback']})
        return self._send(404, {'error': 'not found'})

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0) or 0)
        body = json.loads(self.rfile.read(n) or b'{}')
        with _lock:
            if S['status'] == 'loading':
                return self._send(503, {'error': 'environment still loading, retry /health'})
            if S['status'] == 'error':
                return self._send(503, {'error': 'imports failed; see /health',
                                        'traceback': S['traceback']})
            if self.path == '/reset':
                task = body.get('task')
                seed = int(body.get('seed', 0))
                if task not in TASKS:
                    return self._send(400, {'error': 'unknown task', 'tasks': sorted(TASKS)})
                if S['task'] != task or S['seed'] != seed or S['env'] is None:
                    env, mean, std, match = build(task, seed)
                    S.update(env=env, mean=mean, std=std, task=task, seed=seed,
                             ep_ret=0.0, steps=0, ep_idx=0, last_done=False,
                             recipe_match=match)
                obs = S['env'].reset()
                if isinstance(obs, tuple):
                    obs = obs[0]
                S['ep_ret'], S['steps'], S['last_done'] = 0.0, 0, False
                obs_n = (np.asarray(obs, dtype=np.float64) - S['mean']) / S['std']
                info = {'fraction': TASKS[task], 'subset_seed': seed,
                        'recipe_match': S['recipe_match'],
                        'mean': [round(float(x), 6) for x in S['mean']],
                        'std': [round(float(x), 6) for x in S['std']]}
                key = (round(float(TASKS[task]), 4), int(seed))
                if key in S['subset_loader']._CACHE:
                    info['n_trajs_selected'] = S['subset_loader']._CACHE[key][2]['n_trajs_selected']
                    info['n_transitions_subset'] = S['subset_loader']._CACHE[key][2]['n_transitions_subset']
                return self._send(200, {'observation': [float(x) for x in obs_n],
                                        'info': info})
            if self.path == '/step':
                if S['env'] is None:
                    return self._send(409, {'error': 'call /reset first'})
                if S['last_done']:
                    return self._send(409, {'error': 'episode finished; call /reset'})
                action = body.get('action')
                if action is None or len(action) != 3:
                    return self._send(400, {'error': 'action must be a list of 3 floats'})
                import numpy as np
                a = np.clip(np.array(action, dtype=np.float64), -1.0, 1.0)
                obs, reward, done, _ = S['env'].step(a)
                S['ep_ret'] += float(reward)
                S['steps'] += 1
                obs_n = (np.asarray(obs, dtype=np.float64) - S['mean']) / S['std']
                score = S['env'].get_normalized_score(S['ep_ret']) * 100.0 if done else None
                S['last_done'] = bool(done)
                return self._send(200, {
                    'observation': [float(x) for x in obs_n],
                    'reward': float(reward), 'done': bool(done), 'score': score,
                    'episode_return': round(S['ep_ret'], 1) if done else None,
                    'steps': S['steps']})
            return self._send(404, {'error': 'not found'})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8000)
    a = ap.parse_args()
    server = ThreadingHTTPServer(('0.0.0.0', a.port), Handler)
    print(f'OpenEnv hopper server listening on 0.0.0.0:{a.port} '
          f'(status: {S["status"]})', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
