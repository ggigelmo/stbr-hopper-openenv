# OpenEnv environment: StBR hopper (hopper-medium-v2 trajectory subsets)

An [OpenEnv](https://openenv.github.io/OpenEnv)-style HTTP environment for the
StBR paper (arXiv:2610.38238) reproduction: hopper-medium-v2 on random
trajectory-level subsets (25% / 10%), served over HTTP on port 8000.

## Files

- `Dockerfile` — the authors' stack (python 3.8.5, gym 0.18.3, mujoco-py
  2.1.2.14, MuJoCo 2.1.0, d4rl @ `4aff6f8…` with the explicit
  `import d4rl.gym_mujoco` registration fix) + the HTTP server on port 8000.
- `server.py` — the environment server (stdlib HTTP only):
  - `GET /health`
  - `POST /reset` `{"task": "hopper-medium-v2-subset25" | "hopper-medium-v2-subset10", "seed": 0}` —
    rebuilds the saved subset recipe for (fraction, seed) and returns the
    normalized first observation + info (subset mean/std, counts, recipe match).
  - `POST /step` `{"action": [a0,a1,a2]}` — returns `{observation, reward, done}`
    and, at episode end, the D4RL normalized score (×100) + episode return.
  Observations are normalized with the subset mean/std (what training saw);
  `info` carries the mean/std for agents that want raw states.
- `subset_loader.py` — kept in lockstep with `code/subset_loader.py` (the only
  intervention in the whole reproduction: trajectory-level subsetting).
- `selftest.py` — one-episode HTTP test with the published StBR 25% seed 3
  checkpoint (prints `TEST_RESULT {"score": ...}`).

## Build

```
docker build -t ggigelmo1/stbr-hopper-openenv env/       # context = this folder
```

## Run locally

```
docker run -p 8000:8000 ggigelmo1/stbr-hopper-openenv
curl http://localhost:8000/health
curl -X POST localhost:8000/reset -H 'Content-Type: application/json' \
  -d '{"task": "hopper-medium-v2-subset25", "seed": 3}'
curl -X POST localhost:8000/step -H 'Content-Type: application/json' \
  -d '{"action": [0.1, 0.0, -0.1]}'
```

## Deploy on Maritime (serves any OpenEnv image)

```
curl -sS -X POST https://api.maritime.sh/api/agents \
  -H "Authorization: Bearer $MARITIME_API_KEY" -H 'Content-Type: application/json' \
  -d '{"name": "stbr-hopper-env", "framework": "custom", \
       "imageName": "registry.hf.space/ggigelmo1/stbr-hopper-openenv:latest", \
       "exposedPort": 8000, "healthCheckPath": "/health", "hasWebUi": false}'
```

## Test (one episode, StBR 25% seed 3 checkpoint, score ≈ 95)

```
python selftest.py --task hopper-medium-v2-subset25 --seed 3
```

Hackathon submission: this folder is part of the public Hub dataset
`ggigelmo1/hopper-medium-v2-subsets` (tagged `rl-environment` + `openenv`),
together with a post-trained model (`ggigelmo1/stbr-hopper-policies`).
