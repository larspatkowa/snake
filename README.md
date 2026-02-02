# Snake

Snake on a configurable grid (default 17x17). Control is either rule-based (BFS) or a trained DQN.

## Commands

```bash
pip install -r requirements.txt
```

Train (saves `weights.pth` by default):

```bash
python train.py
```

Evaluate (100 episodes, rolling avg over last 50):

```bash
python eval.py --policy bfs --grid 17 --episodes 100
python eval.py --policy dqn --grid 17 --episodes 100
```

Play with Pygame:

```bash
python main.py --policy bfs
python main.py --policy dqn --weights weights.pth
```

## Performance (17x17)

Fill by running the two `eval.py` commands above and pasting the "Rolling avg" and "Best score" values.

| Policy | Rolling avg (50) | Best | Notes                           |
| ------ | ---------------- | ---- | ------------------------------- |
| BFS    | (run eval)       | —    | Baseline; safe when path exists |
| DQN    | (run eval)       | —    | Pure net; can overcommit        |

- **BFS**: Shortest path to food, avoids walls and self. Good as long as a safe path exists.
- **DQN**: Learned policy from imitation + RL. Can be overconfident and pick bad actions when Q-values are close.

## Run weights in the browser

Export the trained model to ONNX (input size 17, hidden 1024 to match training):

```bash
python export_onnx.py --weights weights.pth --onnx snake.onnx --hidden 1024
```

Use **onnxruntime-web** with the WASM backend in a small web app. Flow:

1. Serve `snake.onnx` and your HTML/JS (e.g. any static server).
2. Create a session: `ort.InferenceSession.create("snake.onnx", { executionProviders: ["wasm"] })`.
3. Each step: build the 17-dim state the same way as `SnakeEnv.get_state()` in `snake_env.py` (per-action collision, dist-to-food, dist-to-tail, reachable count for each of 3 actions; then 4 direction bits; then normalized length).
4. Run `session.run({ "state": stateTensor })`, take argmax of the output as the action (0 straight, 1 right, 2 left).

The web app must compute the same 17 features in the same order as Python or inference will be wrong.
