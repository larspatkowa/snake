# Snake

Snake on variable grid. Default 17x17. Either rule-based breadth-first-search (BFS) or trained DQN.

## How to use

Install requirements

```bash
pip install -r requirements.txt
```

Train (weights default to `weights.pth`):

```bash
python train.py
```

Eval (100 episodes, last 50 avg):

```bash
python eval.py --policy bfs --grid 17 --episodes 100
python eval.py --policy dqn --grid 17 --episodes 100
```

Playback:

```bash
python main.py --policy bfs
python main.py --policy dqn --weights weights.pth
```

## Run weights (almost) anywhere

Export the trained model to ONNX (input size 17, hidden 1024 to match training):

```bash
python export_onnx.py --weights weights.pth --onnx snake.onnx --hidden 1024
```