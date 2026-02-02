from __future__ import annotations

import argparse

import torch

from agent import DQNAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained Snake model to ONNX")
    parser.add_argument("--weights", type=str, default="weights.pth", help="Weights path")
    parser.add_argument("--onnx", type=str, default="snake.onnx", help="Output ONNX path")
    parser.add_argument("--hidden", type=int, default=1024, help="Hidden layer size (must match training)")
    parser.add_argument("--grid", type=int, default=17, help="Grid size (state vector length is 17)")
    return parser.parse_args()


def export() -> None:
    args = parse_args()
    input_size = 17  # state from SnakeEnv.get_state(): 3 actions x 4 + 4 dir + length_norm
    agent = DQNAgent(input_size=input_size, hidden_size=args.hidden, device="cpu")
    agent.model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    agent.model.eval()

    dummy_input = torch.zeros(1, input_size, dtype=torch.float32)
    torch.onnx.export(
        agent.model,
        dummy_input,
        args.onnx,
        input_names=["state"],
        output_names=["q_values"],
        opset_version=12,
    )
    print(f"Exported ONNX model to {args.onnx}")


if __name__ == "__main__":
    export()