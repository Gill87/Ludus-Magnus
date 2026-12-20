"""Add identity-initialized transformer blocks, retaining learned AdamW state."""

import argparse
import copy
from pathlib import Path

import torch

from ludus_magnus.model import ChessTransformer
from ludus_magnus.training.train import load_training_checkpoint, save_training_checkpoint


def expand(model, optimizer, config, layers):
    if layers <= config["layers"]:
        raise ValueError("New depth must exceed current depth")
    config = {**config, "layers": layers}
    grown = ChessTransformer(**config)
    previous = model.state_dict()
    state = grown.state_dict()
    state.update(previous)
    grown.load_state_dict(state)
    # Both residual branches output zero: each new block starts as x -> x.
    with torch.no_grad():
        for block in grown.blocks[len(model.blocks):]:
            for linear in (block.attention.output, block.feedforward[2]):
                linear.weight.zero_()
                linear.bias.zero_()
    resumed_optimizer = torch.optim.AdamW(grown.parameters(), lr=optimizer.param_groups[0]["lr"])
    if len(optimizer.param_groups) != 1:
        raise ValueError("Expansion currently supports one optimizer parameter group")
    resumed_optimizer.param_groups[0].update({
        key: copy.deepcopy(value) for key, value in optimizer.param_groups[0].items()
        if key != "params"
    })
    old_parameters = dict(model.named_parameters())
    for name, parameter in grown.named_parameters():
        if name in old_parameters and old_parameters[name] in optimizer.state:
            resumed_optimizer.state[parameter] = copy.deepcopy(optimizer.state[old_parameters[name]])
    return grown, resumed_optimizer, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Checkpoint already exists")
    torch.manual_seed(314)
    model, optimizer, checkpoint = load_training_checkpoint(args.resume, "cpu", 0.0001)
    grown, grown_optimizer, config = expand(model, optimizer, checkpoint["config"], args.layers)
    count = sum(p.numel() for p in grown.parameters())
    if count >= 1_000_000_000:
        raise ValueError("Expansion reaches the parameter stop limit; not saving/training")
    model.eval()
    grown.eval()
    # Verify unchanged outputs on a fixed input before writing the checkpoint.
    inputs = torch.tensor([[1, 123, 456, 789]])
    with torch.no_grad():
        torch.testing.assert_close(model(inputs), grown(inputs), rtol=0, atol=0)
    save_training_checkpoint(
        args.output, grown, grown_optimizer, config, checkpoint["steps"],
        checkpoint.get("completed_epochs"),
        {"expanded_from": str(args.resume), "parameters": count,
         "initial_outputs_identical": True,
         "old_optimizer_state_preserved": True,
         "new_parameter_optimizer_state": "initialized by AdamW at first update"},
    )
    print(f"Expanded {checkpoint['config']['layers']} -> {args.layers} layers; parameters: {count:,}")
    print("Verified identical initial outputs; retained AdamW state for existing parameters.")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
