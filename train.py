"""
train.py — Standalone REINFORCE Training Script
Run this after collecting trajectories via inference.py

Usage:
    python3 train.py                    # train on all trajectories
    python3 train.py --difficulty easy  # train on easy only
    python3 train.py --epochs 20        # more epochs
"""

import argparse
from trajectory_trainer import train, load_trajectories, TRAJECTORY_DIR


def main():
    parser = argparse.ArgumentParser(
        description="Train REINFORCE policy on collected trajectories"
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        default=None,
        choices=["easy", "medium", "hard"],
        help="Train on specific difficulty only (default: all)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate (default: 0.001)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="trained_policy.pt",
        help="Path to save trained policy (default: trained_policy.pt)",
    )
    args = parser.parse_args()

    # show what trajectories are available
    trajectories = load_trajectories(args.difficulty)
    if not trajectories:
        print(f"No trajectories found in {TRAJECTORY_DIR}/")
        print("Run inference.py first to collect trajectories.")
        return

    print(f"Found {len(trajectories)} trajectories")
    if args.difficulty:
        print(f"Training on difficulty: {args.difficulty}")
    else:
        print("Training on all difficulties")

    # run training
    policy = train(
        n_epochs=args.epochs,
        difficulty=args.difficulty,
        lr=args.lr,
        save_path=args.save,
    )

    print(f"\nTraining complete.")
    print(f"Policy saved to: {args.save}")
    print(f"Next step: run inference.py to evaluate the trained policy")


if __name__ == "__main__":
    main()