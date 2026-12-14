"""Score the HoverAviary linear policy. Prints one line: mean_return <number>."""

import argparse

import numpy as np
from multi_drone_mujoco.envs.hover_aviary import HoverAviary


def episode(env, height_gain, vel_gain, seed):
    weights = np.zeros((4, 12))
    weights[:, 2] = -height_gain
    weights[:, 8] = -vel_gain
    bias = np.full(4, height_gain)
    obs, _ = env.reset(seed=seed)
    total = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        action = np.clip(weights @ obs + bias, -1.0, 1.0).astype(np.float32)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--height-gain", type=float, default=0.319)
    parser.add_argument("--vel-gain", type=float, default=0.443)
    args = parser.parse_args()
    if args.baseline:
        height_gain, vel_gain = 0.30, 0.40
    else:
        height_gain, vel_gain = args.height_gain, args.vel_gain
    env = HoverAviary(ctrl_freq=48)
    returns = [episode(env, height_gain, vel_gain, seed) for seed in args.seeds]
    env.close()
    print(f"mean_return {float(np.mean(returns)):.3f}")


if __name__ == "__main__":
    main()
