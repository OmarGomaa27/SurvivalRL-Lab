from survivalrl.envs.survival_env import SurvivalEnv


def main():
    env = SurvivalEnv()
    obs, info = env.reset()

    total_reward = 0.0

    for step in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            break

    print("Smoke test finished.")
    print("Steps:", step + 1)
    print("Total reward:", total_reward)
    print("Final info:", info)

    env.close()


if __name__ == "__main__":
    main()