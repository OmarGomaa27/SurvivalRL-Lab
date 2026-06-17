from gymnasium.utils.env_checker import check_env
from survivalrl.envs.survival_env import SurvivalEnv


def main():
    env = SurvivalEnv()
    check_env(env, warn=True)
    print("Environment check passed.")


if __name__ == "__main__":
    main()