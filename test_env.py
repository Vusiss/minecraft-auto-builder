"""
Test środowiska craftground.
Uruchom: python test_env.py
Bez monitora: xvfb-run python test_env.py
"""

import sys


def check_imports():
    print("=== Sprawdzam importy ===")
    packages = [
        ("numpy", "np"),
        ("torch", "torch"),
        ("gymnasium", "gym"),
        ("stable_baselines3", "sb3"),
        ("tensorboard", "tb"),
        ("craftground", "cg"),
    ]

    all_ok = True
    for pkg, alias in packages:
        try:
            __import__(pkg)
            print(f"  OK  {pkg}")
        except ImportError as e:
            print(f"  BRAK {pkg}: {e}")
            all_ok = False

    return all_ok


def check_torch():
    print("\n=== Sprawdzam PyTorch ===")
    import torch
    import warnings
    print(f"  Wersja: {torch.__version__}")
    print(f"  CUDA dostępna: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability()
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Compute capability: sm_{cap[0]}{cap[1]}")
        print(f"  CUDA wersja: {torch.version.cuda}")
        if cap[0] >= 12 and "cu128" not in torch.__version__:
            print("  UWAGA: RTX 5070 Ti (sm_120) wymaga PyTorch nightly cu128!")
            print("         Uruchom ponownie nix-shell — zainstaluje właściwą wersję.")

    # Test obliczeń na GPU
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = torch.randn(512, 512)
        if torch.cuda.is_available():
            x = x.cuda()
        y = x @ x.T
    print(f"  Test mnożenia macierzy: OK (device={y.device})")


def check_craftground():
    print("\n=== Sprawdzam craftground ===")
    try:
        import importlib.metadata
        import craftground  # noqa: F401
        version = importlib.metadata.version("craftground")
        print(f"  Wersja craftground: {version}")
        print(f"  craftground.make dostępne: {callable(craftground.make)}")
    except Exception as e:
        print(f"  Błąd: {e}")
        return False
    return True


def run_env_test():
    print("\n=== Test środowiska Minecraft ===")
    print("  Uruchamiam serwer (pierwsze uruchomienie pobiera ~200MB)...")

    try:
        import craftground
        from craftground import InitialEnvironmentConfig
        from craftground.initial_environment_config import WorldType, GameMode, Difficulty

        config = InitialEnvironmentConfig(
            image_width=320,
            image_height=180,
            world_type=WorldType.SUPERFLAT,
            gamemode=GameMode.CREATIVE,
            difficulty=Difficulty.PEACEFUL,
            hud_hidden=True,
            render_distance=4,
            simulation_distance=4,
        )

        env = craftground.make(
            initial_env_config=config,
            port=8023,
            verbose=False,
        )

        print("  Serwer uruchomiony!")
        print(f"  Action space:      {env.action_space}")
        print(f"  Observation space: {env.observation_space}")

        obs, info = env.reset()
        if isinstance(obs, dict):
            for k, v in obs.items():
                shape = v.shape if hasattr(v, 'shape') else type(v)
                print(f"  obs['{k}'] shape: {shape}")
        else:
            print(f"  Reset OK, obs shape: {obs.shape if hasattr(obs, 'shape') else type(obs)}")

        print("  Wykonuję 20 losowych kroków...")
        total_reward = 0.0
        for i in range(20):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            if done or truncated:
                obs, info = env.reset()

        print(f"  Łączna nagroda: {total_reward:.3f}")
        print("  Test środowiska: OK")

        env.close()
        return True

    except Exception as e:
        import traceback
        print(f"  Błąd środowiska: {e}")
        traceback.print_exc()
        return False


def main():
    print("RL-Minecraft — test środowiska")
    print("=" * 40)

    ok = check_imports()
    if not ok:
        print("\nBrakuje pakietów. Sprawdź czy jesteś w nix-shell.")
        sys.exit(1)

    check_torch()
    check_craftground()

    run_minecraft = input("\nUruchomić test Minecrafta? (wymaga działającego X11 lub xvfb) [t/N]: ")
    if run_minecraft.strip().lower() == "t":
        success = run_env_test()
        if success:
            print("\nWszystko działa! Możesz zacząć trening.")
        else:
            print("\nImporty OK, ale Minecraft nie wystartował.")
            print("Uruchom: xvfb-run python test_env.py")
    else:
        print("\nPominięto test Minecrafta.")
        print("Importy i PyTorch działają poprawnie.")


if __name__ == "__main__":
    main()
