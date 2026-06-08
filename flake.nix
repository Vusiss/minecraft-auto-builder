{
  description = "RL Minecraft Auto-Builder — training on NixOS/Linux, inference on macOS/Linux";

  inputs = {
    nixpkgs.url     = "github:NixOS/nixpkgs/nixos-25.05";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachSystem
      [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ]
      (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };

          isLinux  = pkgs.stdenv.isLinux;
          isDarwin = pkgs.stdenv.isDarwin;

          # ── packages ────────────────────────────────────────────────────────
          commonPkgs = with pkgs; [
            jdk21
            python311
            python311Packages.pip
            python311Packages.virtualenv
            gcc cmake pkg-config
            zlib git curl
            glm   # GLM headers — offline cmake (no GitHub clone)
          ];

          # Full training stack: OpenGL, X11, audio synthesis
          linuxPkgs = with pkgs; [
            libGL libGLU glew glfw libglvnd
            xvfb-run
            xorg.libX11 xorg.libXrandr xorg.libXinerama
            xorg.libXcursor xorg.libXi xorg.libXext
            libpng flite
          ];

          # Inference only: GLFW with Cocoa backend; OpenGL/Metal from macOS itself
          darwinPkgs = with pkgs; [
            glfw libpng
          ];

          # ── environment variables ────────────────────────────────────────────
          commonEnv = {
            JAVA_HOME       = pkgs.jdk21.home;
            CC              = "${pkgs.gcc}/bin/gcc";
            CXX             = "${pkgs.gcc}/bin/g++";
            GRADLE_OPTS     = "-Dorg.gradle.daemon=false";
            GLM_INCLUDE_DIR = "${pkgs.glm}/include";
          };

          linuxEnv = commonEnv // {
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (with pkgs; [
              libGL libGLU glew glfw libglvnd
              xorg.libX11 xorg.libXrandr xorg.libXinerama
              xorg.libXcursor xorg.libXi xorg.libXext
              zlib flite stdenv.cc.cc.lib   # libstdc++ for PyTorch
            ]);
          };

          darwinEnv = commonEnv;
          # DYLD_LIBRARY_PATH is intentionally absent — system frameworks are
          # resolved automatically; setting it breaks SIP-hardened processes.

          # ── shell hooks ──────────────────────────────────────────────────────
          venvHook = ''
            export VENV_DIR=".venv"
            EXPECTED_PYTHON=$(which python)

            if [ -d "$VENV_DIR" ]; then
              VENV_PYTHON=$(readlink -f "$VENV_DIR/bin/python" 2>/dev/null || echo "")
              if [ "$VENV_PYTHON" != "$EXPECTED_PYTHON" ]; then
                echo ">>> Venv uses wrong Python — removing and recreating..."
                chmod -R u+w "$VENV_DIR" 2>/dev/null || true
                rm -rf "$VENV_DIR"
              fi
            fi

            [ ! -d "$VENV_DIR" ] && python -m venv "$VENV_DIR"
            source "$VENV_DIR/bin/activate"
            pip install --upgrade pip -q
          '';

          # PyTorch nightly + CUDA 12.8 required for RTX 5070 Ti (Blackwell sm_120).
          # cu124 does not support sm_120; nightly cu128 does.
          linuxPyHook = ''
            # cmake ≥4.0 on NixOS needs the toolchain file to avoid link failures
            # in try_compile (libstdc++ lives in the nix store, not /usr/lib).
            # Set via shellHook so $PWD resolves to the real project dir at runtime,
            # not a frozen nix store path (which changes hash on every flake rebuild).
            export CMAKE_TOOLCHAIN_FILE="$PWD/nixos-cmake-toolchain.cmake"

            export LD_LIBRARY_PATH="/run/opengl-driver/lib:/run/opengl-driver-32/lib:$LD_LIBRARY_PATH"

            # Force Mesa EGL — avoids SIGSEGV in libEGL_nvidia.so.0 on XWayland
            export __EGL_VENDOR_LIBRARY_FILENAMES="${pkgs.mesa}/share/glvnd/egl_vendor.d/50_mesa.json"

            if ! python -c "
import torch, sys, re
try:
    import torchvision
    td  = re.search(r'dev(\d+)', torch.__version__)
    tvd = re.search(r'dev(\d+)', torchvision.__version__)
    same_date = td and tvd and td.group(1) == tvd.group(1)
except ImportError:
    same_date = False
ok = (torch.cuda.is_available()
      and torch.cuda.get_device_capability()[0] >= 12
      and '+cu128' in torch.__version__
      and same_date)
sys.exit(0 if ok else 1)" 2>/dev/null; then
              echo ">>> Installing PyTorch nightly (CUDA 12.8, Blackwell sm_120)..."
              pip uninstall torch torchvision -y 2>/dev/null || true
              pip install --pre torch \
                --index-url https://download.pytorch.org/whl/nightly/cu128
              # Derive matching torchvision version (TV minor = torch minor + 15)
              TV_MINOR=$(python -c "import torch; print(int(torch.__version__.split('.')[1]) + 15)")
              TV_DATE=$(python -c "import re,torch; m=re.search(r'dev(\d+)',torch.__version__); print(m.group(1))")
              TV_CUDA=$(python -c "import re,torch; m=re.search(r'(\+cu\d+)',torch.__version__); print(m.group(1) if m else '+cu128')")
              pip install --pre "torchvision==0.$TV_MINOR.0.dev$TV_DATE$TV_CUDA" \
                --index-url https://download.pytorch.org/whl/nightly/cu128 --no-deps 2>/dev/null \
              || pip install --pre torchvision \
                --index-url https://download.pytorch.org/whl/nightly/cu128 --no-deps
            fi

            [ -f requirements.txt ] && pip install -r requirements.txt -q
          '';

          # macOS: MPS on Apple Silicon, CPU on Intel. No CUDA, no NVIDIA packages.
          darwinPyHook = ''
            if ! python -c "import torch" 2>/dev/null; then
              echo ">>> Installing PyTorch (macOS — MPS/CPU)..."
              pip uninstall torch torchvision -y 2>/dev/null || true
              pip install torch torchvision
            fi

            # Use requirements-macos.txt when present; otherwise filter the full
            # requirements.txt to drop Linux-only CUDA and NVIDIA wheel names.
            if [ -f requirements-macos.txt ]; then
              pip install -r requirements-macos.txt -q
            elif [ -f requirements.txt ]; then
              echo ">>> Installing deps (filtering CUDA/NVIDIA packages)..."
              grep -vE "^(nvidia-|cuda-)" requirements.txt \
                | pip install -r /dev/stdin -q
            fi
          '';

          bannerHook = ''
            echo ""
            echo "╔══════════════════════════════════════╗"
            echo "║       RL-Minecraft (Hybrid)         ║"
            echo "╠══════════════════════════════════════╣"
            printf "║  Python:  %-27s ║\n" "$(python --version 2>&1)"
            printf "║  Java:    %-27s ║\n" "$(java -version 2>&1 | head -1 | cut -d'"' -f2)"
            printf "║  Torch:   %-27s ║\n" "$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'not installed')"
            printf "║  CUDA:    %-27s ║\n" "$(python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null || echo 'N/A')"
            printf "║  MPS:     %-27s ║\n" "$(python -c 'import torch; print(torch.backends.mps.is_available())' 2>/dev/null || echo 'N/A')"
            echo "╚══════════════════════════════════════╝"
            echo ""
          '';

        in {
          devShells.default = pkgs.mkShell (
            {
              name     = "rl-minecraft";
              packages = commonPkgs
                ++ pkgs.lib.optionals isLinux  linuxPkgs
                ++ pkgs.lib.optionals isDarwin darwinPkgs;
              shellHook = venvHook
                + (if isLinux then linuxPyHook else darwinPyHook)
                + bannerHook;
            }
            // (if isLinux then linuxEnv else darwinEnv)
          );
        }
      );
}
