{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:

pkgs.mkShell {
  name = "rl-minecraft";

  packages = with pkgs; [
    jdk21

    # Python base (no packages baked in)
    python311
    python311Packages.pip
    python311Packages.virtualenv

    # OpenGL stack
    libGL
    libGLU
    glew
    glfw
    libglvnd

    xvfb-run
    xorg.libX11
    xorg.libXrandr
    xorg.libXinerama
    xorg.libXcursor
    xorg.libXi
    xorg.libXext

    # Native build deps
    gcc
    cmake
    pkg-config
    zlib
    libpng
    flite
    git
    curl
    glm             # GLM headers — provided to cmake offline (no GitHub clone)
  ];

  JAVA_HOME    = pkgs.jdk21.home;

  # Explicit compiler paths so cmake (≥4.0) finds them even when launched
  # transitively by Gradle — cmake 4.x no longer reliably probes PATH alone.
  CC  = "${pkgs.gcc}/bin/gcc";
  CXX = "${pkgs.gcc}/bin/g++";

  # Disable the Gradle daemon so every build inherits the current shell
  # environment (PATH, CC, CXX). Without this a stale daemon started outside
  # nix-shell can have a different environment and fail to find the compiler.
  GRADLE_OPTS = "-Dorg.gradle.daemon=false";

  # cmake 4.x try_compile links an executable, which fails on NixOS because
  # libstdc++ is in the nix store, not /usr/lib.  The toolchain file switches
  # the try_compile target to STATIC_LIBRARY (compile-only, no link step).
  CMAKE_TOOLCHAIN_FILE = "${toString ./.}/nixos-cmake-toolchain.cmake";

  # GLM include root so Python's clean_build_caches() can populate _deps/glm-src
  # from nix instead of git-cloning from GitHub.
  GLM_INCLUDE_DIR = "${pkgs.glm}/include";

  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.libGL
    pkgs.libGLU
    pkgs.glew
    pkgs.glfw
    pkgs.libglvnd
    pkgs.xorg.libX11
    pkgs.xorg.libXrandr
    pkgs.xorg.libXinerama
    pkgs.xorg.libXcursor
    pkgs.xorg.libXi
    pkgs.xorg.libXext
    pkgs.zlib
    pkgs.flite
    pkgs.stdenv.cc.cc.lib   # libstdc++ — required by PyTorch
  ];

  shellHook = ''
    export VENV_DIR=".venv"

    # NixOS: NVIDIA drivers live in /run/opengl-driver
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:/run/opengl-driver-32/lib:$LD_LIBRARY_PATH"

    # FIX: black window / crash in libEGL_nvidia.so.0 (Blackwell + XWayland)
    # libEGL_nvidia.so.0 crashes (SIGSEGV) during EGL initialisation by Java/LWJGL.
    # Force Mesa EGL — more stable on X11/XWayland, avoids the NVIDIA EGL crash.
    export __EGL_VENDOR_LIBRARY_FILENAMES="${pkgs.mesa}/share/glvnd/egl_vendor.d/50_mesa.json"
    # If Mesa EGL also shows a black window, uncomment the line below (forces software rendering):
    # export LIBGL_ALWAYS_SOFTWARE=1

    # Check whether the venv exists and uses the correct Python from Nix
    EXPECTED_PYTHON=$(which python)
    if [ -d "$VENV_DIR" ]; then
      VENV_PYTHON=$(readlink -f "$VENV_DIR/bin/python" 2>/dev/null || echo "")
      if [ "$VENV_PYTHON" != "$EXPECTED_PYTHON" ]; then
        echo ">>> Venv uses wrong Python — removing and recreating..."
        rm -rf "$VENV_DIR"
      fi
    fi

    if [ ! -d "$VENV_DIR" ]; then
      echo ">>> Creating virtualenv..."
      python -m venv "$VENV_DIR"
    fi

    source $VENV_DIR/bin/activate

    pip install --upgrade pip -q

    # PyTorch nightly with CUDA 12.8 — required for RTX 5070 Ti (Blackwell, sm_120)
    # cu124 does not support sm_120; nightly cu128 does
    if ! python -c "import torch; import sys; sys.exit(0 if torch.cuda.get_device_capability()[0] >= 12 and '+cu128' in torch.__version__ else 1)" 2>/dev/null; then
      echo ">>> Installing PyTorch nightly (CUDA 12.8, Blackwell sm_120 support)..."
      pip uninstall torch torchvision -y 2>/dev/null || true
      pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
      pip install --pre torchvision --index-url https://download.pytorch.org/whl/nightly/cu128 --no-deps
    fi

    # Remaining packages
    if [ -f requirements.txt ]; then
      echo ">>> Installing remaining dependencies..."
      pip install -r requirements.txt -q
    fi

    echo ""
    echo "╔══════════════════════════════════════╗"
    echo "║       RL-Minecraft (Hybrid)         ║"
    echo "╠══════════════════════════════════════╣"
    printf "║  Python:  %-27s ║\n" "$(python --version 2>&1)"
    printf "║  Java:    %-27s ║\n" "$(java -version 2>&1 | head -1 | cut -d'"' -f2)"
    printf "║  Torch:   %-27s ║\n" "$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'not installed')"
    printf "║  CUDA:    %-27s ║\n" "$(python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null || echo 'check after install')"
    echo "╚══════════════════════════════════════╝"
    echo ""
  '';
}