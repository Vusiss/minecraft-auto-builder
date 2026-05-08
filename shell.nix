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
  ];

  JAVA_HOME = pkgs.jdk21.home;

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
    pkgs.stdenv.cc.cc.lib   # libstdc++ — wymagane przez PyTorch
  ];

  shellHook = ''
    export VENV_DIR=".venv"

    # NixOS: sterowniki NVIDIA są w /run/opengl-driver
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:/run/opengl-driver-32/lib:$LD_LIBRARY_PATH"

    if [ ! -d "$VENV_DIR" ]; then
      echo ">>> Creating virtualenv..."
      python -m virtualenv $VENV_DIR
    fi

    source $VENV_DIR/bin/activate

    pip install --upgrade pip -q

    # PyTorch nightly z CUDA 12.8 — wymagane dla RTX 5070 Ti (Blackwell, sm_120)
    # cu124 nie obsługuje sm_120, nightly cu128 tak
    if ! python -c "import torch; import sys; sys.exit(0 if torch.cuda.get_device_capability()[0] >= 12 and '+cu128' in torch.__version__ else 1)" 2>/dev/null; then
      echo ">>> Instaluję PyTorch nightly (CUDA 12.8, obsługa Blackwell sm_120)..."
      pip uninstall torch torchvision -y 2>/dev/null || true
      pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
    fi

    # Pozostałe pakiety
    if [ -f requirements.txt ]; then
      echo ">>> Instaluję pozostałe zależności..."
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