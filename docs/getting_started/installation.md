
=== "uv (recommended)"
    If you haven't already, visit the [uv installation page](https://docs.astral.sh/uv/getting-started/installation/) and follow the instructions for your operating system.

    1. Create a virtual environment. Replace `my_env` with whatever name you prefer.
    ```bash
    uv venv my_env
    ```

    2. Activate your environment.
    ```bash
    source my_env/bin/activate  # On Windows use: my_env\Scripts\activate
    ```

    3. Install BaderKit
    ```bash
    uv pip install baderkit
    ```

    4. Confirm the install by running the help command.
    ```bash
    baderkit --help
    ```

=== "conda"
    If you haven't already, install a conda environment manager such as [Anaconda](https://www.anaconda.com/download).

    1. Create a conda environment using the following command in your terminal.
    Replace `my_env` with whatever name you prefer.
    ```bash
    conda create -n my_env
    ```
    2. Activate your environment.
    ```bash
    conda activate my_env
    ```
    3. Install BaderKit.
    ```bash
    conda install -c conda-forge baderkit
    ```
    4. Confirm the install by running the help command.
    ```bash
    baderkit --help
    ```

=== "pip"
    We generally recommend using a virtual environment manager such as
    [Anaconda](https://www.anaconda.com/download) or [venv](https://docs.python.org/3/library/venv.html)
    to keep your Python work environments isolated. If you don't want to,
    you can still use pip so long as Python is installed.

    1. Install BaderKit with the following command in your terminal.
    ```bash
    pip install baderkit
    ```
    2. Confirm the install by running the help command
    ```bash
    baderkit --help
    ```

=== "Desktop App (Standalone Installer)"

    Self-contained **BaderKit Studio** desktop installers bundle Python and the
    `baderkit-server` sidecar so no Python setup is required:

    - **Windows (primary):** `.exe` (NSIS) / `.msi`
    - **Linux (primary):** `.deb` / `.AppImage`
    - **macOS (secondary):** `.dmg`

    !!! note "Unsigned Builds"
        Installers are currently unsigned. You may need to confirm the OS
        security prompt on first launch.

=== "GUI App (Python Package)"

    The lightweight multi-tab **BaderKit Studio** GUI runs directly in your
    browser with no PyQt5 or VTK required:

    === "uv"
        ```bash
        uv pip install "baderkit[gui]"
        baderkit gui
        ```

    === "pip"
        ```bash
        pip install "baderkit[gui]"
        baderkit gui
        ```

    For the legacy PyQt5/PyVistaQt window, install `baderkit[legacy-gui]` and run
    `baderkit gui --legacy-qt`.

=== "Optional DFT Automation"

    To enable OS keyring storage for Materials Project API keys and automated
    QE/GPAW workflows (engines themselves are installed on demand into
    `~/.baderkit/envs/`):

    ```bash
    pip install "baderkit[dft]"
    baderkit dft status
    ```