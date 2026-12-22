# Windows setup with WSL2

## 1. Install Ubuntu

In PowerShell, opened as Administrator:

```powershell
wsl --install -d Ubuntu-24.04
```

Restart if asked, open Ubuntu, and create a Linux username and password.

## 2. Set the memory limit

WSL gets half of the Windows RAM by default. In PowerShell, run
`notepad $env:USERPROFILE\.wslconfig` and save:

```ini
[wsl2]
memory=12GB
swap=16GB
```

Run `wsl --shutdown`, then open Ubuntu again.

## 3. Check the GPU

In Ubuntu:

```bash
nvidia-smi
```

The Windows driver already serves WSL. **Do not install an NVIDIA driver inside
Ubuntu**, because it would overwrite the one shared by Windows. The CUDA toolkit
is not needed either: PyTorch brings its own CUDA libraries.

## 4. Install the tools

```bash
sudo apt update
sudo apt install -y git make ffmpeg unzip curl
curl -LsSf https://astral.sh/uv/install.sh | sh
exec bash
```

## 5. Keep the project in the Linux home folder

Use `~/projects`, not `/mnt/c` or `/mnt/d`. Windows drives are much slower from
WSL when reading many small files, which would leave the GPU waiting for data.
