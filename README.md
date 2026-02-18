## Installation

1. Install proxychains:

```bash
git clone https://github.com/rofl0r/proxychains-ng.git
cd proxychains-ng
./configure --prefix=$HOME/.local
make
make install
```
It should install proxychains in your home (`~/.local/bin`).

2. Install rathole

```bash
mkdir -p ~/rathole
cd ~/rathole
wget https://github.com/rapiz1/rathole/releases/latest/download/rathole-x86_64-unknown-linux-gnu.zip
unzip rathole-x86_64-unknown-linux-gnu.zip
chmod +x rathole
```


3. Environment varibales

```bash
export VPS_IP=<your-vps>
export SSH_KEY=<your-key>
```

Or create a `dot.env` file in the root directory of the project:
```
VPS_IP=<your-vps>
SSH_KEY=<your-key>
```

4. Install vllm

```bash
pip install vllm ray
```

## Start a server on SLURM:

```bash
sbatch slurm.sbatch
```

The model should be available on `VPS_IP:18080`.

