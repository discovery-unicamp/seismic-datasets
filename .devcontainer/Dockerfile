FROM python:3.10-slim-bullseye

ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# Install needed apt packages
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl ffmpeg git unzip wget sudo ssh htop tmux && \
    rm -rf /var/lib/apt/lists/* && ldconfig && apt autoremove -y && apt clean

# Create user and setup sudo
RUN groupadd --gid $USER_GID $USERNAME && \
    useradd --uid $USER_UID --gid $USER_GID -m $USERNAME && \
    echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/$USERNAME && chmod 0440 /etc/sudoers.d/$USERNAME && \
    groupmod --gid $USER_GID $USERNAME && usermod --uid $USER_UID --gid $USER_GID $USERNAME && \
    chown -R $USER_UID:$USER_GID /home/$USERNAME

# Add ~/.local/bin to PATH in .bashrc
RUN echo 'export PATH="$HOME/.local/bin:$PATH"' >> /home/$USERNAME/.bashrc

# Change default shell to bash
RUN chsh --shell /bin/bash $USERNAME

USER $USERNAME
WORKDIR /home/$USERNAME

# Install Python dependencies
RUN python -m pip install --upgrade pip && \
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 && \
    pip install matplotlib>=3.10.3 numpy>=2.3.1 pip>=25.1.1 plotly>=6.2.0 pandas>=2.2 scikit-learn>=1.7.0 scipy>=1.16.0 segyio>=1.7 tqdm>=4.67.1 zarr>=3.0.10 kaleido>=0.2.1 minerva-ml>=0.3.7 ipykernel>=7.2.0 notebook ipywidgets h5py nvitop
