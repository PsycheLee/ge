FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG USERNAME=cann
ARG USER_UID=1000
ARG USER_GID=1000

SHELL ["/bin/bash", "-c"]

RUN cp /etc/apt/sources.list /etc/apt/sources.list.bak \
    && arch="$(dpkg --print-architecture)" \
    && if [[ "${arch}" == "amd64" || "${arch}" == "i386" ]]; then \
         mirror_root="http://mirrors.tuna.tsinghua.edu.cn/ubuntu"; \
       else \
         mirror_root="http://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports"; \
       fi \
    && cat <<EOF > /etc/apt/sources.list
deb ${mirror_root}/ jammy main restricted universe multiverse
deb ${mirror_root}/ jammy-updates main restricted universe multiverse
deb ${mirror_root}/ jammy-backports main restricted universe multiverse
deb ${mirror_root}/ jammy-security main restricted universe multiverse
EOF

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        autoconf \
        automake \
        bash \
        build-essential \
        ca-certificates \
        ccache \
        clang-format \
        cmake \
        curl \
        g++ \
        gcc \
        git \
        gperf \
        less \
        lcov \
        libasan8 \
        libgraph-easy-perl \
        libtool \
        locales \
        nodejs \
        npm \
        patch \
        pkg-config \
        python3 \
        python3-dev \
        python3-pip \
        python3-setuptools \
        python3-venv \
        sudo \
        unzip \
        vim \
        wget \
    && rm -rf /var/lib/apt/lists/*

RUN locale-gen en_US.UTF-8 zh_CN.UTF-8 \
    && update-locale LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8

RUN mkdir -p /etc/pip \
    && cat <<'EOF' > /etc/pip.conf
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
trusted-host = pypi.tuna.tsinghua.edu.cn
timeout = 120
EOF

RUN npm config set registry https://registry.npmmirror.com \
    && npm config set fund false \
    && npm config set audit false

RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir \
        coverage \
        cloudpickle \
        jinja2 \
        numpy \
        "pybind11>=2.13.6,<3.0.0" \
        "setuptools>=59.0.1" \
        "wheel>=0.37.1"

RUN groupadd --gid "${USER_GID}" "${USERNAME}" \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" --create-home --shell /bin/bash "${USERNAME}" \
    && usermod -aG sudo "${USERNAME}" \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USERNAME}" \
    && chmod 0440 "/etc/sudoers.d/${USERNAME}" \
    && mkdir -p /workspace/ge \
    && chown -R "${USERNAME}:${USERNAME}" /workspace

RUN npm config --global set registry https://registry.npmmirror.com

ENV LANG=en_US.UTF-8
ENV LC_ALL=en_US.UTF-8
ENV CCACHE_DIR=/home/${USERNAME}/.ccache
ENV PATH=/home/${USERNAME}/.local/bin:${PATH}

USER cann
WORKDIR /workspace/ge

CMD ["/bin/bash"]
