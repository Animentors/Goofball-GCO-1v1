# bob's build for Goofball GCO 1v1 (bob.toml), on the GGL template Fury, Galactus and Swishy use: GoofballBot and its
# launcher built natively for Linux, and cross-compiled for Windows with clang-cl, each against the botpack's own LibTorch
# (pytorch-archive r-1). Writes the package to stdout as one tar archive with both platform folders: the launcher,
# 000-runtime with the bot, its models and the collision meshes for the search. Nothing else goes in: no torch libraries
# (the botpack's shared torch-archive is used), no source, no training files.
FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl wget gnupg lsb-release \
        software-properties-common git cmake ninja-build xz-utils build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh && bash /tmp/llvm.sh 19 \
    && apt-get install -y --no-install-recommends clang-19 lld-19 llvm-19 && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH=/root/.cargo/bin:$PATH
RUN cargo install xwin --locked && xwin --accept-license splat --output /xwin && rm -rf .xwin-cache
RUN mkdir -p /opt/botpack-linux /opt/botpack-windows \
    && curl -fsSL https://github.com/VirxEC/pytorch-archive/releases/download/r-1/botpack_x86_64-linux.tar.xz | tar -xJ -C /opt/botpack-linux \
    && test -f /opt/botpack-linux/torch-archive/torch/share/cmake/Torch/TorchConfig.cmake \
    && curl -fsSL https://github.com/VirxEC/pytorch-archive/releases/download/r-1/botpack_x86_64-windows.tar.xz | tar -xJ -C /opt/botpack-windows \
    && test -f /opt/botpack-windows/torch-archive/torch/share/cmake/Torch/TorchConfig.cmake
COPY . /src

# Linux, natively with GCC.
RUN cmake -G Ninja -S /src -B /build-linux -DCMAKE_BUILD_TYPE=Release \
        -DLIBTORCH_ROOT=/opt/botpack-linux/torch-archive/torch \
    && cmake --build /build-linux --target GoofballBot GoofballLauncher

# Windows, cross-compiled. cpp-interface turns on one MSVC-only preprocessor flag that clang-cl doesn't need.
RUN sed -i '/Zc:preprocessor/d' /src/cpp-interface/library/CMakeLists.txt
RUN cmake -G Ninja -S /src -B /build-windows -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=/src/cmake/toolchain-clangcl.cmake \
        -DLIBTORCH_ROOT=/opt/botpack-windows/torch-archive/torch \
    && cmake --build /build-windows --target GoofballBot GoofballLauncher

RUN mkdir -p /out/x86_64-unknown-linux-gnu/000-runtime /out/x86_64-pc-windows-msvc/000-runtime \
    && cp /build-linux/GoofballGCO /out/x86_64-unknown-linux-gnu/ \
    && cp /build-linux/GoofballBot /out/x86_64-unknown-linux-gnu/000-runtime/ \
    && cp /build-windows/GoofballGCO.exe /out/x86_64-pc-windows-msvc/ \
    && cp /build-windows/GoofballBot.exe /out/x86_64-pc-windows-msvc/000-runtime/ \
    && for platform in x86_64-unknown-linux-gnu x86_64-pc-windows-msvc; do \
           cp -r /src/bob/runtime/. /out/$platform/000-runtime/ && cp /src/LICENSE /out/$platform/LICENSE.txt; \
       done

# Sorted, so 000-runtime comes before the launcher and bob picks the launcher as each platform's entry point.
ENTRYPOINT ["tar", "--sort=name", "-C", "/out", "-cf", "-", "x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"]
