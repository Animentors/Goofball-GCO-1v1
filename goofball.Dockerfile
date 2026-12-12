# bob's build for Goofball GCO 1v1 (bob.toml): cross-compiles GoofballBot and its launcher for Windows with clang-cl
# against the botpack's own LibTorch, then writes the package (launcher, 000-runtime with the bot, its models and the
# collision meshes for the search) to stdout as a tar archive. Nothing else goes in: no torch DLLs (the botpack's
# shared torch-archive is used), no source, no training files.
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
RUN mkdir -p /opt/botpack \
    && curl -sL https://github.com/VirxEC/pytorch-archive/releases/download/r-1/botpack_x86_64-windows.tar.xz | tar -xJ -C /opt/botpack \
    && test -f /opt/botpack/torch-archive/torch/share/cmake/Torch/TorchConfig.cmake
COPY . /src
RUN sed -i '/Zc:preprocessor/d' /src/cpp-interface/library/CMakeLists.txt
RUN cmake -G Ninja -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=/src/cmake/toolchain-clangcl.cmake \
        -DLIBTORCH_ROOT=/opt/botpack/torch-archive/torch \
    && cmake --build /build --target GoofballBot GoofballLauncher
RUN mkdir -p /out/x86_64-pc-windows-msvc/000-runtime \
    && cp /build/GoofballGCO.exe /out/x86_64-pc-windows-msvc/ \
    && cp /build/GoofballBot.exe /out/x86_64-pc-windows-msvc/000-runtime/ \
    && cp -r /src/bob/runtime/. /out/x86_64-pc-windows-msvc/000-runtime/ \
    && cp /src/LICENSE /out/x86_64-pc-windows-msvc/LICENSE.txt
ENTRYPOINT ["tar", "--sort=name", "-C", "/out", "-cf", "-", "x86_64-pc-windows-msvc"]
