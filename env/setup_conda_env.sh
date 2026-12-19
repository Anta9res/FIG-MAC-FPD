#!/bin/bash

# 新服务器conda环境配置脚本
# 基于environment.yml文件创建vllm环境

set -e  # 遇到错误时退出

echo "开始配置conda环境..."

# 0. 清理conda缓存和修复损坏的包
echo "步骤0: 清理conda缓存..."
conda clean --all -y
conda clean --packages -y
conda clean --tarballs -y

# 1. 创建conda环境并安装基础包
echo "步骤1: 创建conda环境并安装基础包..."
conda create -n vllm python=3.10.18 -y

# 激活环境
echo "激活环境..."
source activate vllm
# 或者使用: conda activate vllm

# 2. 添加conda channels（使用清华镜像源）
echo "步骤2: 配置conda channels..."
conda config --env --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free
conda config --env --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda config --env --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --env --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
conda config --env --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/pytorch/
conda config --env --add channels defaults

# 3. 安装conda包（使用--force-reinstall确保包完整性）
echo "步骤3: 安装conda包..."
conda install -y --force-reinstall \
    _libgcc_mutex=0.1=main \
    _openmp_mutex=5.1=1_gnu \
    bzip2=1.0.8=h5eee18b_6 \
    ca-certificates=2025.7.15=h06a4308_0 \
    expat=2.7.1=h6a678d5_0 \
    ld_impl_linux-64=2.40=h12ee557_0 \
    libffi=3.4.4=h6a678d5_1 \
    libgcc-ng=11.2.0=h1234567_1 \
    libgomp=11.2.0=h1234567_1 \
    libstdcxx-ng=11.2.0=h1234567_1 \
    libuuid=1.41.5=h5eee18b_0 \
    libxcb=1.17.0=h9b100fa_0 \
    ncurses=6.5=h7934f7d_0 \
    openssl=3.0.17=h5eee18b_0 \
    pip=25.2=pyhc872135_0 \
    pthread-stubs=0.3=h0ce48e5_1 \
    readline=8.3=hc2a1206_0 \
    setuptools=78.1.1=py310h06a4308_0 \
    sqlite=3.50.2=hb25bd0a_1 \
    tk=8.6.15=h54e0aa7_0 \
    wheel=0.45.1=py310h06a4308_0 \
    xorg-libx11=1.8.12=h9b100fa_1 \
    xorg-libxau=1.0.12=h9b100fa_0 \
    xorg-libxdmcp=1.1.5=h9b100fa_0 \
    xorg-xorgproto=2024.1=h5eee18b_1 \
    xz=5.6.4=h5eee18b_1 \
    zlib=1.2.13=h5eee18b_1

# 4. 升级pip
echo "步骤4: 升级pip..."
pip install --upgrade pip

# 5. 安装PyTorch相关包（优先安装，因为其他包可能依赖它们）
echo "步骤5: 安装PyTorch相关包..."
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1

# 6. 安装NVIDIA CUDA相关包
echo "步骤6: 安装NVIDIA CUDA相关包..."
pip install \
    nvidia-cublas-cu12==12.6.4.1 \
    nvidia-cuda-cupti-cu12==12.6.80 \
    nvidia-cuda-nvrtc-cu12==12.6.77 \
    nvidia-cuda-runtime-cu12==12.6.77 \
    nvidia-cudnn-cu12==9.5.1.17 \
    nvidia-cufft-cu12==11.3.0.4 \
    nvidia-cufile-cu12==1.11.1.6 \
    nvidia-curand-cu12==10.3.7.77 \
    nvidia-cusolver-cu12==11.7.1.2 \
    nvidia-cusparse-cu12==12.5.4.2 \
    nvidia-cusparselt-cu12==0.6.3 \
    nvidia-nccl-cu12==2.26.2 \
    nvidia-nvjitlink-cu12==12.6.85 \
    nvidia-nvtx-cu12==12.6.77

# 7. 安装需要torch依赖的包（如flash-attn）
echo "步骤7: 安装需要torch依赖的包..."
pip install flash-attn==2.8.3
pip install triton==3.3.1
pip install xformers==0.0.31

# 8. 安装其他核心机器学习包
echo "步骤8: 安装核心机器学习包..."
pip install \
    numpy==1.26.4 \
    scipy==1.15.3 \
    pandas==2.3.2 \
    scikit-learn==1.7.1 \
    matplotlib==3.10.6 \
    transformers==4.55.0 \
    tokenizers==0.21.1 \
    accelerate==1.7.0 \
    datasets==3.6.0 \
    safetensors==0.5.3 \
    huggingface-hub==0.34.4

# 9. 安装vLLM和相关包
echo "步骤9: 安装vLLM和相关包..."
pip install vllm==0.10.1.1

# 10. 安装剩余的pip包（按字母顺序分批安装以避免冲突）
echo "步骤10: 安装剩余的pip包..."

# 第一批：基础工具包
pip install \
    aiofiles==24.1.0 \
    aiohappyeyeballs==2.6.1 \
    aiohttp==3.12.15 \
    aiosignal==1.4.0 \
    annotated-types==0.7.0 \
    antlr4-python3-runtime==4.9.3 \
    anyio==4.10.0 \
    astor==0.8.1 \
    async-timeout==5.0.1 \
    attrs==25.3.0

# 第二批：音频和媒体处理
pip install \
    audioread==3.0.1 \
    av==15.1.0 \
    librosa==0.11.0 \
    opencv-python-headless==4.12.0.88 \
    pillow==11.3.0 \
    pydub==0.25.1 \
    soundfile==0.13.1 \
    soxr==1.0.0

# 第三批：数据处理和序列化
pip install \
    bitsandbytes==0.47.0 \
    blake3==1.0.5 \
    brotli==1.1.0 \
    cachetools==6.2.0 \
    cbor2==5.7.0 \
    certifi==2025.8.3 \
    cffi==1.17.1 \
    charset-normalizer==3.4.3 \
    click==8.2.1 \
    cloudpickle==3.1.1

# 第四批：计算和科学计算
pip install \
    compressed-tensors==0.10.2 \
    contourpy==1.3.2 \
    cupy-cuda12x==13.6.0 \
    cycler==0.12.1 \
    decorator==5.2.1 \
    depyf==0.19.0 \
    dill==0.3.8 \
    diskcache==5.6.3 \
    distro==1.9.0

# 第五批：网络和API
pip install \
    dnspython==2.8.0 \
    docstring-parser==0.17.0 \
    einops==0.8.1 \
    email-validator==2.3.0 \
    exceptiongroup==1.3.0 \
    fastapi==0.116.1 \
    fastapi-cli==0.0.10 \
    fastapi-cloud-cli==0.1.5 \
    fastrlock==0.8.3

# 第六批：文件和系统工具
pip install \
    ffmpy==0.6.1 \
    filelock==3.19.1 \
    fire==0.7.1 \
    fonttools==4.59.2 \
    frozenlist==1.7.0 \
    fsspec==2025.3.0 \
    gguf==0.17.1

# 第七批：UI和Web框架
pip install \
    gradio==5.42.0 \
    gradio-client==1.11.1 \
    groovy==0.1.2 \
    h11==0.16.0 \
    hf-transfer==0.1.9 \
    hf-xet==1.1.9 \
    httpcore==1.0.9 \
    httptools==0.6.4 \
    httpx==0.28.1

# 第八批：语言处理和解析
pip install \
    idna==3.10 \
    interegular==0.3.3 \
    jieba==0.42.1 \
    jinja2==3.1.6 \
    jiter==0.10.0 \
    joblib==1.5.2 \
    jsonschema==4.25.1 \
    jsonschema-specifications==2025.9.1 \
    kiwisolver==1.4.9

# 第九批：机器学习和AI工具
pip install \
    lark==1.2.2 \
    lazy-loader==0.4 \
    llguidance==0.7.30 \
    llvmlite==0.44.0 \
    lm-format-enforcer==0.10.12 \
    markdown-it-py==4.0.0 \
    markupsafe==3.0.2 \
    mdurl==0.1.2 \
    mistral-common==1.8.4

# 第十批：模型和数据处理
pip install \
    modelscope==1.29.2 \
    mpmath==1.3.0 \
    msgpack==1.1.1 \
    msgspec==0.19.0 \
    multidict==6.6.4 \
    multiprocess==0.70.16 \
    networkx==3.4.2 \
    ninja==1.13.0 \
    nltk==3.9.1

# 第十一批：数值计算
pip install \
    numba==0.61.2 \
    omegaconf==2.3.0 \
    openai==1.106.1 \
    openai-harmony==0.0.4 \
    orjson==3.11.3 \
    outlines-core==0.2.10 \
    packaging==25.0 \
    partial-json-parser==0.2.1.1.post6

# 第十二批：性能监控和系统工具
pip install \
    peft==0.15.2 \
    platformdirs==4.4.0 \
    pooch==1.8.2 \
    prometheus-client==0.22.1 \
    prometheus-fastapi-instrumentator==7.1.0 \
    propcache==0.3.2 \
    protobuf==6.32.0 \
    psutil==7.0.0

# 第十三批：Python工具和解析
pip install \
    py-cpuinfo==9.0.0 \
    pyarrow==21.0.0 \
    pybase64==1.4.2 \
    pycountry==24.6.1 \
    pycparser==2.22 \
    pydantic==2.11.7 \
    pydantic-core==2.33.2 \
    pydantic-extra-types==2.10.5

# 第十四批：Python标准库扩展
pip install \
    pygments==2.19.2 \
    pyparsing==3.2.3 \
    python-dateutil==2.9.0.post0 \
    python-dotenv==1.1.1 \
    python-json-logger==3.3.0 \
    python-multipart==0.0.20 \
    pytz==2025.2 \
    pyyaml==6.0.2

# 第十五批：消息队列和分布式计算
pip install \
    pyzmq==27.0.2 \
    ray==2.49.1 \
    referencing==0.36.2 \
    regex==2025.9.1 \
    requests==2.32.5 \
    rich==14.1.0 \
    rich-toolkit==0.15.1

# 第十六批：工具和实用程序
pip install \
    rignore==0.6.4 \
    rouge-chinese==1.0.3 \
    rpds-py==0.27.1 \
    ruff==0.12.12 \
    safehttpx==0.1.6 \
    semantic-version==2.10.0 \
    sentencepiece==0.2.1 \
    sentry-sdk==2.37.0

# 第十七批：系统和终端工具
pip install \
    setproctitle==1.3.7 \
    shellingham==1.5.4 \
    shtab==1.7.2 \
    six==1.17.0 \
    sniffio==1.3.1 \
    sse-starlette==3.0.2 \
    starlette==0.47.3 \
    sympy==1.14.0

# 第十八批：终端和类型工具
pip install \
    termcolor==3.1.0 \
    threadpoolctl==3.6.0 \
    tiktoken==0.11.0 \
    tomlkit==0.13.3 \
    tqdm==4.67.1 \
    trl==0.9.6 \
    typer==0.17.4

# 第十九批：类型和网络工具
pip install \
    typing-extensions==4.15.0 \
    typing-inspection==0.4.1 \
    tyro==0.8.14 \
    tzdata==2025.2 \
    urllib3==2.5.0 \
    uvicorn==0.35.0 \
    uvloop==0.21.0

# 第二十批：最后的工具包
pip install \
    watchfiles==1.1.0 \
    websockets==15.0.1 \
    xgrammar==0.1.21 \
    xxhash==3.5.0 \
    yarl==1.20.1

echo "环境配置完成！"
echo "环境名称: vllm"
echo "Python版本: 3.10.18"
echo ""
echo "激活环境命令:"
echo "conda activate vllm"
echo ""
echo "验证安装:"
echo "python -c \"import torch; print('PyTorch version:', torch.__version__)\""
echo "python -c \"import vllm; print('vLLM installed successfully')\""
echo "python -c \"import flash_attn; print('Flash Attention installed successfully')\""
