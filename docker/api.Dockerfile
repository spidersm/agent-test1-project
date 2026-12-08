# 文件：docker/api.Dockerfile
# 作用：两阶段构建生产镜像。builder 装依赖，runtime 只保留运行所需内容。
#
# 说明：不使用 # syntax 指令。RUN --mount=type=cache 属于 BuildKit 的默认能力，
# Docker Engine 23+ 直接支持；把 # syntax 写在这里反而会落在文件注释之后而失效。

# ---------------------------------------------------------------- builder
FROM python:3.12-slim AS builder

# 直接从官方 uv 镜像拷贝二进制，避免在镜像里再跑一次安装脚本
COPY --from=ghcr.m.daocloud.io/astral-sh/uv:0.9 /uv /bin/uv

# UV_COMPILE_BYTECODE：预编译 .pyc，容器启动更快
# UV_LINK_MODE=copy：跨层复制虚拟环境时用复制而不是硬链接，避免文件丢失
# UV_PYTHON_DOWNLOADS=0：禁止 uv 下载 Python，镜像里已经有 3.12
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /srv

# 先只拷贝依赖清单：只要清单不变，下面这层 uv sync 就能命中缓存
COPY pyproject.toml uv.lock README.md ./
# 强制把锁文件里写死的 files.pythonhosted.org 换成阿里源
RUN sed -i 's|https://files.pythonhosted.org|https://mirrors.aliyun.com/pypi|g' uv.lock
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# 代码最后拷贝：改代码只会让这一层失效，不会重装依赖
COPY app ./app

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim AS runtime

# PYTHONUNBUFFERED：日志不缓冲，容器里立刻能看到输出
# PYTHONDONTWRITEBYTECODE：容器里代码只读，写 .pyc 没有收益
# PATH：让 CMD / HEALTHCHECK 直接找到虚拟环境里的可执行文件
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/srv/.venv/bin:$PATH"

# 创建系统用户：不给登录 shell、不给 home 目录写权限
RUN groupadd --system app && useradd --system --gid app --home /srv app

WORKDIR /srv

# --chown：文件属主直接给 app，否则应用以非 root 运行时可能无法读取
COPY --from=builder --chown=app:app /srv/.venv /srv/.venv
COPY --from=builder --chown=app:app /srv/app /srv/app

USER app

EXPOSE 8000

# Docker 引擎每 30 秒调一次 /healthz；连续 3 次失败把容器标记为 unhealthy
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"

# 生产用 2 个 worker；worker 数一般取 CPU 核数，5.4 压测时再调整
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]