# agent-lab

生产级 LLM 应用学习项目：流式网关 → RAG → Agent/MCP → Text-to-SQL → 全栈上线。

## 当前进度

- [x] 0.1 项目骨架、依赖与配置管理
- [ ] 0.2 日志、异常体系与结构化错误响应

## 环境要求

- Linux（Debian 12 / Ubuntu 22.04 LTS），bash 5+
- uv（负责 Python 版本与依赖）
- git（提交与 pre-commit 需要）

## 快速开始

```bash
# 1. 安装 Python 3.12（uv 自动下载，不依赖系统 python3）
uv python install 3.12

# 2. 安装依赖（含开发依赖）
uv sync

# 3. 准备本地配置（.env 只允许属主读写）
cp .env.example .env
chmod 600 .env
# 然后编辑 .env，填入 DEEPSEEK_API_KEY_DEV 与 DEEPSEEK_API_KEY_BATCH

# 4. 启动
uv run uvicorn app.main:app --reload

# 5. 打开 http://127.0.0.1:8000/docs
```

## 常用命令

| 用途 | 命令 |
|---|---|
| 启动开发服务 | `uv run uvicorn app.main:app --reload` |
| 跑测试 | `uv run pytest` |
| Lint | `uv run ruff check .` |
| 格式化 | `uv run ruff format .` |
| 类型检查 | `uv run mypy app` |
| 安装提交钩子 | `uv run pre-commit install` |

## 目录结构

```text
agent-lab/
├── app/
│   ├── core/          # 配置、日志、异常（后续步骤逐步加入）
│   └── main.py        # 应用入口
├── tests/
├── pyproject.toml
├── .env.example
└── README.md
```

## 配置说明

- 所有配置项定义在 `app/core/config.py`，不散落在业务代码里；
- 本地配置写 `.env`（从 `.env.example` 复制），`.env` 不进 Git；
- Key 按用途拆分：学习期只需要 `DEEPSEEK_API_KEY_DEV` 与 `DEEPSEEK_API_KEY_BATCH`；
- 启动时会校验：缺 Key、超时关系不合法、生产环境开 debug，都会直接启动失败。

## 验收

- [ ] `uv run pytest` 全部通过
- [ ] `uv run ruff check .` 无告警
- [ ] `uv run mypy app` 无错误
- [ ] 访问 `/` 返回服务信息