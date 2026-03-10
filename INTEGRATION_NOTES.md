# 本次联调前代码说明（PaperBanana-CN）

本文记录 PaperBanana-CN 在联调前接入新的模型提供商接口（`gemini_fastapi`）的实现要点，便于复现与维护。

## 接入目标

- 不改业务逻辑，只新增 Provider 以复用本地 Gemini-FastAPI 的文本与图片生成能力。
- 保持现有 `evolink` 与官方 `gemini` 路径不变。

## 关键实现点

### 1. 新增 Provider 实现

- 文件：`providers/gemini_fastapi.py`
- 依赖：`aiohttp`
- 主要功能：
  - 文本：`POST /v1/chat/completions`
  - 图片：`POST /v1/responses`（`tools` + `tool_choice=image_generation`）
  - 参考图：将图片转为 `data:image/jpeg;base64,...` 作为 `input_image` 传入

### 2. Provider 工厂注册

- 文件：`providers/__init__.py`
- 新增：`"gemini_fastapi": GeminiFastAPIProvider`

### 3. 配置与初始化

- 文件：`configs/model_config.template.yaml`
  - 新增 `gemini_fastapi` 段：`api_key`、`base_url`
  - 默认模型：`defaults.model_name` / `defaults.image_model_name` 指向 `gemini-3.1-pro`
- 文件：`utils/generation_utils.py`
  - 新增全局 `gemini_fastapi_provider`
  - 初始化方法：`init_gemini_fastapi_provider(api_key, base_url)`
  - 关闭方法：`close_gemini_fastapi_provider()`
  - 调用封装：
    - `call_gemini_fastapi_text_with_retry_async`
    - `call_gemini_fastapi_image_with_retry_async`

### 4. Agents 路由接入

- 修改文件：
  - `agents/vanilla_agent.py`
  - `agents/planner_agent.py`
  - `agents/retriever_agent.py`
  - `agents/stylist_agent.py`
  - `agents/visualizer_agent.py`
  - `agents/critic_agent.py`
  - `agents/polish_agent.py`
- 新增分支：`if provider == "gemini_fastapi"`
- 保持原分支 `evolink` / 官方 `gemini` 不变

### 5. 前端界面支持

- 文件：`demo.py`
- 变更点：
  - Provider 下拉框新增 `gemini_fastapi`
  - 新增 `Base URL` 输入框
  - 调用 `process_parallel_candidates` 时传入 `base_url`
  - 精修图像路径中新增 `gemini_fastapi` 分支

## 联调验证

- 验证脚本：`scripts/verify_gemini_fastapi_pipeline.py`
- 验证路径：`retriever(跳过) → planner(文本) → visualizer(图片)`
- 结果输出：`TEXT_OK True`、`IMAGE_OK True`
- 脚本结束会调用 `close_gemini_fastapi_provider()` 释放 aiohttp session

## 使用方式（前端）

1. 启动本地 Gemini-FastAPI（默认 `http://127.0.0.1:8000`）
2. 前端选择 `API Provider = gemini_fastapi`
3. 填写：
   - `API Key`（若 FastAPI 开启鉴权）
   - `Base URL`（默认 `http://127.0.0.1:8000`）
4. 文本/图像模型均可使用 `gemini-3.1-pro`

