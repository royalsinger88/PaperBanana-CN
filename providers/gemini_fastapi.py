"""
Gemini FastAPI Provider
对接本地/自建的 OpenAI 兼容 Gemini-FastAPI，支持文本与图像生成。
"""

import asyncio
import base64
from typing import Any, Dict, List, Optional

import aiohttp

from .base import BaseProvider


class GeminiFastAPIProvider(BaseProvider):
    """基于 Gemini-FastAPI 的 Provider 实现。"""

    def __init__(self, api_key: str, base_url: str = "http://127.0.0.1:8000"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=120),
                connector=aiohttp.TCPConnector(limit=30),
            )
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    # ============ 文本生成 ============
    async def generate_text(
        self,
        model_name: str,
        contents: List[Dict[str, Any]],
        system_prompt: str = "",
        temperature: float = 1.0,
        max_output_tokens: int = 50000,
        max_attempts: int = 5,
        retry_delay: float = 5,
        error_context: str = "",
    ) -> List[str]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        # 将通用 contents 转成 OpenAI messages
        user_parts = []
        for item in contents:
            if item.get("type") == "text":
                user_parts.append({"type": "text", "text": item["text"]})
            elif item.get("type") == "image":
                source = item.get("source", {})
                if source.get("type") == "base64":
                    media_type = source.get("media_type", "image/jpeg")
                    data = source.get("data", "")
                    data_url = f"data:{media_type};base64,{data}"
                    user_parts.append({"type": "image_url", "image_url": {"url": data_url}})
                elif "image_base64" in item:
                    data_url = f"data:image/jpeg;base64,{item['image_base64']}"
                    user_parts.append({"type": "image_url", "image_url": {"url": data_url}})
        if len(user_parts) == 1 and user_parts[0].get("type") == "text":
            messages.append({"role": "user", "content": user_parts[0]["text"]})
        else:
            messages.append({"role": "user", "content": user_parts})

        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }

        url = f"{self.base_url}/v1/chat/completions"
        for attempt in range(max_attempts):
            try:
                session = await self._get_session()
                async with session.post(url, json=payload, headers=self._headers()) as resp:
                    body = await resp.json()
                    if resp.status >= 400:
                        if 400 <= resp.status < 500 and resp.status != 429:
                            return ["Error"]
                        raise aiohttp.ClientResponseError(
                            resp.request_info, resp.history, status=resp.status, message=str(body)
                        )
                    choices = body.get("choices") or []
                    texts = []
                    for ch in choices:
                        msg = ch.get("message", {})
                        txt = msg.get("content", "")
                        if isinstance(txt, list):
                            # OpenAI style parts
                            for part in txt:
                                if isinstance(part, dict) and part.get("type") == "text":
                                    texts.append(part.get("text", ""))
                        else:
                            texts.append(txt)
                    return texts or [""]  # 确保非空
            except Exception:
                if attempt < max_attempts - 1:
                    await asyncio.sleep(retry_delay)
                else:
                    return ["Error"]

    # ============ 图像生成 ============
    async def generate_image(
        self,
        model_name: str,
        prompt: str,
        aspect_ratio: str = "16:9",
        quality: str = "2K",
        image_urls: Optional[List[str]] = None,
        max_attempts: int = 5,
        retry_delay: float = 30,
        poll_interval: float = 3,
        error_context: str = "",
    ) -> List[str]:
        """
        通过 /v1/responses 使用 image_generation tool 返回 base64 图片。
        """
        payload = {
            "model": model_name,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                    ],
                }
            ],
            "tools": [{"type": "image_generation"}],
            "tool_choice": {"type": "image_generation"},
            "stream": False,
        }

        # 参考图处理：转换为 data URL，放入 input.image
        if image_urls:
            img_contents = []
            for url in image_urls:
                if url.startswith("data:"):
                    img_contents.append({"type": "input_image", "image_url": url})
                else:
                    img_contents.append({"type": "input_image", "image_url": url})
            payload["input"][0]["content"].extend(img_contents)

        url = f"{self.base_url}/v1/responses"
        for attempt in range(max_attempts):
            try:
                session = await self._get_session()
                async with session.post(url, json=payload, headers=self._headers()) as resp:
                    body = await resp.json()
                    if resp.status >= 400:
                        if 400 <= resp.status < 500 and resp.status != 429:
                            return []
                        raise aiohttp.ClientResponseError(
                            resp.request_info, resp.history, status=resp.status, message=str(body)
                        )
                    # 解析 image_generation_call
                    outputs = body.get("output") or []
                    b64_list: List[str] = []
                    for item in outputs:
                        if item.get("type") == "image_generation_call":
                            b64 = item.get("result")
                            if b64:
                                b64_list.append(b64)
                        elif item.get("type") == "message":
                            # fallback: 从 markdown url 无法直接取 b64，忽略
                            continue
                    return b64_list
            except Exception:
                if attempt < max_attempts - 1:
                    await asyncio.sleep(retry_delay)
                else:
                    return []

