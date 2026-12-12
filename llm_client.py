"""
Universal LLM client supporting any OpenAI-compatible API.
Works with: OpenAI, Claude, Gemini, DeepSeek, Qwen, local models, etc.
"""

from __future__ import annotations

import base64
import aiohttp
from dataclasses import asdict, dataclass
from openai import OpenAI, AsyncOpenAI
from typing import Any, Optional, Union, List
from pathlib import Path


@dataclass(frozen=True)
class LLMUsage:
    """Normalized provider-reported token usage for one request."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens_reported: int = 0
    usage_source: str = ""
    available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMResult:
    """Immutable text, usage, and completion metadata for one request."""

    text: str
    usage: LLMUsage
    finish_reason: str = ""


def _as_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        return dumped if isinstance(dumped, dict) else {}
    try:
        return {
            key: field
            for key, field in vars(value).items()
            if not key.startswith("_")
        }
    except TypeError:
        return {}


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def normalize_usage(raw_usage: Any) -> LLMUsage:
    """Normalize OpenAI-compatible and Anthropic usage without estimating tokens."""
    raw = _as_mapping(raw_usage)
    if not raw:
        return LLMUsage()

    prompt_details = _as_mapping(raw.get("prompt_tokens_details"))
    completion_details = _as_mapping(raw.get("completion_tokens_details"))
    prompt_tokens = _nonnegative_int(raw.get("prompt_tokens", raw.get("input_tokens")))
    completion_tokens = _nonnegative_int(
        raw.get("completion_tokens", raw.get("output_tokens"))
    )
    total_tokens = _nonnegative_int(raw.get("total_tokens"))
    if not total_tokens:
        total_tokens = prompt_tokens + completion_tokens

    cached_tokens = _nonnegative_int(prompt_details.get("cached_tokens"))
    if not cached_tokens:
        cached_tokens = _nonnegative_int(raw.get("cache_read_input_tokens"))

    return LLMUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens_reported=_nonnegative_int(completion_details.get("reasoning_tokens")),
        usage_source=str(raw.get("usage_source") or ""),
        available=True,
    )


class LLMClient:
    """
    Universal LLM client using OpenAI-compatible API format.
    
    Examples:
        # OpenAI
        client = LLMClient(
            api_key="sk-xxx",
            base_url="https://api.openai.com/v1",
            model="gpt-4o"
        )
        
        # Claude (via OpenAI-compatible endpoint)
        client = LLMClient(
            api_key="sk-ant-xxx",
            base_url="https://api.anthropic.com/v1",
            model="claude-sonnet-4-20250514"
        )
        
        # DeepSeek
        client = LLMClient(
            api_key="sk-xxx",
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat"
        )
        
        # Gemini (via OpenAI-compatible endpoint)
        client = LLMClient(
            api_key="xxx",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-2.0-flash"
        )
        
        # Local (Ollama, vLLM, etc.)
        client = LLMClient(
            base_url="http://localhost:11434/v1",
            model="llama3"
        )
    """
    
    # 已知支持直接传 PDF 的模型前缀
    PDF_NATIVE_MODELS = ["claude", "gemini"]
    
    def __init__(
        self,
        api_key: str = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: int = 120,
        max_retries: int = 2,
        debug_save_pdfs: bool = False,  # 是否保存PDF到本地用于调试
        debug_pdf_dir: str = "debug_pdfs",  # PDF保存目录
        pdf_max_pages: int = 10,  # PDF最大页数（0表示不限制）
    ):
        self.model = model
        self.base_url = base_url
        self.debug_save_pdfs = debug_save_pdfs
        self.debug_pdf_dir = debug_pdf_dir
        self.pdf_max_pages = pdf_max_pages
        
        # 检测是否是 Anthropic API（需要特殊处理）
        self.is_anthropic = "anthropic.com" in base_url
        
        if self.is_anthropic:
            # Anthropic 有自己的 SDK，但也可以用 OpenAI 兼容模式
            # 这里我们用原生 Anthropic SDK 以支持 PDF
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
            self.async_client = anthropic.AsyncAnthropic(api_key=api_key)
        else:
            # Pass seconds so the SDK can construct its own HTTP transport's timeout.
            self.client = OpenAI(
                api_key=api_key or "not-needed",  # 本地模型可能不需要
                base_url=base_url,
                timeout=timeout,
                max_retries=max(0, max_retries),
            )
            self.async_client = AsyncOpenAI(
                api_key=api_key or "not-needed",
                base_url=base_url,
                timeout=timeout,
                max_retries=max(0, max_retries),
            )
    
    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 4000,
        temperature: float = 0.7,
    ) -> str:
        """Synchronous chat completion."""
        if self.is_anthropic:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=messages,
            )
            return response.content[0].text
        else:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content
    
    async def achat(
        self,
        messages: list[dict],
        max_tokens: int = 4000,
        temperature: float = 0.7,
        reasoning_effort: str = "",
    ) -> str:
        """Async chat completion."""
        result = await self.achat_with_usage(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        return result.text

    async def achat_with_usage(
        self,
        messages: list[dict],
        max_tokens: int = 4000,
        temperature: float = 0.7,
        reasoning_effort: str = "",
    ) -> LLMResult:
        """Async chat completion with provider-reported usage metadata."""
        if self.is_anthropic:
            request: dict[str, Any] = {
                "model": self.model,
                "max_tokens": max_tokens,
                "messages": messages,
            }
            if reasoning_effort:
                request["output_config"] = {"effort": reasoning_effort}
            response = await self.async_client.messages.create(
                **request,
            )
            return LLMResult(
                text=self._anthropic_response_text(response),
                usage=normalize_usage(getattr(response, "usage", None)),
                finish_reason=str(getattr(response, "stop_reason", "") or ""),
            )

        request = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if reasoning_effort:
            request["reasoning_effort"] = reasoning_effort
        response = await self.async_client.chat.completions.create(**request)
        choice = response.choices[0]
        return LLMResult(
            text=choice.message.content or "",
            usage=normalize_usage(getattr(response, "usage", None)),
            finish_reason=str(getattr(choice, "finish_reason", "") or ""),
        )

    async def achat_stream(
        self,
        messages: list[dict],
        max_tokens: int = 4000,
        temperature: float = 0.7,
        reasoning_effort: str = "",
    ) -> str:
        """Stream a chat completion and return the accumulated text."""
        result = await self.achat_stream_with_usage(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        )
        return result.text

    async def achat_stream_with_usage(
        self,
        messages: list[dict],
        max_tokens: int = 4000,
        temperature: float = 0.7,
        reasoning_effort: str = "",
    ) -> LLMResult:
        """Stream a completion and return text plus final provider usage."""
        if self.is_anthropic:
            request: dict[str, Any] = {
                "model": self.model,
                "max_tokens": max_tokens,
                "messages": messages,
            }
            if reasoning_effort:
                request["output_config"] = {"effort": reasoning_effort}
            async with self.async_client.messages.stream(
                **request,
            ) as stream:
                parts = [text async for text in stream.text_stream]
                response = await stream.get_final_message()
                return LLMResult(
                    text="".join(parts),
                    usage=normalize_usage(getattr(response, "usage", None)),
                    finish_reason=str(getattr(response, "stop_reason", "") or ""),
                )

        request = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if reasoning_effort:
            request["reasoning_effort"] = reasoning_effort
        stream = await self.async_client.chat.completions.create(**request)
        parts: list[str] = []
        usage = LLMUsage()
        finish_reason = ""
        async for chunk in stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage = normalize_usage(chunk_usage)
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            content = choice.delta.content
            if isinstance(content, str):
                parts.append(content)
            if getattr(choice, "finish_reason", None):
                finish_reason = str(choice.finish_reason)
        return LLMResult(
            text="".join(parts),
            usage=usage,
            finish_reason=finish_reason,
        )

    @staticmethod
    def _anthropic_response_text(response: Any) -> str:
        return "".join(
            str(getattr(block, "text", ""))
            for block in getattr(response, "content", [])
            if getattr(block, "type", "text") == "text"
        )
    
    async def achat_with_pdf(
        self,
        prompt: str,
        pdf_path: Optional[str] = None,
        pdf_url: Optional[str] = None,
        pdf_base64: Optional[str] = None,
        max_tokens: int = 4000,
    ) -> str:
        """
        Chat with a PDF document (async version).
        
        Args:
            prompt: The user prompt
            pdf_path: Local path to PDF file
            pdf_url: URL to PDF (will be downloaded)
            pdf_base64: Base64-encoded PDF content
            max_tokens: Maximum response tokens
        """
        # Get PDF as base64
        if pdf_base64:
            pdf_data = pdf_base64
        elif pdf_path:
            pdf_data = self._file_to_base64(pdf_path)
        elif pdf_url:
            pdf_data = await self._url_to_base64_async(
                pdf_url, 
                save_debug=getattr(self, 'debug_save_pdfs', False),
                debug_dir=getattr(self, 'debug_pdf_dir', 'debug_pdfs'),
                max_pages=getattr(self, 'pdf_max_pages', 10)
            )
            if pdf_data is None:
                raise ValueError(f"Failed to download PDF from {pdf_url}")
        else:
            raise ValueError("Must provide pdf_path, pdf_url, or pdf_base64")
        
        if self.is_anthropic:
            # Anthropic native PDF support
            messages = [{
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": pdf_data,
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            }]
            response = await self.async_client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=messages,
            )
            return response.content[0].text
        
        elif self.supports_pdf_native():
            # Gemini-style (via OpenAI compat, may vary)
            messages = [{
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "filename": "paper.pdf",
                            "file_data": f"data:application/pdf;base64,{pdf_data}"
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            }]
            return await self.achat(messages, max_tokens=max_tokens)
        
        else:
            # Fallback: extract text and send as text
            text = self._extract_pdf_text_from_base64(pdf_data)
            messages = [{
                "role": "user", 
                "content": f"{prompt}\n\n---\nPaper content:\n{text[:30000]}"
            }]
            return await self.achat(messages, max_tokens=max_tokens)
    
    async def achat_with_multiple_pdfs(
        self,
        prompt: str,
        pdf_urls: List[str],
        max_tokens: int = 4000,
    ) -> tuple[str, List[int]]:
        """
        Chat with multiple PDF documents (async).
        Only works with models that support multiple documents in one message.
        
        Args:
            prompt: The user prompt
            pdf_urls: List of PDF URLs
            max_tokens: Maximum response tokens
        
        Returns:
            Tuple of (response_text, list_of_failed_indices)
        """
        if not pdf_urls:
            raise ValueError("Must provide at least one PDF URL")
        
        # Download all PDFs
        pdf_data_list = []
        failed_indices = []
        
        for i, url in enumerate(pdf_urls):
            pdf_data = await self._url_to_base64_async(
                url, 
                save_debug=getattr(self, 'debug_save_pdfs', False),
                max_pages=getattr(self, 'pdf_max_pages', 10)
            )
            if pdf_data is None:
                failed_indices.append(i)
                pdf_data_list.append(None)
            else:
                pdf_data_list.append(pdf_data)
        
        # 检查是否有成功的PDF
        successful_pdfs = [d for d in pdf_data_list if d is not None]
        if not successful_pdfs:
            raise ValueError("All PDF downloads failed")
        
        if self.is_anthropic:
            # Anthropic supports multiple documents
            content = []
            for pdf_data in pdf_data_list:
                if pdf_data is not None:
                    content.append({
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": pdf_data,
                        }
                    })
            
            # 如果有失败的PDF，在prompt中说明
            if failed_indices:
                failed_note = f"\n\n注意：有 {len(failed_indices)} 篇论文的PDF下载失败，将仅基于摘要进行分析。"
                prompt = prompt + failed_note
            
            content.append({"type": "text", "text": prompt})
            
            messages = [{"role": "user", "content": content}]
            response = await self.async_client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=messages,
            )
            return response.content[0].text, failed_indices
        
        else:
            # For other models, fallback to processing one by one or text extraction
            # This is a simplified fallback - you might want to implement batch processing
            raise NotImplementedError("Multiple PDFs not yet supported for this model. Use achat_with_pdf for single PDFs.")
    
    def supports_pdf_native(self) -> bool:
        """Check if this model supports native PDF input."""
        model_lower = self.model.lower()
        return any(prefix in model_lower for prefix in self.PDF_NATIVE_MODELS)
    
    def chat_with_pdf(
        self,
        prompt: str,
        pdf_path: Optional[str] = None,
        pdf_url: Optional[str] = None,
        pdf_base64: Optional[str] = None,
        max_tokens: int = 4000,
    ) -> str:
        """
        Chat with a PDF document.
        
        Args:
            prompt: The user prompt
            pdf_path: Local path to PDF file
            pdf_url: URL to PDF (will be downloaded)
            pdf_base64: Base64-encoded PDF content
            max_tokens: Maximum response tokens
        """
        # Get PDF as base64
        if pdf_base64:
            pdf_data = pdf_base64
        elif pdf_path:
            pdf_data = self._file_to_base64(pdf_path)
        elif pdf_url:
            pdf_data = self._url_to_base64(pdf_url)
        else:
            raise ValueError("Must provide pdf_path, pdf_url, or pdf_base64")
        
        if self.is_anthropic:
            # Anthropic native PDF support
            messages = [{
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": pdf_data,
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            }]
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=messages,
            )
            return response.content[0].text
        
        elif self.supports_pdf_native():
            # Gemini-style (via OpenAI compat, may vary)
            messages = [{
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "filename": "paper.pdf",
                            "file_data": f"data:application/pdf;base64,{pdf_data}"
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            }]
            return self.chat(messages, max_tokens=max_tokens)
        
        else:
            # Fallback: extract text and send as text
            text = self._extract_pdf_text_from_base64(pdf_data)
            messages = [{
                "role": "user", 
                "content": f"{prompt}\n\n---\nPaper content:\n{text[:30000]}"
            }]
            return self.chat(messages, max_tokens=max_tokens)
    
    def _file_to_base64(self, path: str) -> str:
        """Read file and convert to base64."""
        with open(path, "rb") as f:
            return base64.standard_b64encode(f.read()).decode("utf-8")
    
    def _url_to_base64(self, url: str) -> str:
        """Download URL and convert to base64."""
        import httpx
        response = httpx.get(url, follow_redirects=True, timeout=60)
        response.raise_for_status()
        return base64.standard_b64encode(response.content).decode("utf-8")
    
    async def _url_to_base64_async(
        self, 
        url: str, 
        save_debug: bool = False, 
        debug_dir: str = "debug_pdfs",
        max_pages: int = 10
    ) -> Optional[str]:
        """Download URL and convert to base64 (async). Returns None if download fails.
        
        Args:
            url: PDF URL to download
            save_debug: If True, save PDF to local file for debugging
            debug_dir: Directory to save debug PDFs
            max_pages: Maximum number of pages to extract (default: 10, set to 0 for all pages)
        """
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as response:
                    if response.status != 200:
                        print(f"      ⚠️ PDF download failed: HTTP {response.status}")
                        return None
                    content = await response.read()
                    
                    # 简单检查是否是PDF
                    if not content.startswith(b'%PDF'):
                        print(f"      ⚠️ Downloaded content is not a valid PDF (doesn't start with %PDF)")
                        return None
                    
                    # 如果指定了最大页数，提取前N页
                    if max_pages > 0:
                        try:
                            import fitz  # PyMuPDF
                            doc = fitz.open(stream=content, filetype="pdf")
                            total_pages = len(doc)
                            
                            if total_pages > max_pages:
                                # 创建新PDF，只包含前N页
                                new_doc = fitz.open()
                                new_doc.insert_pdf(doc, from_page=0, to_page=max_pages - 1)
                                # 将新PDF保存到内存
                                content = new_doc.tobytes()
                                new_doc.close()
                                print(f"      📄 Extracted first {max_pages} pages (total: {total_pages} pages)")
                            else:
                                print(f"      📄 PDF has {total_pages} pages (≤ {max_pages}, using all)")
                            
                            doc.close()
                        except ImportError:
                            print(f"      ⚠️ PyMuPDF not available, using full PDF")
                        except Exception as e:
                            print(f"      ⚠️ Failed to extract pages: {e}, using full PDF")
                    
                    # 调试：保存PDF到本地（如果启用）
                    if save_debug:
                        import os
                        from pathlib import Path
                        os.makedirs(debug_dir, exist_ok=True)
                        # 从URL提取文件名
                        filename = url.split('/')[-1].split('?')[0] or "paper.pdf"
                        if not filename.endswith('.pdf'):
                            filename += '.pdf'
                        filepath = Path(debug_dir) / filename
                        with open(filepath, 'wb') as f:
                            f.write(content)
                        print(f"      💾 Debug: PDF saved to {filepath} ({len(content)} bytes)")
                    
                    pdf_base64 = base64.standard_b64encode(content).decode("utf-8")
                    print(f"      ✓ PDF processed: {len(content)} bytes -> base64 length: {len(pdf_base64)}")
                    return pdf_base64
        except Exception as e:
            url_preview = str(url)[:50] if url is not None else "<none>"
            print(f"      ⚠️ PDF download failed for {url_preview}...: {e}")
            return None
    
    def _extract_pdf_text_from_base64(self, pdf_base64: str) -> str:
        """Extract text from base64-encoded PDF."""
        try:
            import fitz  # PyMuPDF
            pdf_bytes = base64.b64decode(pdf_base64)
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
            return text
        except ImportError:
            return "[PDF text extraction unavailable - install pymupdf]"
        except Exception as e:
            return f"[PDF extraction error: {e}]"


# Convenience presets
def openai_client(api_key: str, model: str = "gpt-4o-mini") -> LLMClient:
    return LLMClient(api_key=api_key, base_url="https://api.openai.com/v1", model=model)

def claude_client(api_key: str, model: str = "claude-sonnet-4-20250514") -> LLMClient:
    return LLMClient(api_key=api_key, base_url="https://api.anthropic.com/v1", model=model)

def deepseek_client(api_key: str, model: str = "deepseek-chat") -> LLMClient:
    return LLMClient(api_key=api_key, base_url="https://api.deepseek.com/v1", model=model)

def gemini_client(api_key: str, model: str = "gemini-2.0-flash") -> LLMClient:
    return LLMClient(
        api_key=api_key, 
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model=model
    )

def qwen_client(api_key: str, model: str = "qwen-turbo") -> LLMClient:
    return LLMClient(
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model=model
    )

def local_client(base_url: str = "http://localhost:11434/v1", model: str = "llama3") -> LLMClient:
    return LLMClient(base_url=base_url, model=model)
