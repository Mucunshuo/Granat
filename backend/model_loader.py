import logging
import time
from threading import Thread
from typing import Any, Dict, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

logger = logging.getLogger(__name__)


class GRPOModelLoader:
    """GRPO/LoRA 微调模型的加载与推理封装。"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.base_model = None
        self.model = None
        self.is_loaded = False

    def load_model(self) -> bool:
        """加载基础模型 + PEFT 适配器。"""
        try:
            logger.info("开始加载模型...")
            start_time = time.time()

            base_model_name = self.config["base_model_name"]
            peft_model_path = self.config["peft_model_path"]

            # 1. 加载 tokenizer
            logger.info(f"加载 tokenizer: {base_model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                base_model_name, trust_remote_code=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # 2. 加载基础模型（CPU 上不能使用 float16）
            logger.info(f"加载基础模型: {base_model_name}")
            if self.device == "cuda":
                self.base_model = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                self.base_model = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    torch_dtype=torch.float32,
                    trust_remote_code=True,
                )

            # 3. 加载 PEFT 适配器
            logger.info(f"加载 PEFT 适配器: {peft_model_path}")
            self.model = PeftModel.from_pretrained(self.base_model, peft_model_path)
            self.model.eval()

            logger.info(f"模型加载完成，耗时: {time.time() - start_time:.2f} 秒")
            self.is_loaded = True
            return True

        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            return False

    def _build_inputs(
        self,
        prompt: str,
        history: Optional[list] = None,
        system_prompt: Optional[str] = None,
    ):
        """构建对话模板并编码。"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        return inputs

    def generate_response(
        self,
        prompt: str,
        history: Optional[list] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """非流式生成回复。"""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("模型未加载")

        try:
            inputs = self._build_inputs(prompt, history, system_prompt)
            input_len = inputs["input_ids"].shape[-1]

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config["max_length"],
                    temperature=self.config["temperature"],
                    top_p=self.config["top_p"],
                    do_sample=self.config["do_sample"],
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # 只解码「新生成」的 token，避免用字符长度误切回复
            new_tokens = outputs[0][input_len:]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            return response

        except Exception as e:
            logger.error(f"生成回复失败: {e}")
            return f"抱歉，生成回复时出现错误: {str(e)}"

    def stream_response(
        self,
        prompt: str,
        history: Optional[list] = None,
        system_prompt: Optional[str] = None,
    ):
        """流式生成回复（逐 token 产出）。"""
        if not self.is_loaded or self.model is None:
            raise RuntimeError("模型未加载")

        inputs = self._build_inputs(prompt, history, system_prompt)

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        generation_kwargs = dict(
            inputs,
            max_new_tokens=self.config["max_length"],
            temperature=self.config["temperature"],
            top_p=self.config["top_p"],
            do_sample=self.config["do_sample"],
            pad_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )

        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        for new_text in streamer:
            yield new_text

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息。"""
        if not self.is_loaded or self.model is None:
            return {"status": "not_loaded"}

        try:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )
            return {
                "status": "loaded",
                "device": self.device,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "model_name": self.config["base_model_name"],
                "peft_path": self.config["peft_model_path"],
            }
        except Exception as e:
            logger.error(f"获取模型信息失败: {e}")
            return {"status": "error", "message": str(e)}

    def unload_model(self):
        """卸载模型并释放显存。"""
        for attr in ("model", "base_model", "tokenizer"):
            obj = getattr(self, attr, None)
            if obj is not None:
                del obj
                setattr(self, attr, None)

        self.is_loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("模型已卸载")


# 全局模型实例
_model_loader: Optional[GRPOModelLoader] = None


def get_model_loader(config: Dict[str, Any]) -> GRPOModelLoader:
    """获取全局模型加载器实例。"""
    global _model_loader
    if _model_loader is None:
        _model_loader = GRPOModelLoader(config)
    return _model_loader


def initialize_model(config: Dict[str, Any]) -> bool:
    """初始化模型。"""
    global _model_loader
    _model_loader = GRPOModelLoader(config)
    return _model_loader.load_model()


def cleanup_model():
    """清理模型资源。"""
    global _model_loader
    if _model_loader is not None:
        _model_loader.unload_model()
        _model_loader = None
