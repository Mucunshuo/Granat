"""检索增强（RAG）与知识库管理。

默认使用无外部依赖的关键词/BM25 检索，保证在无网络、无 GPU 的环境下也能运行；
若安装了 sentence-transformers 并配置了 embedding 模型，可切换为语义检索。
"""

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> List[str]:
    """轻量分词：英文/数字词 + 中文单字。"""
    text = text.lower()
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text)


class KeywordRetriever:
    """无依赖的 BM25 风格关键词检索（对 title/tags 加权）。"""

    def __init__(self, entries: List[Dict[str, Any]]):
        self.entries = entries
        self.docs: List[Dict[str, Any]] = []
        self.doc_freq: Dict[str, int] = {}
        self.avg_doc_len = 1.0
        self._build_index()

    def _build_index(self):
        for entry in self.entries:
            title_tokens = _tokenize(entry.get("title", ""))
            tag_tokens: List[str] = []
            for tag in entry.get("tags", []):
                tag_tokens.extend(_tokenize(str(tag)))
            content_tokens = _tokenize(entry.get("content", ""))

            tf: Dict[str, float] = {}
            for tok in title_tokens:
                tf[tok] = tf.get(tok, 0.0) + 2.0
            for tok in tag_tokens:
                tf[tok] = tf.get(tok, 0.0) + 1.5
            for tok in content_tokens:
                tf[tok] = tf.get(tok, 0.0) + 1.0

            self.docs.append(
                {"tf": tf, "len": len(content_tokens), "entry": entry}
            )
            for tok in tf:
                self.doc_freq[tok] = self.doc_freq.get(tok, 0) + 1

        if self.docs:
            self.avg_doc_len = max(
                1.0, sum(d["len"] for d in self.docs) / len(self.docs)
            )

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        n = len(self.docs)
        k1, b = 1.5, 0.75
        scored: List[tuple] = []

        for doc in self.docs:
            tf = doc["tf"]
            doc_len = doc["len"]
            score = 0.0
            for qt in query_tokens:
                if qt not in tf:
                    continue
                df = self.doc_freq.get(qt, 0)
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0) + 1.0
                f = tf[qt]
                denom = f + k1 * (1 - b + b * doc_len / self.avg_doc_len)
                score += idf * f * (k1 + 1.0) / denom
            if score > 0:
                scored.append((score, doc["entry"]))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]


class RAGEngine:
    """知识库加载、检索、危机识别与 system 提示构建。"""

    SYSTEM_ROLE = (
        "你是「深溪 Agent」，一名面向大学生群体的饮食障碍与身体意象心理支持助手。"
        "请用温和、共情、不评判的语气交流；提供一般性心理科普与自助建议，"
        "但不要给出医学诊断，不要鼓励节食、催吐、暴食等有害行为。"
    )

    DISCLAIMER = (
        "（说明：以下内容为一般性心理科普，不构成医疗诊断或治疗建议，"
        "不能替代精神科医生、心理治疗师或营养师的专业意见。）"
    )

    def __init__(self, knowledge_base_path: str, embedding_model: Optional[str] = None):
        self.knowledge_base_path = knowledge_base_path
        self.kb = self._load_knowledge_base(knowledge_base_path)
        self.entries: List[Dict[str, Any]] = self.kb.get("entries", [])
        self.crisis = self.kb.get("crisis", {})
        self.meta = self.kb.get("meta", {})

        self.retriever = KeywordRetriever(self.entries)

        self._embedding_ready = False
        self._embedding_model = None
        self._doc_embeddings = None
        if embedding_model:
            self._init_embedding(embedding_model)

    @staticmethod
    def _load_knowledge_base(path: str) -> Dict[str, Any]:
        kb_path = Path(path)
        if not kb_path.exists():
            logger.warning(f"知识库文件不存在: {kb_path}，RAG 将降级为空知识库")
            return {"entries": [], "crisis": {}}
        with open(kb_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _init_embedding(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer

            logger.info(f"正在加载 embedding 模型: {model_name}")
            self._embedding_model = SentenceTransformer(model_name)
            doc_texts = [self._doc_text(e) for e in self.entries]
            self._doc_embeddings = self._embedding_model.encode(
                doc_texts, normalize_embeddings=True
            )
            self._embedding_ready = True
            logger.info("语义检索已启用")
        except Exception as e:
            logger.warning(f"embedding 模型加载失败，降级为关键词检索: {e}")
            self._embedding_ready = False

    @staticmethod
    def _doc_text(entry: Dict[str, Any]) -> str:
        return (
            f"{entry.get('title', '')} "
            f"{' '.join(entry.get('tags', []))} "
            f"{entry.get('content', '')}"
        )

    def _embedding_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        import numpy as np

        q_emb = self._embedding_model.encode(
            [query], normalize_embeddings=True
        )
        sims = np.dot(self._doc_embeddings, q_emb[0])
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [self.entries[i] for i in top_idx if sims[i] > 0]

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if self._embedding_ready:
            return self._embedding_search(query, top_k)
        return self.retriever.search(query, top_k)

    def detect_crisis(self, text: str) -> Optional[str]:
        """识别危机表述，命中则返回预设的危机干预话术，否则返回 None。"""
        keywords = self.crisis.get("keywords", [])
        if any(kw in text for kw in keywords):
            return self.crisis.get("message") or self.crisis.get("content") or ""
        return None

    def get_crisis_hotlines(self) -> List[Dict[str, str]]:
        return self.crisis.get("hotlines", [])

    def build_context(self, query: str, top_k: int = 3) -> str:
        """把检索到的知识拼接成可供模型参考的上下文。"""
        entries = self.retrieve(query, top_k)
        if not entries:
            return ""
        parts = []
        for e in entries:
            parts.append(f"【{e.get('title', '')}】{e.get('content', '')}")
        return "\n\n".join(parts)

    def build_system_prompt(self, query: str, top_k: int = 3) -> str:
        """构建完整的 system 提示（角色 + 免责声明 + 检索知识 + 安全边界）。"""
        context = self.build_context(query, top_k)
        parts = [self.SYSTEM_ROLE, self.DISCLAIMER]
        if context:
            parts.append("以下是与用户问题相关的心理科普知识，仅供回答时参考：\n" + context)
        parts.append(
            "安全边界：如果用户表现出自我伤害或轻生倾向，请优先表达关心、"
            "建议立即联系信任的人、拨打心理援助热线 12356 或前往医院急诊，并鼓励寻求专业帮助。"
        )
        return "\n\n".join(parts)
