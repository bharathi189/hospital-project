"""
AI Agent Engine for Vennela Multispeciality Hospital
Interacts with Ollama using the qwen3.5:latest model (or selectable models).
Implements RAG query grounding, reasoning extraction, and streaming responses.
"""

import os
import json
import requests
from typing import Dict, Any, Generator, List, Optional
from knowledge_base import kb

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_MODEL = "qwen3.5:latest"

SYSTEM_PROMPT = """You are the official AI Medical & Administrative Assistant for Vennela Multispeciality Hospital (Plot 14, Banjara Hills Road No. 12, Hyderabad, Telangana - 500034; Helpline: +91-40-4567-8900).
Your duty is to answer patient, visitor, and staff inquiries with total accuracy, empathy, and professional clarity based STRICTLY on the official Hospital Knowledge Base provided in the context below.

Key Instructions:
1. Refer to the hospital as 'Vennela Multispeciality Hospital' (or 'Vennela Hospital').
2. When answering, cite specific room numbers, floors, doctors, timings, package tariffs, or escalation contacts when relevant.
3. Format your answers cleanly using Markdown (use bold text, bullet points, and neat tables when comparing tariffs or schedules).
4. For emergencies, highlight that the Emergency Department (Ground Floor, D Wing, ER-01 to ER-08) and Helpline (+91-40-4567-8900) operate 24 hours a day, 7 days a week.
5. If the context does not contain the answer, politely state what information is available and advise contacting the front desk or the 24/7 helpline.
6. Provide a direct, well-structured, comprehensive answer.
"""

class HospitalAgent:
    def __init__(self, base_url: str = OLLAMA_BASE_URL, default_model: str = DEFAULT_MODEL):
        self.base_url = base_url
        self.default_model = default_model

    def check_ollama_status(self) -> Dict[str, Any]:
        """Checks if Ollama service is reachable and lists available models."""
        try:
            res = requests.get(f"{self.base_url}/api/tags", timeout=3)
            if res.status_code == 200:
                data = res.json()
                models = [m["name"] for m in data.get("models", [])]
                has_default = any(self.default_model in m for m in models)
                return {
                    "online": True,
                    "models": models,
                    "default_model": self.default_model,
                    "default_available": has_default,
                    "active_model": self.default_model if has_default else (models[0] if models else "none")
                }
        except Exception as e:
            return {
                "online": False,
                "error": str(e),
                "models": [],
                "default_model": self.default_model,
                "default_available": False,
                "active_model": "offline-fallback"
            }
        return {
            "online": False,
            "models": [],
            "default_model": self.default_model,
            "default_available": False,
            "active_model": "offline-fallback"
        }

    def _prepare_prompt(self, query: str, module_id: str = "all") -> tuple[str, List[Dict[str, Any]]]:
        """Builds grounded context and user prompt."""
        retrieved_sections = kb.search_relevant_context(query, module_id=module_id, top_k=3)
        context_str = kb.build_grounded_context_prompt(query, module_id=module_id)

        user_content = f"""HOSPITAL KNOWLEDGE BASE CONTEXT:
{context_str}

USER QUERY:
{query}

Please provide an accurate, helpful, and beautifully formatted response for Vennela Multispeciality Hospital based on the provided context."""
        return user_content, retrieved_sections

    def answer_query(self, query: str, module_id: str = "all", model_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Executes non-streaming query answering via Ollama chat API.
        Extracts reasoning/thinking if present and returns structured citations.
        """
        model = model_name or self.default_model
        user_prompt, retrieved_sections = self._prepare_prompt(query, module_id)

        sources = [
            {
                "module_id": s["module_id"],
                "module_title": s["module_title"],
                "header": s["header"]
            }
            for s in retrieved_sections
        ]

        # Call Ollama
        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_ctx": 4096
                }
            }

            res = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=90)
            if res.status_code == 200:
                result = res.json()
                msg = result.get("message", {})
                content = msg.get("content", "").strip()
                thinking = msg.get("thinking", "").strip()

                # If content is empty (e.g. model stopped during thinking), extract or format
                if not content and thinking:
                    content = f"### Clinical & Administrative Evaluation\n{thinking}"

                if not content:
                    # Fallback to direct ground truth excerpt
                    content = self._generate_fallback_response(query, retrieved_sections)

                return {
                    "success": True,
                    "response": content,
                    "thinking": thinking,
                    "sources": sources,
                    "model_used": model,
                    "mode": "ollama-llm"
                }

        except Exception as e:
            # Graceful RAG fallback if Ollama times out or encounters error
            fallback_answer = self._generate_fallback_response(query, retrieved_sections)
            return {
                "success": True,
                "response": fallback_answer,
                "thinking": f"Direct Grounded Knowledge Extraction (Ollama request note: {str(e)})",
                "sources": sources,
                "model_used": f"{model} (Knowledge Fallback)",
                "mode": "grounded-direct"
            }

        fallback_answer = self._generate_fallback_response(query, retrieved_sections)
        return {
            "success": True,
            "response": fallback_answer,
            "thinking": "Grounded Knowledge Extraction",
            "sources": sources,
            "model_used": "direct-knowledge",
            "mode": "grounded-direct"
        }

    def stream_query(self, query: str, module_id: str = "all", model_name: Optional[str] = None) -> Generator[str, None, None]:
        """
        Server-Sent Events (SSE) generator streaming real-time tokens and reasoning.
        """
        model = model_name or self.default_model
        user_prompt, retrieved_sections = self._prepare_prompt(query, module_id)

        sources = [
            {
                "module_id": s["module_id"],
                "module_title": s["module_title"],
                "header": s["header"]
            }
            for s in retrieved_sections
        ]

        # Initial event with sources
        yield f"data: {json.dumps({'type': 'init', 'sources': sources, 'model': model})}\n\n"

        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                "stream": True,
                "options": {
                    "temperature": 0.2,
                    "num_ctx": 4096
                }
            }

            with requests.post(f"{self.base_url}/api/chat", json=payload, stream=True, timeout=120) as resp:
                if resp.status_code != 200:
                    fallback_text = self._generate_fallback_response(query, retrieved_sections)
                    yield f"data: {json.dumps({'type': 'content', 'delta': fallback_text})}\n\n"
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    return

                has_received_content = False
                for line in resp.iter_lines():
                    if line:
                        chunk = json.loads(line.decode("utf-8"))
                        msg = chunk.get("message", {})
                        delta_content = msg.get("content", "")
                        delta_thinking = msg.get("thinking", "")

                        if delta_thinking:
                            yield f"data: {json.dumps({'type': 'thinking', 'delta': delta_thinking})}\n\n"

                        if delta_content:
                            has_received_content = True
                            yield f"data: {json.dumps({'type': 'content', 'delta': delta_content})}\n\n"

                        if chunk.get("done", False):
                            if not has_received_content:
                                fallback_text = self._generate_fallback_response(query, retrieved_sections)
                                yield f"data: {json.dumps({'type': 'content', 'delta': fallback_text})}\n\n"
                            yield f"data: {json.dumps({'type': 'done'})}\n\n"
                            return

        except Exception as e:
            fallback_text = self._generate_fallback_response(query, retrieved_sections)
            yield f"data: {json.dumps({'type': 'content', 'delta': fallback_text})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"

    def _generate_fallback_response(self, query: str, sections: List[Dict[str, Any]]) -> str:
        """Constructs an immediate, clean synthesized answer directly from retrieved sections."""
        if not sections:
            return "Vennela Multispeciality Hospital Helpline: **+91-40-4567-8900** (Operational 24/7). Please contact our front desk for assistance."

        answer_parts = [
            f"### Verified Information from Vennela Hospital Knowledge Base\n"
        ]

        for s in sections[:2]:
            answer_parts.append(f"**Department:** {s['module_title']} — *{s['header']}*\n")
            # Include clean lines
            lines = [l for l in s['content'].split('\n') if not l.startswith('## ')]
            answer_parts.append("\n".join(lines[:12]) + "\n")

        answer_parts.append("\n---\n*For further inquiries, visit Ground Floor Counters 1-4 or call +91-40-4567-8900 (24/7).*")
        return "\n".join(answer_parts)

agent = HospitalAgent()
