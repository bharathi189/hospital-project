"""
Knowledge Base Engine for Vennela Multispeciality Hospital
Indexes clinical, operational, billing, and insurance documentation.
Provides fast retrieval, section extraction, and factual lookup.
"""

import os
import re
from typing import List, Dict, Any, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

MODULES_METADATA = [
    {
        "id": "all",
        "title": "All Hospital Departments",
        "short_title": "All Modules",
        "icon": "fa-hospital",
        "color": "#38bdf8",
        "description": "Comprehensive hospital-wide access across Reception, Billing, Insurance, Cardiology, and Neurology.",
        "badge": "Hospital Wide",
        "stats": "5 Modules • 24/7 ER • 14 Specialties",
        "sample_queries": [
            "What are the OPD timings and visiting hours of Vennela Hospital?",
            "What is the contact number and location of the hospital?",
            "Which insurance TPAs are accepted for cashless claims?",
            "How much does Coronary Angioplasty or Bypass surgery cost?",
            "Who are the neurosurgeons treating brain tumors and when are their OPD days?"
        ]
    },
    {
        "id": "reception",
        "title": "Reception & Front Desk",
        "short_title": "Reception",
        "icon": "fa-id-card",
        "color": "#10b981",
        "description": "Timings, appointment booking channels, UHID generation, room directories, queue status, and escalation matrix.",
        "badge": "Front Desk & SOPs",
        "stats": "Counter 1-4 • 24/7 Helpline • Token Tracking",
        "sample_queries": [
            "What are the visiting hours for general ward and ICU?",
            "What information is needed to register a new patient?",
            "What is the format of the UHID?",
            "Where is the Cardiology and Neurology OPD located?",
            "Who should I contact if there is a long wait time at reception?"
        ]
    },
    {
        "id": "billing",
        "title": "Billing & Tariff Card",
        "short_title": "Billing",
        "icon": "fa-file-invoice-dollar",
        "color": "#f59e0b",
        "description": "Payment modes, advance deposit guidelines, room rents, surgical package rates, discounts, and itemized billing.",
        "badge": "Tariffs & Accounts",
        "stats": "8 Room Types • Surgery Tariffs • 5-7 Day Refunds",
        "sample_queries": [
            "What is the daily room rent for Private Room vs ICU?",
            "How much advance deposit is required for major cardiac surgery?",
            "What is the approximate cost of coronary angiography and angioplasty?",
            "What discounts are available for senior citizens or corporate employees?",
            "Can a patient get an itemized bill and partial payment?"
        ]
    },
    {
        "id": "insurance",
        "title": "Insurance & TPA Services",
        "short_title": "Insurance & TPA",
        "icon": "fa-shield-halved",
        "color": "#6366f1",
        "description": "Empanelled TPAs, cashless authorization turnaround times, Ayushman Bharat PM-JAY, Aarogyasri, and claims processing.",
        "badge": "Cashless & Schemes",
        "stats": "10+ Empanelled TPAs • PM-JAY • Aarogyasri",
        "sample_queries": [
            "Which TPAs and insurance companies are empanelled?",
            "How does the cashless claim pre-authorization process work?",
            "Does Vennela Hospital accept Ayushman Bharat PM-JAY and Aarogyasri?",
            "What documents are required for insurance reimbursement?",
            "What happens if the room chosen exceeds the policy eligibility?"
        ]
    },
    {
        "id": "cardiology",
        "title": "Cardiology Department",
        "short_title": "Cardiology",
        "icon": "fa-heart-pulse",
        "color": "#ef4444",
        "description": "Cath Labs, 12-bed CICU, consultant profiles, cardiac tests (ECG, TMT, Echo), angioplasty, and patient cases.",
        "badge": "Cardiac Care & Cath Lab",
        "stats": "2 Cath Labs • 12 CICU Beds • 24/7 Cardiac ER",
        "sample_queries": [
            "Who are the cardiology doctors and what are their OPD timings?",
            "What are common symptoms of a heart attack requiring emergency care?",
            "What is the difference between Angiography and Angioplasty?",
            "What fasting preparation is required before Coronary Angiography?",
            "What common cardiac medications are prescribed for CAD?"
        ]
    },
    {
        "id": "neurology",
        "title": "Neurology & Neurosurgery",
        "short_title": "Neurology & Brain Tumor",
        "icon": "fa-brain",
        "color": "#8b5cf6",
        "description": "Brain Tumor Clinic, multidisciplinary Tumor Board, craniotomy, Gamma Knife radiosurgery, 10-bed NICU, and patient cases.",
        "badge": "Neuro & Brain Tumor",
        "stats": "10 NICU Beds • Tumor Board • Gamma Knife",
        "sample_queries": [
            "What are common symptoms and types of brain tumors?",
            "When does the Brain Tumor Clinic and Tumor Board meet?",
            "Who are the specialists in neurology and neurosurgery?",
            "What is Gamma Knife radiosurgery and when is it recommended?",
            "What are the WHO brain tumor grades and treatment options?"
        ]
    }
]

class KnowledgeBase:
    def __init__(self):
        self.documents: Dict[str, str] = {}
        self.sections: Dict[str, List[Dict[str, Any]]] = {}
        self.all_sections: List[Dict[str, Any]] = []
        self.load_data()

    def load_data(self):
        """Loads and indexes all markdown files in data directory."""
        file_map = {
            "reception": "reception.md",
            "billing": "billing.md",
            "insurance": "insurance.md",
            "cardiology": "cardiology.md",
            "neurology": "neurology.md"
        }

        for mod_id, filename in file_map.items():
            filepath = os.path.join(DATA_DIR, filename)
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                    self.documents[mod_id] = content
                    parsed = self._parse_sections(mod_id, content)
                    self.sections[mod_id] = parsed
                    self.all_sections.extend(parsed)

    def _parse_sections(self, module_id: str, content: str) -> List[Dict[str, Any]]:
        """Splits markdown document into structured sections."""
        sections = []
        raw_sections = re.split(r'\n(?=## SECTION \d+:)', content)
        
        # Module title lookup
        mod_meta = next((m for m in MODULES_METADATA if m["id"] == module_id), None)
        mod_title = mod_meta["title"] if mod_meta else module_id.capitalize()

        for idx, sec in enumerate(raw_sections):
            sec = sec.strip()
            if not sec:
                continue
            
            # Extract header
            header_match = re.match(r'##\s*(SECTION \d+:[^\n]+)', sec)
            header = header_match.group(1) if header_match else f"Section {idx+1}"
            
            sections.append({
                "module_id": module_id,
                "module_title": mod_title,
                "header": header,
                "content": sec,
                "keywords": set(re.findall(r'\b[a-zA-Z0-9_-]{3,}\b', sec.lower()))
            })
        return sections

    def get_modules_info(self) -> List[Dict[str, Any]]:
        return MODULES_METADATA

    def get_module_data(self, module_id: str) -> Dict[str, Any]:
        """Returns the full raw text, parsed sections, and highlights for a module."""
        if module_id == "all":
            combined_text = "\n\n---\n\n".join([f"# {m['title']}\n" + self.documents.get(m["id"], "") 
                                                for m in MODULES_METADATA if m["id"] != "all"])
            return {
                "module_id": "all",
                "title": "All Hospital Departments",
                "content": combined_text,
                "sections_count": len(self.all_sections)
            }
        
        return {
            "module_id": module_id,
            "title": next((m["title"] for m in MODULES_METADATA if m["id"] == module_id), module_id),
            "content": self.documents.get(module_id, "No data available for this module."),
            "sections": [
                {"header": s["header"], "content": s["content"]}
                for s in self.sections.get(module_id, [])
            ]
        }

    def search_relevant_context(self, query: str, module_id: str = "all", top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Calculates relevance scores using term overlap and exact phrase matching.
        Returns top_k most relevant sections.
        """
        query_clean = query.lower()
        query_words = set(re.findall(r'\b[a-zA-Z0-9_-]{3,}\b', query_clean))

        pool = self.all_sections if module_id in ("all", "", None) else self.sections.get(module_id, [])
        if not pool:
            pool = self.all_sections

        scored_sections = []
        for sec in pool:
            score = 0
            sec_lower = sec["content"].lower()

            # Exact phrase bonus
            if len(query_clean) > 8 and query_clean in sec_lower:
                score += 30

            # Match individual keywords
            matching_words = query_words.intersection(sec["keywords"])
            score += len(matching_words) * 3

            # Header match bonus
            header_lower = sec["header"].lower()
            for w in query_words:
                if w in header_lower:
                    score += 5

            if score > 0:
                scored_sections.append((score, sec))

        # Sort descending by score
        scored_sections.sort(key=lambda x: x[0], reverse=True)

        if not scored_sections:
            # Fallback to first few sections of module
            return [s for s in pool[:top_k]]

        return [item[1] for item in scored_sections[:top_k]]

    def build_grounded_context_prompt(self, query: str, module_id: str = "all") -> str:
        """Constructs concise, grounded context from top retrieved sections."""
        relevant_sections = self.search_relevant_context(query, module_id=module_id, top_k=3)
        
        context_parts = []
        for idx, sec in enumerate(relevant_sections):
            context_parts.append(
                f"[REFERENCE SOURCE {idx+1}: {sec['module_title']} — {sec['header']}]\n{sec['content']}"
            )
        
        return "\n\n".join(context_parts)

# Singleton instance
kb = KnowledgeBase()
