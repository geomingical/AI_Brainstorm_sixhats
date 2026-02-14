# ═══════════════════════════════════════════════════════════════════════════════
# Six Hats Academic Brainstorming System
# ═══════════════════════════════════════════════════════════════════════════════
# A multi-agent system for academic research brainstorming using the Six Thinking Hats method.
# Supports GPT-5.2 and Gemini 3 Pro as dual LLM backends.
# ═══════════════════════════════════════════════════════════════════════════════

import os
import re
import time
import json
import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from dotenv import load_dotenv

# Document processing
from docx import Document

# LLM clients
import openai
from google import genai
from google.genai import types
import httpx

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class HatConfig:
    """Configuration for each thinking hat."""
    name: str
    emoji: str
    color: str
    academic_prompt: str

SIX_HATS = {
    "white": HatConfig(
        name="White Hat",
        emoji="⚪",
        color="white",
        academic_prompt=(
            "Focus on FACTS and INFORMATION only.\n"
            "• What is clearly stated in the papers?\n"
            "• What data/evidence is presented?\n"
            "• What information is objectively missing?\n"
            "• Which features/methods are most vs least stable across conditions?\n"
            "• What specific quantitative thresholds are reported or needed?"
        )
    ),
    "red": HatConfig(
        name="Red Hat",
        emoji="❤️",
        color="red",
        academic_prompt=(
            "Focus on INTUITION and GUT REACTIONS (positive AND negative).\n"
            "• What excites you about this approach?\n"
            "• What makes you uncomfortable or worried?\n"
            "• What do you instinctively DISAGREE with from other experts?\n"
            "• What feels oversold, overhyped, or under-examined?"
        )
    ),
    "black": HatConfig(
        name="Opportunity Hat",
        emoji="🟣",
        color="purple",
        academic_prompt=(
            "Focus on UNEXPLORED OPPORTUNITIES and NEW IDEAS.\n"
            "• What NEW methods/technologies could be applied here?\n"
            "• What cross-disciplinary connections are unexplored?\n"
            "• What emerging trends (2024-2026) might be relevant?\n"
            "• What would make this research stand out vs incremental work?\n"
            "NOTE: Be exploratory and ambitious. Feasibility is NOT your concern here."
        )
    ),
    "yellow": HatConfig(
        name="Yellow Hat",
        emoji="💛",
        color="yellow",
        academic_prompt=(
            "Focus on WHY the proposed approaches are FEASIBLE and VALUABLE.\n"
            "• Why can the proposed methods actually work in practice?\n"
            "• What existing evidence supports feasibility?\n"
            "• What makes deployment/implementation realistic?\n"
            "• What strengths should be leveraged for success?\n"
            "NOTE: Be optimistic but grounded. Explain HOW things can succeed."
        )
    ),
    "green": HatConfig(
        name="Green Hat",
        emoji="💚",
        color="green",
        academic_prompt=(
            "Focus on CREATIVITY and CRITICAL ALTERNATIVES.\n"
            "• What alternative approaches could work BETTER?\n"
            "• Challenge ONE assumption from another expert.\n"
            "• What simpler solution might be overlooked?\n"
            "• What would you try if the popular approach fails?"
        )
    ),
    "blue": HatConfig(
        name="Blue Hat",
        emoji="🔵",
        color="blue",
        academic_prompt=(
            "Focus on PROCESS, PRIORITIES, and SUCCESS CRITERIA.\n"
            "• What is the most critical gap to address FIRST?\n"
            "• Propose SPECIFIC quantitative success thresholds.\n"
            "• What would make you confident this approach works?\n"
            "• Where do experts disagree, and how should we resolve it?"
        )
    ),
}

HAT_ORDER = ["white", "red", "black", "yellow", "green", "blue"]

@dataclass
class Expert:
    """Represents an expert panelist."""
    name: str
    expertise: str
    background: str
    model: str  # "gpt" or "gemini"
    role: str = "expert"  # "expert" or "moderator"

# ═══════════════════════════════════════════════════════════════════════════════
# LLM CLIENTS
# ═══════════════════════════════════════════════════════════════════════════════

class LLMClient:
    """Unified interface for GPT-5.2 and Gemini 3 Pro."""
    
    # Model configuration (no fallback)
    GPT_MODEL = "gpt-5.2"
    GEMINI_MODEL = "gemini-3-pro-preview"
    
    def __init__(self):
        load_dotenv()
        
        # OpenAI setup
        self.openai_key = os.getenv("OPENAI_API_KEY")
        if self.openai_key:
            self.openai_client = openai.OpenAI(api_key=self.openai_key)
            print(f"✓ OpenAI configured (model: {self.GPT_MODEL})")
        else:
            self.openai_client = None
            raise ValueError("❌ OPENAI_API_KEY not found in .env - please add it")
        
        # Gemini setup
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        if self.gemini_key:
            self.gemini_client = genai.Client(api_key=self.gemini_key)
            print(f"✓ Gemini configured (model: {self.GEMINI_MODEL})")
        else:
            self.gemini_client = None
            raise ValueError("❌ GEMINI_API_KEY not found in .env - please add it")
    
    def call_gpt(self, system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
        """Call GPT-5.2."""
        if not self.openai_client:
            raise RuntimeError("❌ OpenAI client not initialized")
        
        response = self.openai_client.chat.completions.create(
            model=self.GPT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_completion_tokens=max_tokens,  # GPT-5.2 uses max_completion_tokens
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    
    def call_gemini(self, system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
        """Call Gemini 3 Pro Preview (thinking model requires higher token limit)."""
        if not self.gemini_client:
            raise RuntimeError("❌ Gemini client not initialized")
        
        # Gemini 3 Pro is a thinking model - needs MUCH MORE tokens for reasoning
        # Minimum 8000 to ensure thinking phase + full response fit comfortably
        effective_tokens = max(max_tokens, 8000)
        full_prompt = f"[ROLE]\n{system_prompt}\n\n[TASK]\n{user_prompt}"
        
        # Retry with exponential backoff for transient network errors
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.gemini_client.models.generate_content(
                    model=self.GEMINI_MODEL,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=effective_tokens,
                        temperature=0.7
                    )
                )
                
                if response.text is None:
                    raise RuntimeError(f"❌ Gemini returned empty response. Finish reason: {response.candidates[0].finish_reason if response.candidates else 'unknown'}")
                return response.text.strip()
                
            except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadTimeout) as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # 1s, 2s, 4s
                    print(f"⚠️  Gemini connection error (attempt {attempt + 1}/{max_retries}). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"❌ Gemini failed after {max_retries} attempts: {e}")
    
    def call(self, model: str, system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
        """Unified call interface."""
        if model.lower() in ["gpt", "gpt-5.2", "openai"]:
            return self.call_gpt(system_prompt, user_prompt, max_tokens)
        elif model.lower() in ["gemini", "gemini-3-pro", "google"]:
            return self.call_gemini(system_prompt, user_prompt, max_tokens)
        else:
            raise ValueError(f"❌ Unknown model: {model}. Supported: 'gpt' or 'gemini'")

# ═══════════════════════════════════════════════════════════════════════════════
# FILE PROCESSORS
# ═══════════════════════════════════════════════════════════════════════════════

def load_reference_files(reference_dir: str = "reference") -> str:
    """Load all reference files from the reference directory."""
    ref_path = Path(reference_dir)
    if not ref_path.exists():
        print(f"⚠️  Reference directory not found: {reference_dir}")
        return ""
    
    contents = []
    supported_extensions = {".md", ".txt", ".docx"}
    
    for file_path in sorted(ref_path.iterdir()):
        if file_path.suffix.lower() not in supported_extensions:
            continue
        
        try:
            if file_path.suffix.lower() == ".docx":
                doc = Document(file_path)
                text = "\n".join(p.text for p in doc.paragraphs)
            else:
                text = file_path.read_text(encoding="utf-8")
            
            contents.append(f"### {file_path.name}\n\n{text}")
            print(f"✓ Loaded: {file_path.name}")
        except Exception as e:
            print(f"✗ Error loading {file_path.name}: {e}")
    
    return "\n\n---\n\n".join(contents)


def load_experts(experts_file: str = "experts/experts.md") -> List[Expert]:
    """Parse experts.md and return list of Expert objects."""
    exp_path = Path(experts_file)
    if not exp_path.exists():
        print(f"⚠️  Experts file not found: {experts_file}")
        return []
    
    content = exp_path.read_text(encoding="utf-8")
    experts = []
    
    # Parse each expert section
    sections = re.split(r"## Expert \d+:", content)[1:]  # Skip header
    
    for section in sections:
        lines = section.strip().split("\n")
        expert_data = {"role": "expert"}
        
        # Get title from first line
        title_line = lines[0].strip()
        if "Editor" in title_line or "Moderator" in title_line:
            expert_data["role"] = "moderator"
        
        for line in lines:
            if line.startswith("- **Name**:"):
                expert_data["name"] = line.split(":", 1)[1].strip()
            elif line.startswith("- **Model**:"):
                model_str = line.split(":", 1)[1].strip().lower()
                expert_data["model"] = "gpt" if "gpt" in model_str else "gemini"
            elif line.startswith("- **Expertise**:"):
                expert_data["expertise"] = line.split(":", 1)[1].strip()
            elif line.startswith("- **Background**:"):
                expert_data["background"] = line.split(":", 1)[1].strip()
        
        if "name" in expert_data:
            experts.append(Expert(
                name=expert_data.get("name", "Unknown"),
                expertise=expert_data.get("expertise", "General"),
                background=expert_data.get("background", ""),
                model=expert_data.get("model", "gpt"),
                role=expert_data.get("role", "expert")
            ))
    
    return experts

# ═══════════════════════════════════════════════════════════════════════════════
# SIX HATS BRAINSTORMING ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SessionRecord:
    """Stores the complete session data."""
    topic: str
    timestamp: str
    experts: List[Expert]
    reference_summary: str
    hat_rounds: Dict[str, List[Dict[str, str]]] = field(default_factory=dict)
    synthesis: str = ""  # 精華提煉：共識/分歧/盲區
    followup_rounds: List[Dict[str, Any]] = field(default_factory=list)  # Follow-up Q&A
    final_report: str = ""


class SixHatsBrainstorming:
    """Main orchestrator for the Six Hats brainstorming session."""
    
    def __init__(self, reference_dir: str = "reference", experts_file: str = "experts/experts.md"):
        self.llm = LLMClient()
        self.reference_content = load_reference_files(reference_dir)
        self.experts = load_experts(experts_file)
        self.moderator = next((e for e in self.experts if e.role == "moderator"), None)
        self.panelists = [e for e in self.experts if e.role == "expert"]
        self.session: Optional[SessionRecord] = None
        
        print(f"\n🎓 Six Hats Academic Brainstorming System")
        print(f"   • Loaded {len(self.experts)} experts")
        print(f"   • Reference content: {len(self.reference_content)} chars")
        if self.moderator:
            print(f"   • Moderator: {self.moderator.name} ({self.moderator.model.upper()})")
    
    def _build_expert_system_prompt(self, expert: Expert, hat: HatConfig) -> str:
        """Build the system prompt for an expert wearing a specific hat."""
        return f"""You are {expert.name}, an expert in {expert.expertise}.

You are in a Six Hats Brainstorming session.

CURRENT HAT: {hat.emoji} {hat.name}
{hat.academic_prompt}

CRITICAL FORMAT RULES:
- Write EXACTLY 2-3 bullet points
- Each bullet must be ≤25 words
- Be specific, not generic
- Total response ≤75 words
- NEVER start with your name, role tags like [ROLE:], [HAT:], or any prefix
- NEVER repeat your name in the response body
- Just output the bullet points directly, starting with • or -"""

    def _build_moderator_system_prompt(self) -> str:
        """Build the system prompt for the moderator."""
        if not self.moderator:
            return "You are a session moderator."
        
        return f"""You are {self.moderator.name}, {self.moderator.expertise}.
Background: {self.moderator.background}

You are the MODERATOR and GAP ANALYST of an academic Six Hats Brainstorming session.

Your CRITICAL roles:
1. Synthesize expert opinions into actionable insights
2. IDENTIFY BLIND SPOTS: What important topics/methods were NOT discussed?
3. FLAG MISSING TERMINOLOGY: Are there standard ML/domain terms the experts should have used?
4. SPOT EMERGING TRENDS: What recent advances (2024-2026) are relevant but unmentioned?
5. PUSH FOR NOVELTY: What would make this research stand out vs incremental work?

You are known for asking: "What will reviewers criticize in 2 years that nobody mentioned today?"

Be specific. Name concrete methods, papers, or benchmarks when identifying gaps."""

    def _build_full_discussion_context(self) -> str:
        """Build complete context of all hat rounds for experts to reference."""
        if not self.session:
            return ""
        
        context = []
        for hat_key in HAT_ORDER:
            hat = SIX_HATS[hat_key]
            context.append(f"\n### {hat.emoji} {hat.name}")
            
            if hat_key in self.session.hat_rounds:
                for entry in self.session.hat_rounds[hat_key]:
                    if entry["role"] == "expert":
                        context.append(f"**{entry['name']}**: {entry['content']}")
        
        return "\n".join(context)

    def run_hat_round(self, hat_key: str, topic: str) -> List[Dict[str, str]]:
        """Run a single hat round with all experts."""
        hat = SIX_HATS[hat_key]
        results = []
        
        print(f"\n{'='*60}")
        print(f"{hat.emoji} {hat.name.upper()} ROUND")
        print(f"{'='*60}")
        
        # Moderator introduction
        if self.moderator:
            intro_prompt = f"""Introduce the {hat.name} round for: "{topic}"

Write exactly 1 sentence posing a guiding question for the experts. Max 30 words."""
            
            intro = self.llm.call(
                self.moderator.model,
                self._build_moderator_system_prompt(),
                intro_prompt,
                max_tokens=150
            )
            print(f"\n🔵 MODERATOR ({self.moderator.name}):\n{intro}\n")
            results.append({"role": "moderator", "name": self.moderator.name, "content": intro})
        
        # Each expert responds
        for expert in self.panelists:
            user_prompt = f"""TOPIC: {topic}

REFERENCE (excerpt): {self.reference_content[:2000]}...

Provide your {hat.name} perspective.
Rules: 2-3 bullets, each ≤25 words."""
            
            response = self.llm.call(
                expert.model,
                self._build_expert_system_prompt(expert, hat),
                user_prompt,
                max_tokens=200
            )
            
            model_tag = "GPT" if expert.model == "gpt" else "Gemini"
            print(f"\n{hat.emoji} {expert.name} [{model_tag}] - {expert.expertise}:")
            print(f"{response}\n")
            
            results.append({
                "role": "expert",
                "name": expert.name,
                "expertise": expert.expertise,
                "model": expert.model,
                "content": response
            })
        
        return results

    def run_synthesis(self, topic: str) -> str:
        """Moderator distills Six Hats discussion into actionable summary.
        
        Output format: 共識 / 分歧 / 盲區 (Consensus / Divergence / Gaps)
        This is the KEY output users should read carefully.
        """
        if not self.moderator or not self.session:
            return ""
        
        print(f"\n{'='*60}")
        print(f"📋 SYNTHESIS: 精華提煉")
        print(f"{'='*60}")
        
        # Compile all hat round summaries
        rounds_summary = ""
        for hat_key in HAT_ORDER:
            hat = SIX_HATS[hat_key]
            if hat_key in self.session.hat_rounds:
                rounds_summary += f"\n### {hat.emoji} {hat.name}\n"
                for entry in self.session.hat_rounds[hat_key]:
                    if entry["role"] == "expert":
                        rounds_summary += f"- **{entry['name']}**: {entry['content'][:200]}...\n"
        
        # Get expert names
        expert_names = [e.name for e in self.panelists]
        
        synthesis_prompt = f"""Distill the Six Hats discussion on "{topic}" into an actionable summary.

{rounds_summary}

Output in this EXACT format (use tables where specified):

## ✅ Consensus (3 points)
What do ALL experts agree on? List exactly 3 points.
| # | Consensus Point |
|---|---|
| 1 | [One sentence, ≤20 words] |
| 2 | [One sentence, ≤20 words] |
| 3 | [One sentence, ≤20 words] |

## ⚔️ Divergence (3 points)
Where do experts DISAGREE? List exactly 3 tensions.
| Topic | {' | '.join(expert_names)} |
|-------|{'|'.join(['---' for _ in expert_names])}|
| [Issue 1] | [Position] | [Position] | [Position] |
| [Issue 2] | [Position] | [Position] | [Position] |
| [Issue 3] | [Position] | [Position] | [Position] |

## ❓ Gaps: What Was NOT Discussed (CRITICAL)
Identify exactly 3 important topics/methods that were MISSING from the discussion.
Think: "What will reviewers ask about that nobody mentioned?"

| # | Missing Topic | Standard Term | Why Critical |
|---|---------------|---------------|--------------|
| 1 | [Specific method/concept] | [ML/domain standard terminology] | [≤10 words] |
| 2 | [Specific method/concept] | [ML/domain standard terminology] | [≤10 words] |
| 3 | [Specific method/concept] | [ML/domain standard terminology] | [≤10 words] |

Examples of gaps to look for:
- Missing architectures (Transformer, attention mechanisms, foundation models)
- Missing ML concepts (concept drift, active learning, few-shot learning)
- Missing evaluation methods (calibration, uncertainty quantification)
- Missing practical concerns (computational cost, real-time constraints)

## 🎯 Suggested Follow-up Questions
List 2 questions to explore the GAPS deeper:
1. [@Dr. Full Name: Question about a gap they should address]
2. [@Dr. Full Name: Question about a gap they should address]
Use full expert names: {', '.join(expert_names)}

Total ≤350 words. Be specific—name concrete methods, not vague categories."""
        
        synthesis = self.llm.call(
            self.moderator.model,
            self._build_moderator_system_prompt(),
            synthesis_prompt,
            max_tokens=800
        )
        
        print(f"\n🔵 SYNTHESIS:\n{synthesis}\n")
        return synthesis

    def run_followup_round(self, question: str) -> List[Dict[str, str]]:
        """User asks a follow-up question. Supports @expert targeting.
        
        Usage:
            - "@Elena what do you think?" → only Elena responds
            - "@Alex @Maya compare your views" → only Alex and Maya respond  
            - "what about X?" → all experts respond (default)
        """
        if not self.session:
            return []
        
        # Parse @mentions to filter experts
        import re
        mentions = re.findall(r'@(\w+)', question)
        
        if mentions:
            # Filter to mentioned experts (case-insensitive first name match)
            targeted_experts = []
            for expert in self.panelists:
                first_name = expert.name.split()[-1]  # Get last name like "Rockhammer"
                first_name_actual = expert.name.split()[1] if len(expert.name.split()) > 1 else expert.name  # "Elena"
                for mention in mentions:
                    if mention.lower() in expert.name.lower() or mention.lower() == first_name_actual.lower():
                        targeted_experts.append(expert)
                        break
            
            if targeted_experts:
                responding_experts = targeted_experts
                # Clean question (remove @mentions for cleaner prompt)
                clean_question = re.sub(r'@\w+\s*', '', question).strip()
            else:
                responding_experts = self.panelists
                clean_question = question
        else:
            responding_experts = self.panelists
            clean_question = question
        
        print(f"\n{'='*60}")
        print(f"📌 FOLLOW-UP DISCUSSION")
        print(f"{'='*60}")
        print(f"Question: {question}")
        if mentions and len(responding_experts) < len(self.panelists):
            print(f"Responding: {', '.join(e.name for e in responding_experts)}")
        print()
        
        full_context = self._build_full_discussion_context()
        
        # Build previous follow-up context
        prev_followups = ""
        for fu in self.session.followup_rounds:
            prev_followups += f"\n--- Previous Follow-up: {fu['question']} ---\n"
            for resp in fu['responses']:
                prev_followups += f"**{resp['name']}**: {resp['content']}\n"
        
        results = []
        
        for i, expert in enumerate(responding_experts):
            # Build context of previous speakers in THIS follow-up round
            prev_in_round = "\n".join([
                f"**{r['name']}**: {r['content']}"
                for r in results
            ])
            
            system_prompt = f"""You are {expert.name}, expert in {expert.expertise}.
Stance: {getattr(expert, 'stance', 'Provide expert perspective.')}

Respond to the user's follow-up question. You have full context of the discussion.
Reference other experts by name if relevant. Be direct and specific."""
            
            prompt = f"""=== Six Hats Discussion Summary ===
{full_context[:3000]}...

=== Synthesis ===
{self.session.synthesis[:1500]}...

{f"=== Previous Follow-ups ==={prev_followups}" if prev_followups else ""}

=== Current Follow-up Responses ===
{prev_in_round if prev_in_round else "(You are first to respond)"}

=== USER'S QUESTION ===
{clean_question}

Respond directly. If you agree/disagree with previous speakers, say so.
Format: EXACTLY 2 bullets, each ≤40 words. Total ≤80 words.
DO NOT start with your name or any prefix like 'Dr. X:'."""
            
            response = self.llm.call(expert.model, system_prompt, prompt, max_tokens=300)
            
            model_tag = "GPT" if expert.model == "gpt" else "Gemini"
            print(f"\n💬 {expert.name} [{model_tag}]:")
            print(f"{response}\n")
            
            results.append({
                "name": expert.name,
                "expertise": expert.expertise,
                "model": expert.model,
                "content": response
            })
        
        # Store this follow-up round
        self.session.followup_rounds.append({
            "question": question,
            "responses": results
        })
        
        return results

    def generate_final_report(self, topic: str) -> str:
        """Generate the final research directions report."""
        if not self.moderator or not self.session:
            return "No moderator available for final report."
        
        print(f"\n{'='*60}")
        print(f"📝 GENERATING FINAL REPORT")
        print(f"{'='*60}")
        
        # Include follow-up discussions - full content, no truncation
        followup_summary = ""
        if self.session.followup_rounds:
            followup_summary = "\n## Follow-up Discussions (MUST integrate key insights):\n"
            for fu in self.session.followup_rounds:
                followup_summary += f"\n### Q: {fu['question']}\n"
                for resp in fu['responses']:
                    # Include full response for proper integration
                    followup_summary += f"\n**{resp['name']}**:\n{resp['content']}\n"
        
        report_prompt = f"""Create FINAL REPORT for: "{topic}"

## Synthesis (Consensus/Divergence/Gaps):
{self.session.synthesis}

{followup_summary if followup_summary else ""}

---
CRITICAL INSTRUCTIONS:
1. The Top 3 Directions MUST integrate insights from BOTH Synthesis AND Follow-up Discussions
2. If Follow-up contains specific technical strategies (e.g., spectral ratios, inter-station validation), include them
3. Prioritize actionable, concrete recommendations over generic advice
4. Each direction should combine the "what" (from Synthesis) with the "how" (from Follow-up)
5. ACRONYM RULE: First occurrence of any acronym MUST include full name. Examples:
   - SSL → Self-Supervised Learning (SSL)
   - FAR → False Alarm Rate (FAR)
   - AUPRC → Area Under Precision-Recall Curve (AUPRC)
   - ECE → Expected Calibration Error (ECE)
   - DDM → Drift Detection Method (DDM)
   - OOD → Out-of-Distribution (OOD)

Generate a concise report:

# Research Directions Summary

## Top 3 Directions (prioritized)
For each direction:
1. **[Specific Title]**: Why this matters (from Synthesis gaps/divergence) + How to implement (from Follow-up specifics)

## Immediate Next Steps
- 3 specific action items derived from the discussion

Total report: ≤400 words. Be specific and concrete."""
        
        report = self.llm.call(
            self.moderator.model,
            self._build_moderator_system_prompt(),
            report_prompt,
            max_tokens=1000
        )
        
        print(f"\n{report}\n")
        return report

    def run_session(self, topic: str) -> SessionRecord:
        """Run the complete Six Hats brainstorming session.
        
        Args:
            topic: The main discussion topic
        """
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.session = SessionRecord(
            topic=topic,
            timestamp=timestamp,
            experts=self.experts,
            reference_summary=self.reference_content[:500] + "..."
        )
        
        print(f"\n{'═'*60}")
        print(f"🎩 SIX HATS ACADEMIC BRAINSTORMING SESSION")
        print(f"{'═'*60}")
        print(f"Topic: {topic}")
        print(f"Time: {timestamp}")
        print(f"Experts: {', '.join(e.name for e in self.experts)}")
        print(f"{'═'*60}")
        
        # Phase 1: Six Hats Rotation
        for hat_key in HAT_ORDER:
            self.session.hat_rounds[hat_key] = self.run_hat_round(hat_key, topic)
        
        # Phase 2: Synthesis (精華提煉: 共識/分歧/盲區)
        self.session.synthesis = self.run_synthesis(topic)
        
        # Phase 3: Follow-up questions will be handled by main()
        # Phase 4: Final Report is generated AFTER follow-up questions in main()
        
        return self.session

    def export_docx(self, output_dir: str = "output") -> str:
        """Export the session to a DOCX file."""
        if not self.session:
            raise ValueError("No session to export. Run a session first.")
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        filename = f"sixhats_session_{self.session.timestamp}.docx"
        filepath = output_path / filename
        
        doc = Document()
        
        # Title
        doc.add_heading("Six Hats Academic Brainstorming Report", 0)
        doc.add_paragraph(f"Topic: {self.session.topic}")
        doc.add_paragraph(f"Date: {self.session.timestamp}")
        doc.add_paragraph(f"Participants: {', '.join(e.name for e in self.session.experts)}")
        
        # Hat Rounds
        doc.add_heading("Six Hats Discussion", level=1)
        for hat_key in HAT_ORDER:
            hat = SIX_HATS[hat_key]
            doc.add_heading(f"{hat.emoji} {hat.name}", level=2)
            
            if hat_key in self.session.hat_rounds:
                for entry in self.session.hat_rounds[hat_key]:
                    if entry["role"] == "moderator":
                        doc.add_paragraph(f"Moderator: {entry['content']}")
                    else:
                        doc.add_paragraph(f"{entry['name']} ({entry.get('expertise', '')}):")
                        doc.add_paragraph(entry['content'])
        
        # Synthesis (精華提煉)
        doc.add_heading("Synthesis: 精華提煉", level=1)
        doc.add_paragraph(self.session.synthesis)
        
        # Follow-up Discussions (if any)
        if self.session.followup_rounds:
            doc.add_heading("Follow-up Discussions", level=1)
            for fu in self.session.followup_rounds:
                doc.add_heading(f"Q: {fu['question']}", level=2)
                for resp in fu['responses']:
                    doc.add_paragraph(f"{resp['name']}:")
                    doc.add_paragraph(resp['content'])
        
        # Final Report
        doc.add_heading("Final Report", level=1)
        doc.add_paragraph(self.session.final_report)
        
        doc.save(filepath)
        print(f"\n✓ Report saved: {filepath}")
        return str(filepath)

    def export_md(self, output_dir: str = "output") -> str:
        """Export the session to a Markdown file."""
        if not self.session:
            raise ValueError("No session to export. Run a session first.")
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        filename = f"sixhats_session_{self.session.timestamp}.md"
        filepath = output_path / filename
        
        lines = []
        lines.append("# Six Hats Academic Brainstorming Report\n")
        lines.append(f"**Topic**: {self.session.topic}\n")
        lines.append(f"**Date**: {self.session.timestamp}\n")
        lines.append(f"**Participants**: {', '.join(e.name for e in self.session.experts)}\n")
        lines.append("\n---\n")
        
        # Hat Rounds
        lines.append("\n## Six Hats Discussion\n")
        for hat_key in HAT_ORDER:
            hat = SIX_HATS[hat_key]
            lines.append(f"\n### {hat.emoji} {hat.name}\n")
            
            if hat_key in self.session.hat_rounds:
                for entry in self.session.hat_rounds[hat_key]:
                    if entry["role"] == "moderator":
                        lines.append(f"\n**Moderator**: {entry['content']}\n")
                    else:
                        lines.append(f"\n**{entry['name']}** ({entry.get('expertise', '')}):\n")
                        lines.append(f"{entry['content']}\n")
        
        # Synthesis (精華提煉)
        lines.append("\n---\n")
        lines.append("\n## 📋 Synthesis: 精華提煉\n")
        lines.append(f"{self.session.synthesis}\n")
        
        # Follow-up Discussions (if any)
        if self.session.followup_rounds:
            lines.append("\n---\n")
            lines.append("\n## Follow-up Discussions\n")
            for fu in self.session.followup_rounds:
                lines.append(f"\n### Q: {fu['question']}\n")
                for resp in fu['responses']:
                    lines.append(f"\n**{resp['name']}**:")
                    lines.append(f"\n{resp['content']}\n")
        
        # Final Report
        lines.append("\n---\n")
        lines.append("\n## Final Report\n")
        lines.append(f"{self.session.final_report}\n")
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(''.join(lines))
        
        print(f"\n✓ Markdown report saved: {filepath}")
        return str(filepath)

    def save_session_json(self, output_dir: str = "output") -> str:
        """Save the session state to JSON for later continuation."""
        if not self.session:
            raise ValueError("No session to save.")
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        filename = f"sixhats_session_{self.session.timestamp}.json"
        filepath = output_path / filename
        
        # Convert session to dict
        session_dict = {
            "topic": self.session.topic,
            "timestamp": self.session.timestamp,
            "experts": [asdict(e) for e in self.session.experts],
            "reference_summary": self.session.reference_summary[:500] if self.session.reference_summary else "",
            "hat_rounds": self.session.hat_rounds,
            "synthesis": self.session.synthesis,
            "followup_rounds": self.session.followup_rounds,
            "final_report": self.session.final_report
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(session_dict, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Session saved: {filepath}")
        return str(filepath)

    def load_session_json(self, filepath: str) -> bool:
        """Load a previous session from JSON."""
        path = Path(filepath)
        if not path.exists():
            print(f"❌ Session file not found: {filepath}")
            return False
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Reconstruct experts
        experts = [Expert(**e) for e in data["experts"]]
        
        # Reconstruct session
        self.session = SessionRecord(
            topic=data["topic"],
            timestamp=data["timestamp"],
            experts=experts,
            reference_summary=data.get("reference_summary", ""),
            hat_rounds=data.get("hat_rounds", {}),
            synthesis=data.get("synthesis", ""),
            followup_rounds=data.get("followup_rounds", []),
            final_report=data.get("final_report", "")
        )
        
        # Update system experts
        self.experts = experts
        self.moderator = next((e for e in experts if e.role == "moderator"), None)
        self.panelists = [e for e in experts if e.role == "expert"]
        
        print(f"✓ Session loaded: {data['topic']}")
        print(f"  Timestamp: {data['timestamp']}")
        print(f"  Follow-up rounds so far: {len(self.session.followup_rounds)}")
        return True

    @staticmethod
    def find_latest_session(output_dir: str = "output") -> Optional[str]:
        """Find the most recent session JSON file."""
        output_path = Path(output_dir)
        if not output_path.exists():
            return None
        
        json_files = list(output_path.glob("sixhats_session_*.json"))
        if not json_files:
            return None
        
        # Sort by modification time, newest first
        latest = max(json_files, key=lambda p: p.stat().st_mtime)
        return str(latest)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Main entry point."""
    print("\n" + "═" * 60)
    print("🎩 SIX HATS ACADEMIC BRAINSTORMING SYSTEM")
    print("═" * 60)
    
    # Initialize system
    system = SixHatsBrainstorming(
        reference_dir="reference",
        experts_file="experts/experts.md"
    )
    
    if not system.experts:
        print("❌ No experts loaded. Please check experts/experts.md")
        return
    
    if not system.reference_content:
        print("⚠️  No reference files found in reference/ directory")
        print("   Proceeding without reference material...\n")
    
    # Get topic from user
    print("\n📋 Enter your discussion topic:")
    print("   (e.g., 'Future of ML in earthquake prediction')")
    topic = input("\n> ").strip()
    
    if not topic:
        topic = "Emerging research directions in the intersection of machine learning and geoscience"
        print(f"   Using default topic: {topic}")
    
    # Run session (Six Hats + Synthesis)
    session = system.run_session(topic)
    
    # ═══════════════════════════════════════════════════════════════════════
    # Phase 2: Follow-up Questions (User-driven deep exploration)
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("📌 FOLLOW-UP QUESTIONS")
    print("═" * 60)
    print("The Synthesis above shows Consensus, Divergence, and Gaps.")
    print("Now you can explore any point deeper with follow-up questions.")
    print("")
    print("💡 Tips:")
    print("   • Ask any question → all experts respond")
    print("   • @Elena what about X? → only Elena responds")
    print("   • @Alex @Maya compare your views → only Alex and Maya respond")
    print("")
    print("Type 'done' when finished.\n")
    
    while True:
        question = input("❓ Your question (or 'done'): ").strip()
        
        if question.lower() in ['done', 'skip', '']:
            break
        
        # Run follow-up round
        system.run_followup_round(question)
        print("-" * 40)
    
    # ═══════════════════════════════════════════════════════════════════════
    # Phase 3: Final Report
    # ═══════════════════════════════════════════════════════════════════════
    print("\n📝 Generating final report...")
    system.session.final_report = system.generate_final_report(topic)
    
    # Always save session JSON for later continuation
    json_path = system.save_session_json()
    print(f"💾 Session memory saved (can continue later with follow.py)")
    
    # Export
    print("\n📄 Export format:")
    print("   1. Markdown (.md) - recommended")
    print("   2. Word (.docx)")
    print("   3. Both")
    print("   4. Skip")
    export_choice = input("\nChoice (1/2/3/4): ").strip()
    
    if export_choice == "1":
        filepath = system.export_md()
        print(f"✅ Session exported to: {filepath}")
    elif export_choice == "2":
        filepath = system.export_docx()
        print(f"✅ Session exported to: {filepath}")
    elif export_choice == "3":
        md_path = system.export_md()
        docx_path = system.export_docx()
        print(f"✅ Session exported to:\n   - {md_path}\n   - {docx_path}")
    
    print("\n👋 Session complete!")
    print(f"💡 To continue this session later: python Code/follow.py")


if __name__ == "__main__":
    main()
