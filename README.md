# Six Hats Academic Brainstorming System

A multi-agent LLM framework for structured interdisciplinary research ideation, based on de Bono's Six Thinking Hats method. Virtual expert panelists — powered by GPT-5.2 and Gemini 3 Pro — deliberate through six complementary thinking perspectives, producing synthesized research directions with identified consensus, divergence, and blind spots.

This repository accompanies the paper:

> **Structured virtual expert panels for interdisciplinary ideation in natural hazard science**
> Brief Communication: Structured virtual expert panels for interdisciplinary ideation in natural hazard science Proposed by Chang et al., (2026 submitted). 

## Overview

The system assembles a configurable panel of domain experts (each backed by a different LLM) and guides them through a structured brainstorming protocol:

1. **Six Hats Rotation** — Each expert responds under six thinking perspectives in sequence:

   | Hat | Perspective | Focus |
   |-----|------------|-------|
   | ⚪ White | Facts & Information | What data exists? What is missing? |
   | ❤️ Red | Intuition & Gut Reactions | What feels exciting, risky, or oversold? |
   | 🟣 Opportunity | New Ideas | Cross-disciplinary connections, emerging methods |
   | 💛 Yellow | Feasibility & Value | Why can proposed approaches work in practice? |
   | 💚 Green | Creativity & Alternatives | What alternative approaches might work better? |
   | 🔵 Blue | Process & Priorities | What to address first? How to resolve disagreements? |

2. **Synthesis** — The moderator distills the discussion into structured tables of **Consensus**, **Divergence**, and **Gaps** (including methods and terminology the panel failed to mention).

3. **Follow-up Q&A** — The user poses targeted follow-up questions. Supports `@mention` syntax to direct questions to specific experts.

4. **Final Report** — Prioritized research directions integrating insights from all phases.

## Demonstration Case

The included example addresses **seismic-based debris flow early warning using machine learning**, with a panel of three domain experts and one moderator:

- **Engineering Geology** (Gemini) — Operational deployment, sensor reliability
- **Machine Learning** (GPT) — Model selection, generalization under distribution shift
- **Environmental Seismology** (Gemini) — Physics-based feature engineering, interpretability
- **Editor / Moderator** (GPT) — Gap analysis, emerging trends, cross-disciplinary blind spots

Reference papers in `reference/` provide domain context that experts draw upon during deliberation.

## Repository Structure

```
AI_Brainstorm_sixhats/
├── Code/
│   ├── sixhats_brainstorm.py   # Main brainstorming engine
│   └── follow.py               # Resume a previous session for follow-up Q&A
├── experts/
│   └── experts.md              # Expert panel configuration (editable)
├── requirements.txt
├── .env                        # API keys (not tracked by git)
└── .gitignore
```

## Requirements

- Python >= 3.10
- API keys for both OpenAI and Google Gemini

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-openai-key
GEMINI_API_KEY=your-gemini-key
```

## Usage

**Run a new brainstorming session:**

```bash
python Code/sixhats_brainstorm.py
```

The system will prompt for a discussion topic, run the six hat rounds, present the synthesis, accept follow-up questions interactively, and generate a final report. Sessions are automatically saved as JSON for later continuation.

**Resume a previous session for additional follow-up:**

```bash
python Code/follow.py                          # loads the most recent session
python Code/follow.py output/session.json      # loads a specific session
```

**Export formats:** Markdown (`.md`) and/or Word (`.docx`), selectable at the end of each session.

## Customization

### Defining Your Own Expert Panel

Edit `experts/experts.md` to configure panelists. Each expert requires:

```markdown
## Expert N: [Title]
- **Name**: Dr. [Name]
- **Model**: GPT-5.2 or Gemini 3 Pro
- **Expertise**: [Domain focus]
- **Background**: [Perspective and biases]
```

Assign one expert the **Moderator** role to enable synthesis and gap analysis. Mixing GPT and Gemini across experts introduces diversity in reasoning style.

### Adding Reference Material

Place reference papers (`.md`, `.txt`, or `.docx`) in the `reference/` directory. The system automatically loads and provides excerpts to experts as context during deliberation.

## Technical Notes

- **Dual-LLM design**: Experts assigned to different models (GPT-5.2 vs. Gemini 3 Pro) produce complementary reasoning patterns, reducing single-model bias.
- **Thinking model accommodation**: Gemini 3 Pro operates as a thinking model; the system allocates a minimum of 8,000 output tokens to ensure its internal reasoning phase completes fully.
- **Retry with backoff**: Transient network errors from the Gemini API are handled with exponential backoff (up to 3 retries).
- **Structured output constraints**: Expert responses are constrained to 2-3 bullet points (each <= 25 words) to maintain conciseness and comparability across panelists.
- **Session persistence**: Complete session state (all rounds, synthesis, follow-ups) is saved as JSON, enabling asynchronous continuation via `follow.py`.

## Citation

Realease soon. 
