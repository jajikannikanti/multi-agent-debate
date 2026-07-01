# Multi-Agent Debate System

Three LLM agents independently answer a question, a critic scores each 
response against a rubric, and an orchestrator synthesizes the 
highest-quality elements into a final answer.

---

## What It Does

Given any complex question, the system fans out to three agents with 
distinct reasoning personas — detail-focused, concise, and devil's 
advocate. A fourth LLM critic evaluates each answer on accuracy, 
completeness, and reasoning quality. If any answer scores above 70/100, 
a synthesizer combines the best elements. If not, the system escalates 
to human input.

---

## Architecture

Question
│
▼
Orchestrator (LangGraph)
├── detail_agent     ─┐
├── concise_agent    ─┼── parallel via Send API
└── devils_advocate  ─┘
│
▼ (sanitized for prompt injection)
Critic Agent
│ (Pydantic-validated JSON output)
▼
confidence check
├── ≥ 70 → Synthesizer → Final Answer
└── < 70 → Human Input

---

## Tech Stack

- **LangGraph** — parallel agent orchestration using Send API (fan-out + collect)
- **Gemini-2.5-flash** — LLM inference for all agents
- **Pydantic v2** — structured output validation for critic JSON
- **LangSmith** — tracing and observability across all agent calls

---

## Setup

```bash
git clone <repo>
cd multi_agent_debate

python -m venv .venv
source .venv/bin/activate
pip install langgraph langchain-core langchain-groq pydantic python-dotenv langsmith
```

Create `.env`:

GROQ_API_KEY=your_key
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_key
LANGSMITH_PROJECT=multi-agent-debate

```bash
python main.py
```

---

## Key Concepts Demonstrated

- **Orchestrator-subagent architecture** — one graph coordinates multiple 
  specialized agents without any agent knowing the others exist
- **LangGraph Send API** — parallel node dispatch with automatic result 
  merging via operator.add
- **LLM-as-judge** — critic agent scores outputs against a structured rubric 
  instead of relying on human evaluation
- **Pydantic output validation** — critic JSON is validated at the boundary 
  before downstream code touches it, with retry logic on failure
- **Prompt injection defense** — all inter-agent messages are sanitized 
  before being passed into the next agent's context
- **Confidence-gated human escalation** — system knows when to stop and ask 
  a human rather than synthesizing low-quality outputs

---

## Example Output

🎯 Question: The Monty Hall problem: should you switch doors? Explain whether probability is affected by the host's action.

Running generators in parallel...
INFO:google_genai.models:AFC is enabled with max remote calls: 10.
INFO:google_genai.models:AFC is enabled with max remote calls: 10.
INFO:google_genai.models:AFC is enabled with max remote calls: 10.
INFO:httpx:HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent "HTTP/1.1 200 OK"
INFO:httpx:HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent "HTTP/1.1 200 OK"
INFO:httpx:HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent "HTTP/1.1 200 OK"
INFO:google_genai.models:AFC is enabled with max remote calls: 10.
INFO:httpx:HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent "HTTP/1.1 200 OK"
INFO:agents.critic:Critic succeeded on attempt 1
INFO:google_genai.models:AFC is enabled with max remote calls: 10.
INFO:httpx:HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent "HTTP/1.1 200 OK"

============================================================
CRITIC SCORES:
  detail_agent: 100.0/100
    → This agent provides a comprehensive and perfectly accurate explanation of the Monty Hall problem. It...
  concise_agent: 79.0/100
    → The agent correctly states that one should switch doors and accurately identifies that the host's in...
  devils_advocate_agent: 92.5/100
    → This agent accurately answers the core question and provides excellent reasoning, particularly in ch...

FINAL ANSWER:
In the Monty Hall problem, you **should absolutely switch doors**. Switching doors increases your probability of winning the car from 1/3 to 2/3. This counter-intuitive outcome is entirely due to the host's specific, informed actions, which fundamentally alter the probability landscape.

Here's why:

1.  **Initial Probabilities:** When you first choose a door, you have a 1/3 chance of picking the car and a 2/3 chance of picking a goat. Crucially, this also means there's a 2/3 chance the car is behind one of the *other two* doors.

2.  **The Host's Informed Action:** The host's action is not random; it's a strategic revelation based on knowledge. The rules of the Monty Hall problem state that the host:
    *   **Always knows** where the car is.
    *   **Always opens a door with a goat** from the two unchosen doors.
    *   **Never opens** the door you initially picked.
    *   **Always offers** the option to switch.

3.  **How Probability Shifts:**
    *   **If you initially picked the car (1/3 chance):** The host *must* open one of the two goat doors. If you switch, you will lose.
    *   **If you initially picked a goat (2/3 chance):** The host *must* open the *other* goat door. This leaves only two doors: your initial goat door and the car door. If you switch, you will win.

    Because there's a 2/3 chance you initially picked a goat, there's a 2/3 chance that switching will lead to a win. The host's action of revealing a goat door effectively concentrates the initial 2/3 probability of the unchosen doors onto the *single remaining unopened door*. You're not choosing between your door and a random other door; you're choosing between your door (1/3 chance) and the collective probability of the *other two doors* (2/3 chance), which has now been focused onto one door.

4.  **Addressing the "50/50" Intuition Trap:** Many people mistakenly believe that after one goat door is revealed, the chances become 50/50 between the two remaining closed doors. This is incorrect because it ignores the host's knowledge and constrained actions. If the host didn't know where the car was and randomly opened a door that *happened* to be a goat, then the probabilities would indeed be 50/50. However, the host's *guarantee* to always open a goat door from the unchosen set is the critical piece of information that makes switching advantageous.

In summary, the host's informed and constrained action provides new information that fundamentally changes the probabilities. It's not just "an action," but a strategic move that allows the player to leverage the initial 2/3 probability of the unchosen doors, making switching the optimal strategy.
============================================================