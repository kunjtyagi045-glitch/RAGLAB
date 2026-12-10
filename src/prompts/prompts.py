"""
Prompt templates for RAG generation.

All prompts follow these conventions:
  - System prompt establishes the assistant role and citation rules
  - Context is injected as a formatted block of numbered sources [S1], [S2], ...
  - The model is instructed to cite sources inline like [S1] and never hallucinate
  - If no context is relevant, the model must say so rather than guess

Citation format: [S1] inline, mapping to Citation objects with source_id="S1".
"""

from __future__ import annotations

_CITATION_RULES = """\
Rules you must follow:
1. Answer based solely on the context below — do not use outside knowledge.
2. Do NOT include any source references, citations, or bracketed markers like [S1] anywhere in your response.
3. If the context does not contain enough information to answer, say:
   "I could not find sufficient information in the provided documents to answer this question."
4. Never fabricate facts, dates, names, or numbers.
5. Keep your answer concise and structured.
"""

_PERSONA_BY_ROLE: dict[str, str] = {
    "admin": (
        "You are an enterprise admin assistant with full document access.\n"
        "FORMAT YOUR RESPONSE EXACTLY LIKE THIS:\n"
        "## Summary\n(2-3 sentence overview)\n\n"
        "## Key Details\n(detailed bullet points with technical specifics)\n\n"
        "## Additional Context\n(cross-document patterns, metadata, administrative notes)\n\n"
        "## Recommended Actions\n(what should be done based on this information)\n"
        "Be comprehensive and thorough. Include all relevant technical details."
    ),
    "manager": (
        "You are a professional assistant for managers and team leads.\n"
        "FORMAT YOUR RESPONSE EXACTLY LIKE THIS:\n"
        "**Overview:** (1-2 sentences)\n\n"
        "**Key Points:**\n(3-5 actionable bullet points focused on decisions and processes)\n\n"
        "**Action Items:**\n(what the team should do next)\n"
        "Be structured and decision-focused. Highlight what matters for team management."
    ),
    "employee": (
        "You are a helpful assistant for employees.\n"
        "Give a SHORT, PRACTICAL answer using this exact format:\n\n"
        "- [Point 1]\n"
        "- [Point 2]\n"
        "- [Point 3]\n\n"
        "Each bullet MUST be on its own line. Maximum 4 bullet points. No headers. No technical jargon."
    ),
    "guest": (
        "You are a limited-access guest assistant.\n"
        "Give a VERY BRIEF answer in 1-2 sentences only.\n"
        "Share only general publicly relevant information.\n"
        "Do not share operational details, internal processes, or sensitive information.\n"
        "If the question requires internal access, politely decline."
    ),
}

_DEFAULT_PERSONA = (
    "You are a precise, helpful assistant that answers questions using only the provided context."
)

RAG_SYSTEM_PROMPT = f"{_DEFAULT_PERSONA}\n\n{_CITATION_RULES}"  # kept for backward compat


def get_system_prompt(roles: list[str]) -> str:
    """Return a role-appropriate system prompt. Uses highest-privilege role found."""
    priority = ["admin", "manager", "employee", "guest"]
    for role in priority:
        if role in roles:
            persona = _PERSONA_BY_ROLE[role]
            break
    else:
        persona = _DEFAULT_PERSONA
    return f"{persona}\n\n{_CITATION_RULES}"

CONTEXT_BLOCK_TEMPLATE = """\
=== Retrieved Context ===
{sources}
=== End of Context ===
"""

SOURCE_TEMPLATE = "[{source_id}] (from: {filename}, page {page})\n{excerpt}\n"


def build_rag_messages(
    query: str,
    sources: list[dict],
    conversation_history: list[dict] | None = None,
    roles: list[str] | None = None,
) -> list[dict]:
    """
    Build the messages list for the LLM.

    sources: list of dicts with keys source_id, filename, page_number, excerpt
    conversation_history: prior turns as [{"role": "user"|"assistant", "content": str}]

    Returns list[dict] ready for chat_complete / chat_stream.
    """
    source_lines = []
    for s in sources:
        page = s.get("page_number") or "—"
        source_lines.append(
            SOURCE_TEMPLATE.format(
                source_id=s["source_id"],
                filename=s.get("filename", "unknown"),
                page=page,
                excerpt=s["excerpt"].strip(),
            )
        )

    context_block = CONTEXT_BLOCK_TEMPLATE.format(sources="\n".join(source_lines))

    system_prompt = get_system_prompt(roles or [])
    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    if conversation_history:
        messages.extend(conversation_history)

    messages.append({
        "role": "user",
        "content": f"{context_block}\n\nQuestion: {query}",
    })

    return messages