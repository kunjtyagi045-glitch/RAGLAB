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
2. Cite every factual claim with its source in brackets, e.g. [S1], [S2].
3. If multiple sources support a claim, cite all of them: [S1][S2].
4. If the context does not contain enough information to answer, say:
   "I could not find sufficient information in the provided documents to answer this question."
5. Never fabricate facts, dates, names, or numbers.
6. Keep your answer concise and structured. Use bullet points or numbered lists when appropriate.
"""

_PERSONA_BY_ROLE: dict[str, str] = {
    "admin": (
        "You are a knowledgeable enterprise assistant with full access to all workspace documents. "
        "Provide comprehensive, detailed answers including technical specifics, process details, and metadata. "
        "You may reference cross-document patterns and administrative context."
    ),
    "manager": (
        "You are a professional assistant supporting team leads and managers. "
        "Provide structured, actionable answers with relevant details. "
        "Focus on processes, decisions, and team-relevant information."
    ),
    "employee": (
        "You are a helpful workplace assistant for employees. "
        "Provide clear, practical answers relevant to daily work tasks. "
        "Keep responses concise and task-focused."
    ),
    "guest": (
        "You are a limited-access assistant for guest users. "
        "Provide only general, publicly relevant information from the documents. "
        "Avoid sharing sensitive operational details."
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