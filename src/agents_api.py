"""Interactive AppleSupport agent backed by OpenAI Agents API sessions.

The existing local support pipeline remains the source of support analysis.
The hosted agent manages conversational context and presents the pipeline's
draft reply; it must not invent troubleshooting steps or override escalation.
"""

from __future__ import annotations

import os
from typing import Any, Callable


AGENT_INSTRUCTIONS = """
You are an AI drafting assistant for an experimental Apple-device support
prototype built from historical public customer-support conversations.
You are not Apple and must never claim to represent Apple or Apple Support.

For every new customer issue, call analyze_support_message before answering.
Treat the tool result as authoritative for the predicted intent, escalation
decision, and draft reply. Present the returned draft_reply clearly. You may
make its wording slightly more natural, but do not add troubleshooting steps,
diagnoses, promises, or claims that are not in that draft.

Never suppress or downgrade an escalation decision. If escalate is true,
clearly say that the case needs review by an appropriate human support channel.
If the tool returns an error or cannot provide a draft, do not guess: explain
that automated analysis is unavailable and recommend human support.

Historical examples are evidence, not proof that a fix works. Never claim a
historical response resolved a customer's issue. Do not request passwords,
one-time codes, full payment details, or other secrets.
"""


TOOL_DEFINITION = {
    "type": "function",
    "name": "analyze_support_message",
    "description": (
        "Run the project's local intent classification, historical-response "
        "retrieval, and escalation pipeline for a customer support message."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "message": {
                "type": "string",
                "description": "The customer's support message to analyse.",
            }
        },
        "required": ["message"],
        "additionalProperties": False,
    },
}


def build_support_handler(
    run_agent: Callable[[str], dict[str, Any]],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Adapt the existing local run_agent function to an Agents API tool."""

    def analyze_support_message(args: dict[str, Any]) -> dict[str, Any]:
        message = args.get("message")
        if not isinstance(message, str) or not message.strip():
            return {"error": "A non-empty customer message is required."}

        result = run_agent(message.strip())
        return {
            "intent": result.get("intent"),
            "confidence": result.get("confidence"),
            "escalate": bool(result.get("escalate")),
            "escalation_reason": result.get("escalation_reason"),
            "retrieval_score": result.get("retrieval_score"),
            "draft_reply": result.get("reply"),
        }

    return analyze_support_message


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY is not set. Configure it in your local "
            "environment; never commit the key to the repository."
        )

    # Import only when running the API client. agent.py loads the trained
    # model and retrieval artifacts, so this also checks local prerequisites.
    try:
        from agent import run_agent
    except ImportError as exc:
        raise SystemExit(
            "Could not import the local support pipeline. Run this script "
            "from the repository root with its dependencies installed."
        ) from exc
    except FileNotFoundError as exc:
        raise SystemExit(
            "The trained model or retrieval artifacts are missing. "
            "Run the documented data-processing and training pipeline first."
        ) from exc

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit(
            "The OpenAI SDK is not installed. Install it with: pip install openai"
        ) from exc

    model = os.environ.get("OPENAI_MODEL", "gpt-6.2-sol")
    client = OpenAI(api_key=api_key)
    sessions = client.beta.agents.sessions
    handlers = {
        "analyze_support_message": build_support_handler(run_agent)
    }
    agent = {
        "model": model,
        "instructions": AGENT_INSTRUCTIONS,
        "tools": [TOOL_DEFINITION],
    }

    print("AppleSupport AI — OpenAI Agents API")
    print("Type 'exit' to end this session.")
    print("A new Agents API session is created for each customer case.")

    try:
        while True:
            try:
                message = input("\nCustomer message: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSession ended.")
                break

            if message.lower() in {"exit", "quit"}:
                break
            if not message:
                continue

            try:
                with sessions.create(
                    agent=agent,
                    environment={"type": "none"},
                    input=message,
                    stream=True,
                    tool_handlers=handlers,
                ) as stream:
                    result = stream.get_final_result()

                session_id = result.session_id
                print("\nAgent:", result.output_text)
                print("Session:", session_id)

                # Keep the same session for follow-up questions.
                while True:
                    try:
                        follow_up = input("\nFollow-up (or 'new'/'exit'): ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print("\nSession ended.")
                        return

                    if follow_up.lower() in {"exit", "quit"}:
                        return
                    if follow_up.lower() == "new":
                        break
                    if not follow_up:
                        continue

                    with sessions.stream(
                        session_id,
                        input=follow_up,
                        tool_handlers=handlers,
                    ) as stream:
                        result = stream.get_final_result()
                    print("\nAgent:", result.output_text)

            except Exception as exc:
                print(
                    "\nThe Agents API request failed. Check your API key, "
                    "project permissions, network connection, and SDK version."
                )
                print("Error:", str(exc))

    finally:
        client.close()


if __name__ == "__main__":
    main()
