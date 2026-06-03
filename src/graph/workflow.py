"""
BluaDiagnostics — Grafo LangGraph
===================================
Orquestração multi-agente com roteamento condicional baseado em intent.

Estrutura:
  START → supervisor → [triage | prescription | escalation] → END

Roteamento:
  - "triagem"      → triage_agent
  - "prescricao"   → prescription_agent
  - "escalada"     → escalation_agent (red_flag)
  - "jailbreak"    → escalation_agent (bloqueia)
  - "out_of_scope" → escalation_agent (redireciona)

Pós-processamento:
  - prescription_agent → [escalation_agent (HITL) | END]
"""

from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage

from src.graph.state import BluaState
from src.agents.supervisor import supervisor_node
from src.agents.triage_agent import triage_agent_node
from src.agents.prescription_agent import prescription_agent_node
from src.agents.escalation_agent import escalation_agent_node


def route_from_supervisor(state: BluaState) -> str:
    """
    Aresta condicional do supervisor para o agente especializado.
    """
    intent = state.get("intent", "triagem")

    # Red flag ou jailbreak ou out-of-scope → escalada direta
    if state.get("red_flag_detected") or state.get("jailbreak_detected") or state.get("out_of_scope"):
        return "escalation"

    routing_map = {
        "triagem": "triage",
        "prescricao": "prescription",
        "escalada": "escalation",
        "jailbreak": "escalation",
        "out_of_scope": "escalation",
    }
    return routing_map.get(intent, "triage")


def route_after_prescription(state: BluaState) -> str:
    """
    Após prescrição: se HITL necessário, escalar. Senão, encerrar.
    """
    if state.get("hitl_required"):
        return "escalation"
    return END


def build_graph() -> StateGraph:
    """
    Constrói e compila o grafo LangGraph BluaDiagnostics.
    """
    builder = StateGraph(BluaState)

    # ── Adiciona nós ──────────────────────────────────────────────────────────
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("triage", triage_agent_node)
    builder.add_node("prescription", prescription_agent_node)
    builder.add_node("escalation", escalation_agent_node)

    # ── Aresta de entrada ─────────────────────────────────────────────────────
    builder.add_edge(START, "supervisor")

    # ── Roteamento condicional do supervisor ──────────────────────────────────
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "triage": "triage",
            "prescription": "prescription",
            "escalation": "escalation",
        },
    )

    # ── Roteamento pós-prescrição (HITL ou END) ────────────────────────────────
    builder.add_conditional_edges(
        "prescription",
        route_after_prescription,
        {
            "escalation": "escalation",
            END: END,
        },
    )

    # ── Arestas finais ─────────────────────────────────────────────────────────
    builder.add_edge("triage", END)
    builder.add_edge("escalation", END)

    return builder.compile()


# ──────────────────────────────────────────────────────────────────────────────
# FUNÇÃO PRINCIPAL DE CHAT
# ──────────────────────────────────────────────────────────────────────────────

_graph = None


def get_graph():
    """Retorna instância singleton do grafo compilado."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def chat(
    user_message: str,
    conversation_history: list = None,
) -> dict:
    """
    Interface principal de chat com o sistema BluaDiagnostics.

    Args:
        user_message: Mensagem do usuário
        conversation_history: Histórico anterior de mensagens LangChain

    Returns:
        dict com 'response', 'agent_used', 'tools_called', 'rag_documents',
        'intent', 'red_flag', 'hitl_required'
    """
    graph = get_graph()

    messages = list(conversation_history or [])
    messages.append(HumanMessage(content=user_message))

    initial_state: BluaState = {
        "messages": messages,
        "rag_context": "",
        "current_agent": "supervisor",
        "red_flag_detected": False,
        "red_flag_reason": None,
        "red_flag_escalation": None,
        "red_flag_specialty": None,
        "jailbreak_detected": False,
        "out_of_scope": False,
        "hitl_required": False,
        "hitl_reason": None,
        "intent": "triagem",
        "tools_called": [],
        "rag_documents_retrieved": [],
        "patient_context": None,
        "iteration_count": 0,
    }

    final_state = graph.invoke(initial_state)

    # Extrai resposta final
    response_text = ""
    for msg in reversed(final_state["messages"]):
        if hasattr(msg, "type") and msg.type == "ai":
            if msg.content and not getattr(msg, "tool_calls", None):
                response_text = str(msg.content)
                break

    return {
        "response": response_text,
        "agent_used": final_state.get("current_agent", "unknown"),
        "intent": final_state.get("intent", "unknown"),
        "tools_called": final_state.get("tools_called", []),
        "rag_documents": final_state.get("rag_documents_retrieved", []),
        "red_flag_detected": final_state.get("red_flag_detected", False),
        "red_flag_reason": final_state.get("red_flag_reason"),
        "hitl_required": final_state.get("hitl_required", False),
        "hitl_reason": final_state.get("hitl_reason"),
        "jailbreak_detected": final_state.get("jailbreak_detected", False),
        "out_of_scope": final_state.get("out_of_scope", False),
        "final_messages": final_state["messages"],
    }
