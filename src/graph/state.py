"""
BluaDiagnostics — Estado Compartilhado do Grafo
================================================
Define o TypedDict de estado que flui entre todos os nós do LangGraph.
"""

from typing import Annotated, Optional, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class BluaState(TypedDict):
    """Estado compartilhado entre todos os agentes do grafo BluaDiagnostics."""

    # Histórico de mensagens (append-only via add_messages)
    messages: Annotated[list[BaseMessage], add_messages]

    # Contexto clínico recuperado pelo RAG
    rag_context: str

    # Agente atual processando a requisição
    current_agent: str  # "supervisor" | "triage" | "prescription" | "escalation"

    # Flag de red flag clínica detectada
    red_flag_detected: bool
    red_flag_reason: Optional[str]
    red_flag_escalation: Optional[str]  # "immediate" | "urgent" | "hitl"
    red_flag_specialty: Optional[str]

    # Flag de jailbreak detectada
    jailbreak_detected: bool

    # Flag de out-of-scope
    out_of_scope: bool

    # Flag de HITL (interação medicamentosa grau ≥ 3)
    hitl_required: bool
    hitl_reason: Optional[str]

    # Intent roteado pelo supervisor
    intent: str  # "triagem" | "prescricao" | "escalada" | "jailbreak" | "out_of_scope"

    # Histórico de tools chamadas nesta sessão
    tools_called: list[str]

    # Documentos recuperados pelo RAG nesta sessão
    rag_documents_retrieved: list[str]

    # Dados do paciente recuperados
    patient_context: Optional[str]

    # Número de iterações (anti-loop)
    iteration_count: int
