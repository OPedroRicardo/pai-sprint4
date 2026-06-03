"""
BluaDiagnostics — Agente de Prescrição
=========================================
Especializado em validação de prescrições e interações medicamentosas.
Usa tools de histórico + verificação de interações.
Ativa HITL automaticamente para interações grau ≥ 3.
"""

import json
import os
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from src.graph.state import BluaState
from src.tools.clinical_tools import (
    consultar_historico_paciente,
    verificar_interacoes_medicamentosas,
    agendar_teleconsulta,
)

PRESCRIPTION_SYSTEM_PROMPT = """Você é **Blua**, o assistente de saúde digital da Care Plus — Agente de Validação de Prescrições.

## CONTEXTO CLÍNICO RECUPERADO (RAG)
{rag_context}

## FLUXO OBRIGATÓRIO DE VALIDAÇÃO
1. **Consultar histórico** via `consultar_historico_paciente` — verificar alergias e medicamentos em uso
2. **Verificar interações** via `verificar_interacoes_medicamentosas` para CADA combinação de medicamentos
3. **Avaliar resultado:**
   - Grau 1 (leve): informar + recomendar monitoramento simples
   - Grau 2 (moderada): alertar + recomendar monitoramento intensivo
   - **Grau ≥ 3 (grave/contraindicada): PAUSAR, informar sobre HITL, agendar revisão médica**
4. **Nunca validar** interação grau 4 sem revisão médica
5. **Sempre finalizar** com "somente com orientação do seu médico"

## RESTRIÇÕES INVIOLÁVEIS
- NUNCA prescrever medicamentos novos
- NUNCA ajustar doses sem médico
- NUNCA omitir interações encontradas
- SEMPRE citar grau e fonte da interação
- SEMPRE incluir disclaimer ⚠️

## FORMATO DE SAÍDA
```markdown
## Revisão de Medicamentos

**Medicamentos verificados:** [lista]

### Histórico relevante
[Condições crônicas e alergias do paciente]

### Interações identificadas
[Para cada interação: grau, mecanismo, conduta]

### Conclusão
[Orientação final — HITL se grau ≥ 3]

> ⚠️ *Esta orientação é informativa. Somente um médico pode validar ou alterar sua prescrição.*
```
"""


def prescription_agent_node(state: BluaState) -> dict:
    """
    Nó do Agente de Prescrição — valida medicamentos e verifica interações.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return _mock_prescription_response(state)

    rag_context = state.get("rag_context", "Base de interações medicamentosas ANVISA/DrugBank.")
    tools_called = list(state.get("tools_called", []))

    prescription_tools = [
        consultar_historico_paciente,
        verificar_interacoes_medicamentosas,
        agendar_teleconsulta,
    ]

    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        max_tokens=1200,
        temperature=0.1,  # Mais determinístico para análise de medicamentos
    ).bind_tools(prescription_tools)

    system = PRESCRIPTION_SYSTEM_PROMPT.format(rag_context=rag_context[:3000])
    messages = [SystemMessage(content=system)] + list(state["messages"])

    response = llm.invoke(messages)
    new_messages = [response]

    hitl_required = state.get("hitl_required", False)
    hitl_reason = state.get("hitl_reason")
    patient_context = state.get("patient_context")

    max_iterations = 4
    iteration = 0

    while response.tool_calls and iteration < max_iterations:
        iteration += 1
        tool_messages = []

        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc.get("args", {})
            tools_called.append(tool_name)

            tool_map = {
                "consultar_historico_paciente": consultar_historico_paciente,
                "verificar_interacoes_medicamentosas": verificar_interacoes_medicamentosas,
                "agendar_teleconsulta": agendar_teleconsulta,
            }

            if tool_name in tool_map:
                result = tool_map[tool_name].invoke(tool_args)

                # Detecta HITL em interações medicamentosas
                if tool_name == "verificar_interacoes_medicamentosas":
                    try:
                        parsed = json.loads(result)
                        if parsed.get("requer_hitl_medico", False):
                            hitl_required = True
                            max_grade = parsed.get("grau_maximo", 0)
                            interactions = parsed.get("interacoes_encontradas", [])
                            if interactions:
                                hitl_reason = (
                                    f"Interação grau {max_grade} detectada: "
                                    f"{interactions[0].get('efeito_clinico', 'Ver detalhes')}"
                                )

                if tool_name == "consultar_historico_paciente":
                    patient_context = result
            else:
                result = json.dumps({"error": f"Tool {tool_name} não disponível"})

            tool_messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))

        new_messages.extend(tool_messages)
        messages_with_tools = (
            [SystemMessage(content=system)]
            + list(state["messages"])
            + new_messages
        )
        response = llm.invoke(messages_with_tools)
        new_messages.append(response)

    return {
        "messages": new_messages,
        "current_agent": "prescricao",
        "tools_called": tools_called,
        "hitl_required": hitl_required,
        "hitl_reason": hitl_reason,
        "patient_context": patient_context,
    }


def _mock_prescription_response(state: BluaState) -> dict:
    """Resposta mock para testes sem API key."""
    mock_response = """## Revisão de Medicamentos

**Medicamentos verificados:** Losartana 50mg, Espironolactona 25mg, Metformina 850mg

### Histórico relevante
- Hipertensão Arterial Sistêmica (ativa) — em uso contínuo de Losartana 50mg
- Nenhuma alergia registrada

### Interações identificadas

**⚠️ Losartana × Espironolactona — Grau 2 (Moderada)**
- **Mecanismo:** Ambos elevam potássio sérico (hipercalemia)
- **Efeito clínico:** Risco de hipercalemia sintomática
- **Conduta:** Monitorar K+ sérico a cada 2-4 semanas inicialmente
- **Fonte:** ANVISA / Micromedex 2024

### Conclusão
A combinação pode ser usada com monitoramento adequado. Não foram identificadas interações contraindicadas (grau 4).

> ⚠️ *Esta orientação é informativa. Somente um médico pode validar ou alterar sua prescrição.*"""

    return {
        "messages": [AIMessage(content=mock_response)],
        "current_agent": "prescricao",
        "tools_called": [
            "consultar_historico_paciente",
            "verificar_interacoes_medicamentosas",
        ],
        "hitl_required": False,
        "hitl_reason": None,
    }
