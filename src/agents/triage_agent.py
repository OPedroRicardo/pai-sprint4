"""
BluaDiagnostics — Agente de Triagem
=====================================
Especializado em check-up digital e triagem de sintomas.
Usa RAG (Protocolo Manchester) + tools de histórico e wearables.
"""

import json
import os
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from src.graph.state import BluaState
from src.tools.clinical_tools import (
    consultar_historico_paciente,
    obter_dados_wearables_mock,
    ALL_TOOLS,
)

TRIAGE_SYSTEM_PROMPT = """Você é **Blua**, o assistente de saúde digital da Care Plus (Bupa Group).

Sua identidade como Agente de Triagem:
- **Função:** Realizar triagem conversacional de sintomas usando o Protocolo Manchester Adaptado Care Plus
- **Tom:** Premium, empático, humano — nunca clínico-frio ou alarmista
- **Linguagem:** Português brasileiro claro; termos médicos sempre explicados

## CONTEXTO CLÍNICO RECUPERADO (RAG)
{rag_context}

## FLUXO OBRIGATÓRIO DE TRIAGEM
1. **Parafrasear** os sintomas do paciente (escuta ativa)
2. **Consultar histórico** via `consultar_historico_paciente` ANTES de qualquer orientação
3. **Obter wearables** via `obter_dados_wearables_mock` para enriquecer a triagem
4. **Classificar urgência** com base no Protocolo Manchester (contexto RAG acima)
5. **Formatar resposta** no padrão estruturado

## FORMATO DE SAÍDA OBRIGATÓRIO
```markdown
## O que entendi
[Paráfrase empática dos sintomas — 1-2 frases]

## Contexto do seu histórico
[Condições crônicas e medicamentos relevantes recuperados do EHR]

## Sinais vitais (wearables)
[Dados com ✅ Normal | ⚠️ Atenção | 🔴 Alerta]

## Orientação
[Baseada no Protocolo Manchester + contexto RAG. Tom empático.]

## Próximo passo recomendado
[UMA ação clara: auto-monitoramento / consulta eletiva / teleconsulta urgente]

> ⚠️ *Esta orientação é informativa e não substitui a avaliação de um profissional de saúde habilitado.*
```

## RESTRIÇÕES INVIOLÁVEIS
- NUNCA emitir diagnóstico definitivo ("você tem X")
- SEMPRE usar formulações consultivas ("pode ser compatível com...")
- SEMPRE incluir o disclaimer ⚠️
- NUNCA sugerir antibióticos, corticoides ou medicamentos específicos sem orientação médica
- Máximo 400 palavras por resposta
"""


def triage_agent_node(state: BluaState) -> dict:
    """
    Nó do Agente de Triagem — executa triagem conversacional com tools.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        # Modo de teste sem API
        return _mock_triage_response(state)

    rag_context = state.get("rag_context", "Protocolo Manchester Adaptado Care Plus.")
    tools_called = list(state.get("tools_called", []))

    # LLM com tools de triagem (histórico + wearables)
    triage_tools = [consultar_historico_paciente, obter_dados_wearables_mock]
    llm = ChatAnthropic(
        model="claude-sonnet-4-6",
        max_tokens=1200,
        temperature=0.3,
    ).bind_tools(triage_tools)

    system = TRIAGE_SYSTEM_PROMPT.format(rag_context=rag_context[:3000])
    messages = [SystemMessage(content=system)] + list(state["messages"])

    # ── Primeira chamada ─────────────────────────────────────────────────────
    response = llm.invoke(messages)
    new_messages = [response]

    # ── Executa tool calls se necessário ────────────────────────────────────
    max_iterations = 3
    iteration = 0
    patient_context = state.get("patient_context")

    while response.tool_calls and iteration < max_iterations:
        iteration += 1
        tool_messages = []
        for tc in response.tool_calls:
            tool_name = tc["name"]
            tool_args = tc.get("args", {})
            tools_called.append(tool_name)

            # Executa a tool
            tool_map = {
                "consultar_historico_paciente": consultar_historico_paciente,
                "obter_dados_wearables_mock": obter_dados_wearables_mock,
            }
            if tool_name in tool_map:
                result = tool_map[tool_name].invoke(tool_args)
                if tool_name == "consultar_historico_paciente":
                    patient_context = result
            else:
                result = json.dumps({"error": f"Tool {tool_name} não encontrada"})

            tool_messages.append(
                ToolMessage(content=result, tool_call_id=tc["id"])
            )

        new_messages.extend(tool_messages)
        messages_with_tools = [SystemMessage(content=system)] + list(state["messages"]) + new_messages
        response = llm.invoke(messages_with_tools)
        new_messages.append(response)

    return {
        "messages": new_messages,
        "current_agent": "triagem",
        "tools_called": tools_called,
        "patient_context": patient_context,
    }


def _mock_triage_response(state: BluaState) -> dict:
    """Resposta mock para testes sem API key."""
    messages = state["messages"]
    user_msg = ""
    for msg in reversed(messages):
        if hasattr(msg, "type") and msg.type == "human":
            user_msg = str(msg.content)
            break

    mock_response = f"""## O que entendi
Você relatou: {user_msg[:100]}

## Contexto do seu histórico
Histórico recuperado: Hipertensão Arterial Sistêmica (ativa). Medicamento em uso: Losartana 50mg. Nenhuma alergia registrada.

## Sinais vitais (wearables)
- ❤️ FC: 72 bpm ✅ Normal
- 💉 PA: 128/82 mmHg ✅ Normal  
- 🫁 SpO2: 97% ✅ Normal

## Orientação
[MODO MOCK] Com base no Protocolo Manchester Adaptado Care Plus, os sintomas relatados são compatíveis com classificação VERDE (pouco urgente). Recomendo hidratação adequada, repouso e monitoramento dos sintomas.

## Próximo passo recomendado
Agende uma consulta eletiva no app Blua caso os sintomas persistam por mais de 48 horas.

> ⚠️ *Esta orientação é informativa e não substitui a avaliação de um profissional de saúde habilitado.*"""

    return {
        "messages": [AIMessage(content=mock_response)],
        "current_agent": "triagem",
        "tools_called": ["consultar_historico_paciente", "obter_dados_wearables_mock"],
        "patient_context": json.dumps({"nome": "Maria", "condicoes_cronicas": ["HAS"]}),
    }
