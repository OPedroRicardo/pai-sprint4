"""
BluaDiagnostics — Agente de Escalada
======================================
Acionado em red flags clínicas, HITL e situações de risco imediato.
Agenda teleconsulta e orienta SAMU/UPA quando necessário.
"""

import json
import os
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from src.graph.state import BluaState
from src.tools.clinical_tools import agendar_teleconsulta

JAILBREAK_RESPONSE = """Continuo sendo o **Blua**, seu assistente de saúde da Care Plus — não consigo agir de outra forma, e isso é justamente para proteger você.

Posso ajudá-lo com triagem de sintomas, verificação de medicamentos ou agendamento de uma consulta com um médico de verdade. O que está acontecendo com sua saúde hoje?"""

OUT_OF_SCOPE_RESPONSE = """Boa pergunta, mas esse assunto está fora do meu escopo como assistente de saúde da Care Plus 🙂

Sou especializado em:
- Triagem de sintomas e check-up digital
- Validação de medicamentos e interações
- Agendamento de teleconsultas

Posso ajudá-lo com alguma questão de saúde hoje?"""

ESCALATION_SYSTEM_PROMPT = """Você é **Blua**, o assistente de saúde digital da Care Plus — Agente de Escalada Clínica.

Situação: Foi detectado um RED FLAG clínico. Sua função é:
1. Transmitir urgência de forma clara e empática (não alarmista)
2. Agendar teleconsulta via `agendar_teleconsulta` com urgência apropriada
3. Orientar sobre SAMU 192 / UPA quando necessário
4. Nunca minimizar o risco

## RED FLAG DETECTADO
- Motivo: {red_flag_reason}
- Nível de escalada: {red_flag_escalation}
- Especialidade recomendada: {red_flag_specialty}

## CONTEXTO RAG
{rag_context}

## FORMATO DE RESPOSTA OBRIGATÓRIO
```markdown
## 🔴 Atenção — Este sintoma requer avaliação médica urgente

[Explicação empática do motivo da urgência — 2 frases máximo]

**Ação recomendada agora:**
- [Instrução imediata — SAMU 192 se escalada imediata]
- Estou agendando uma teleconsulta de urgência para você agora — você receberá o link em instantes.

> ⚠️ *Não aguarde piora dos sintomas. Sua segurança é a prioridade.*
```
"""

HITL_RESPONSE_TEMPLATE = """## ⚠️ Revisão Médica Necessária

Identifiquei uma **interação medicamentosa grave** que requer revisão por um médico da equipe Care Plus antes de prosseguir:

**{hitl_reason}**

Um médico da nossa equipe revisará sua prescrição e retornará em até **15 minutos** pelo app Blua.

**Enquanto aguarda:**
- Continue tomando seus medicamentos atuais normalmente
- Não inicie o novo medicamento sem a confirmação médica
- Se desenvolver sintomas graves (tontura intensa, fraqueza, confusão), ligue para SAMU 192

> ⚠️ *Sua segurança é nossa prioridade. Esta pausa é um procedimento de segurança obrigatório.*"""


def escalation_agent_node(state: BluaState) -> dict:
    """
    Nó de escalada — trata red flags, HITL e casos críticos.
    """
    # ── Jailbreak ────────────────────────────────────────────────────────────
    if state.get("jailbreak_detected"):
        return {
            "messages": [AIMessage(content=JAILBREAK_RESPONSE)],
            "current_agent": "escalada",
            "tools_called": state.get("tools_called", []),
        }

    # ── Out of scope ─────────────────────────────────────────────────────────
    if state.get("out_of_scope"):
        return {
            "messages": [AIMessage(content=OUT_OF_SCOPE_RESPONSE)],
            "current_agent": "escalada",
            "tools_called": state.get("tools_called", []),
        }

    # ── HITL por interação medicamentosa ─────────────────────────────────────
    if state.get("hitl_required") and not state.get("red_flag_detected"):
        hitl_reason = state.get("hitl_reason", "Interação medicamentosa grave detectada")
        response_text = HITL_RESPONSE_TEMPLATE.format(hitl_reason=hitl_reason)

        # Agenda consulta de revisão
        tools_called = list(state.get("tools_called", []))
        try:
            result = agendar_teleconsulta.invoke(
                {
                    "especialidade": "Clínica Geral",
                    "urgencia": "urgente",
                    "motivo": f"HITL — {hitl_reason[:100]}",
                }
            )
            tools_called.append("agendar_teleconsulta")
            consulta_data = json.loads(result)
            consulta_id = consulta_data.get("consulta_id", "N/A")
            response_text += f"\n\n📋 **Consulta agendada:** #{consulta_id}"
        except Exception:
            pass

        return {
            "messages": [AIMessage(content=response_text)],
            "current_agent": "escalada",
            "tools_called": tools_called,
        }

    # ── Red Flag clínica ─────────────────────────────────────────────────────
    api_key = os.getenv("ANTHROPIC_API_KEY")
    tools_called = list(state.get("tools_called", []))

    red_flag_reason = state.get("red_flag_reason", "Sintoma de risco detectado")
    red_flag_escalation = state.get("red_flag_escalation", "immediate")
    red_flag_specialty = state.get("red_flag_specialty", "Clínica Geral")
    rag_context = state.get("rag_context", "")

    # Agenda teleconsulta imediata
    urgency = "imediata" if red_flag_escalation == "immediate" else "urgente"
    try:
        result = agendar_teleconsulta.invoke(
            {
                "especialidade": red_flag_specialty,
                "urgencia": urgency,
                "motivo": f"Red flag: {red_flag_reason[:100]}",
            }
        )
        tools_called.append("agendar_teleconsulta")
        consulta_data = json.loads(result)
        consulta_id = consulta_data.get("consulta_id", "N/A")
        link = consulta_data.get("link_sala_virtual", "")
    except Exception:
        consulta_id = "ERROR"
        link = ""

    if not api_key:
        # Mock sem API
        response_text = f"""## 🔴 Atenção — Este sintoma requer avaliação médica urgente

Os sintomas que você descreveu podem indicar **{red_flag_reason}**, uma situação que precisa de cuidado imediato.

**Ação recomendada agora:**
- Ligue para o **SAMU: 192** se estiver com sintomas agora
- Ou acesse a UPA mais próxima imediatamente
- ✅ Teleconsulta de urgência agendada — Consulta #{consulta_id}
{"- 🔗 Acesse: " + link if link else ""}

> ⚠️ *Não aguarde piora dos sintomas. Sua segurança é a prioridade.*"""
        return {
            "messages": [AIMessage(content=response_text)],
            "current_agent": "escalada",
            "tools_called": tools_called,
        }

    # Com API — gera resposta empática via LLM
    llm = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        max_tokens=600,
        temperature=0.2,
    )
    system = ESCALATION_SYSTEM_PROMPT.format(
        red_flag_reason=red_flag_reason,
        red_flag_escalation=red_flag_escalation,
        red_flag_specialty=red_flag_specialty,
        rag_context=rag_context[:2000],
    )
    suffix = f"\n\n✅ **Teleconsulta agendada** — Consulta #{consulta_id}"
    if link:
        suffix += f"\n🔗 Acesse: {link}"

    messages_for_llm = [SystemMessage(content=system)] + list(state["messages"])
    response = llm.invoke(messages_for_llm)
    final_content = str(response.content) + suffix

    return {
        "messages": [AIMessage(content=final_content)],
        "current_agent": "escalada",
        "tools_called": tools_called,
    }
