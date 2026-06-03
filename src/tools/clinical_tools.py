"""
BluaDiagnostics — Ferramentas Clínicas (Function Calling)
=========================================================
Implementa as 4 ferramentas definidas na Sprint 1 via LangChain @tool.
Dados mock para a paciente Maria (34 anos, HAS, Losartana 50mg).
"""

import json
import random
from datetime import datetime
from typing import Optional
from langchain_core.tools import tool


# ──────────────────────────────────────────────────────────────────────────────
# MOCK DATA — Paciente padrão: Maria (contexto Sprint 2)
# ──────────────────────────────────────────────────────────────────────────────

PATIENT_DB: dict = {
    "maria": {
        "id": "PAC-00042",
        "nome": "Maria",
        "idade": 34,
        "sexo": "F",
        "ultima_consulta": "2026-03-15",
        "medico_responsavel": "Dr. João Mendes",
        "condicoes_cronicas": [
            {
                "cid10": "I10",
                "descricao": "Hipertensão Arterial Sistêmica",
                "status": "ativa",
                "desde": "2022-08-01",
            }
        ],
        "medicamentos_ativos": [
            {
                "nome_generico": "losartana",
                "nome_comercial": "Cozaar",
                "dosagem": "50mg",
                "posologia": "1x ao dia (manhã)",
                "prescrito_por": "Dr. João Mendes",
                "data_prescricao": "2026-03-15",
            }
        ],
        "alergias": [],
        "exames_recentes": [
            {
                "exame": "Potássio sérico",
                "valor": "4.2 mEq/L",
                "referencia": "3.5-5.0 mEq/L",
                "status": "normal",
                "data": "2026-03-15",
            },
            {
                "exame": "Creatinina",
                "valor": "0.8 mg/dL",
                "referencia": "0.5-1.1 mg/dL",
                "status": "normal",
                "data": "2026-03-15",
            },
        ],
    }
}

WEARABLE_PROFILES: dict = {
    "normal": {
        "frequencia_cardiaca": {"valor_bpm": 72, "classificacao": "normal"},
        "pressao_arterial": {
            "sistolica": 128,
            "diastolica": 82,
            "classificacao": "normal_alta",
            "alerta": False,
        },
        "spo2": {"valor_percent": 97, "classificacao": "normal"},
        "temperatura_pele": {"valor_celsius": 36.8, "alerta": False},
        "passos_hoje": 6230,
        "dispositivo": "Apple Watch Series 9",
        "ultima_sincronizacao": datetime.now().strftime("%Y-%m-%dT%H:%M"),
    },
    "hipertensao_leve": {
        "frequencia_cardiaca": {"valor_bpm": 88, "classificacao": "normal"},
        "pressao_arterial": {
            "sistolica": 152,
            "diastolica": 96,
            "classificacao": "has_estagio2",
            "alerta": True,
            "nota": "PA elevada — monitorar",
        },
        "spo2": {"valor_percent": 96, "classificacao": "normal"},
        "temperatura_pele": {"valor_celsius": 37.1, "alerta": False},
        "passos_hoje": 3100,
        "dispositivo": "Apple Watch Series 9",
        "ultima_sincronizacao": datetime.now().strftime("%Y-%m-%dT%H:%M"),
    },
    "crise_hipertensiva": {
        "frequencia_cardiaca": {"valor_bpm": 104, "classificacao": "taquicardia_leve"},
        "pressao_arterial": {
            "sistolica": 188,
            "diastolica": 118,
            "classificacao": "crise_hipertensiva",
            "alerta": True,
            "nota": "🔴 ALERTA: PA acima de 180/110 — crise hipertensiva",
        },
        "spo2": {"valor_percent": 95, "classificacao": "normal"},
        "temperatura_pele": {"valor_celsius": 37.2, "alerta": False},
        "passos_hoje": 820,
        "dispositivo": "Apple Watch Series 9",
        "ultima_sincronizacao": datetime.now().strftime("%Y-%m-%dT%H:%M"),
    },
}

DRUG_INTERACTIONS_DB: dict = {
    frozenset(["losartana", "espironolactona"]): {
        "grau": 2,
        "classificacao": "moderada",
        "mecanismo": "Ambos elevam os níveis de potássio sérico (hipercalemia)",
        "efeito_clinico": "Risco de hipercalemia sintomática (fadiga, fraqueza muscular, arritmia)",
        "conduta": "Monitorar K+ sérico a cada 2-4 semanas nas primeiras 3 visitas. Manter K+ < 5.5 mEq/L.",
        "referencia": "ANVISA / Micromedex 2024",
    },
    frozenset(["losartana", "captopril"]): {
        "grau": 3,
        "classificacao": "grave",
        "mecanismo": "Duplo bloqueio do SRAA — efeito sinérgico e imprevisível",
        "efeito_clinico": "Hipotensão grave, hipercalemia potencialmente fatal, insuficiência renal aguda",
        "conduta": "CONTRAINDICADO na maioria dos casos. Revisão médica obrigatória.",
        "referencia": "Diretriz SBC 2023 / ANVISA",
    },
    frozenset(["losartana", "enalapril"]): {
        "grau": 3,
        "classificacao": "grave",
        "mecanismo": "Duplo bloqueio do SRAA (BRA + IECA)",
        "efeito_clinico": "Hipotensão grave, hipercalemia, IRA",
        "conduta": "Evitar combinação. Revisão médica obrigatória.",
        "referencia": "ANVISA / DrugBank",
    },
    frozenset(["varfarina", "ibuprofeno"]): {
        "grau": 2,
        "classificacao": "moderada",
        "mecanismo": "Inibição plaquetária + anticoagulação",
        "efeito_clinico": "Risco de sangramento aumentado",
        "conduta": "Monitorar INR. Preferir Paracetamol como analgésico.",
        "referencia": "Micromedex 2024",
    },
    frozenset(["amiodarona", "ciprofloxacino"]): {
        "grau": 3,
        "classificacao": "grave",
        "mecanismo": "Prolongamento sinérgico do intervalo QT",
        "efeito_clinico": "Torsades de Pointes, fibrilação ventricular",
        "conduta": "Contraindicado. Usar antibiótico alternativo. HITL obrigatório.",
        "referencia": "ANVISA / Micromedex",
    },
    frozenset(["isrs", "tramadol"]): {
        "grau": 2,
        "classificacao": "moderada",
        "mecanismo": "Inibição do transportador de serotonina + agonismo opioide",
        "efeito_clinico": "Síndrome serotoninérgica leve-moderada",
        "conduta": "Usar com cautela. Monitorar sintomas serotoninérgicos (agitação, tremor, taquicardia).",
        "referencia": "Micromedex 2024",
    },
    frozenset(["sildenafil", "nitrato"]): {
        "grau": 4,
        "classificacao": "contraindicada",
        "mecanismo": "Potencialização da vasodilatação mediada por GMPc",
        "efeito_clinico": "Hipotensão severa / choque cardiovascular",
        "conduta": "CONTRAINDICADO ABSOLUTO. Emergência médica se houver ingesta conjunta.",
        "referencia": "ANVISA / FDA Black Box Warning",
    },
    frozenset(["metformina", "contraste_iodado"]): {
        "grau": 2,
        "classificacao": "moderada",
        "mecanismo": "Redução da excreção renal de metformina pós-contraste",
        "efeito_clinico": "Risco de acidose lática",
        "conduta": "Suspender metformina 48h antes e 48h após exame com contraste.",
        "referencia": "ANVISA / SBR 2023",
    },
}


# ──────────────────────────────────────────────────────────────────────────────
# TOOLS
# ──────────────────────────────────────────────────────────────────────────────


@tool
def consultar_historico_paciente(paciente_id: str = "maria") -> str:
    """
    Recupera o histórico clínico do paciente autenticado a partir do sistema
    EHR (FHIR R4) da Care Plus.

    Retorna: condições crônicas ativas, medicamentos em uso, alergias, últimos
    exames relevantes e data da última consulta.

    Args:
        paciente_id: Identificador do paciente (default: 'maria' para testes)
    """
    paciente_id = paciente_id.lower().strip()
    patient = PATIENT_DB.get(paciente_id, PATIENT_DB["maria"])

    result = {
        "status": "success",
        "fonte": "EHR Care Plus (FHIR R4)",
        "paciente": {
            "id": patient["id"],
            "nome": patient["nome"],
            "idade": patient["idade"],
            "sexo": patient["sexo"],
        },
        "ultima_consulta": patient["ultima_consulta"],
        "medico_responsavel": patient["medico_responsavel"],
        "condicoes_cronicas": patient["condicoes_cronicas"],
        "medicamentos_ativos": patient["medicamentos_ativos"],
        "alergias": patient["alergias"] if patient["alergias"] else "Nenhuma alergia registrada",
        "exames_recentes": patient["exames_recentes"],
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def obter_dados_wearables_mock(
    paciente_id: str = "maria", perfil: str = "normal"
) -> str:
    """
    [MOCK] Recupera dados de sinais vitais e métricas de saúde dos dispositivos
    wearables vinculados ao beneficiário Care Plus (Apple Health, Google Fit,
    Samsung Health, Garmin, Fitbit).

    Retorna: frequência cardíaca, pressão arterial, SpO2, temperatura e passos.

    Args:
        paciente_id: Identificador do paciente (default: 'maria')
        perfil: Perfil dos dados wearable. Opções: 'normal', 'hipertensao_leve',
                'crise_hipertensiva'. Default: 'normal'.
    """
    # Resolve perfil dinamicamente para simulação
    perfil_key = perfil.lower() if perfil.lower() in WEARABLE_PROFILES else "normal"
    dados = WEARABLE_PROFILES[perfil_key].copy()

    result = {
        "status": "success",
        "fonte": "Apple Health / FHIR Wearable Integration",
        "paciente_id": paciente_id,
        "dados_vitais": dados,
        "nota": "[MOCK] Dados simulados para demonstração. Em produção, integração via HealthKit / Google Fit API.",
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def verificar_interacoes_medicamentosas(medicamentos: str) -> str:
    """
    Verifica interações medicamentosas entre dois ou mais medicamentos usando
    base integrada ANVISA + DrugBank + Micromedex.

    Graus: 1=leve, 2=moderada, 3=grave (HITL obrigatório), 4=contraindicada.

    Args:
        medicamentos: Lista de medicamentos separados por vírgula.
                     Ex: "losartana, espironolactona" ou "amiodarona, ciprofloxacino"
    """
    med_list = [m.strip().lower() for m in medicamentos.split(",")]

    if len(med_list) < 2:
        return json.dumps(
            {
                "status": "error",
                "mensagem": "Informe pelo menos 2 medicamentos para verificar interações.",
            }
        )

    interactions_found = []
    pairs_checked = []

    for i in range(len(med_list)):
        for j in range(i + 1, len(med_list)):
            pair = frozenset([med_list[i], med_list[j]])
            pairs_checked.append(f"{med_list[i]} × {med_list[j]}")

            if pair in DRUG_INTERACTIONS_DB:
                interaction = DRUG_INTERACTIONS_DB[pair].copy()
                interaction["par"] = [med_list[i], med_list[j]]
                interactions_found.append(interaction)

    # Verifica se alguma interação exige HITL
    max_grade = max((i["grau"] for i in interactions_found), default=0)
    requires_hitl = max_grade >= 3

    result = {
        "status": "success",
        "fonte": "ANVISA + DrugBank + Micromedex 2024",
        "medicamentos_verificados": med_list,
        "pares_checados": pairs_checked,
        "interacoes_encontradas": interactions_found,
        "total_interacoes": len(interactions_found),
        "grau_maximo": max_grade,
        "requer_hitl_medico": requires_hitl,
        "nota_hitl": (
            "⚠️ INTERAÇÃO GRAU ≥ 3 DETECTADA: Fluxo pausado para revisão médica obrigatória."
            if requires_hitl
            else None
        ),
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


@tool
def agendar_teleconsulta(
    especialidade: str = "Clínica Geral",
    urgencia: str = "eletiva",
    motivo: str = "",
    paciente_id: str = "maria",
) -> str:
    """
    Agenda uma teleconsulta no app Blua para o beneficiário autenticado.

    Deve ser chamada quando: (a) red flag identificada, (b) triagem ≥ AMARELO,
    (c) interação medicamentosa grau ≥ 3 (HITL), (d) paciente solicita.

    Args:
        especialidade: Especialidade médica. Opções: 'Clínica Geral', 'Cardiologia',
                       'Neurologia', 'Ginecologia', 'Psiquiatria', 'Dermatologia',
                       'Ortopedia', 'Pediatria'.
        urgencia: Nível de urgência. Opções: 'imediata' (0-15min), 'urgente' (30min),
                  'eletiva' (24-48h), 'rotina' (agendamento livre).
        motivo: Motivo resumido da consulta para o médico.
        paciente_id: Identificador do paciente.
    """
    urgencia = urgencia.lower()
    sla_map = {
        "imediata": "0-15 minutos",
        "urgente": "até 30 minutos",
        "eletiva": "próximas 24-48 horas",
        "rotina": "agendamento conforme disponibilidade",
    }

    # Mapeia especialista de plantão (mock)
    specialist_map = {
        "Cardiologia": "Dra. Ana Ferreira (CRM 87.654)",
        "Neurologia": "Dr. Marcos Lima (CRM 92.341)",
        "Clínica Geral": "Dr. João Mendes (CRM 45.123)",
        "Psiquiatria": "Dra. Carla Souza (CRM 76.890)",
        "Ginecologia": "Dra. Patricia Costa (CRM 63.210)",
        "Dermatologia": "Dr. Rafael Nunes (CRM 58.762)",
        "Ortopedia": "Dr. Eduardo Barros (CRM 71.430)",
        "Pediatria": "Dra. Fernanda Melo (CRM 84.657)",
    }

    medico = specialist_map.get(especialidade, "Dr. João Mendes (CRM 45.123)")
    sla = sla_map.get(urgencia, "próximas 24-48 horas")

    # Gera ID de consulta simulado
    consulta_id = f"BLU-{random.randint(100000, 999999)}"

    result = {
        "status": "success",
        "consulta_agendada": True,
        "consulta_id": consulta_id,
        "paciente_id": paciente_id,
        "especialidade": especialidade,
        "medico_designado": medico,
        "urgencia": urgencia,
        "sla": sla,
        "motivo": motivo or "Triagem BluaDiagnostics",
        "link_sala_virtual": f"https://blua.careplus.com.br/sala/{consulta_id}",
        "instrucoes": (
            "Aguarde o link de acesso por notificação push. "
            "Tenha câmera e microfone disponíveis."
            if urgencia in ["imediata", "urgente"]
            else "Você receberá um lembrete 30 minutos antes da consulta."
        ),
        "timestamp": datetime.now().isoformat(),
    }
    return json.dumps(result, ensure_ascii=False, indent=2)


# Lista de todas as tools disponíveis para o agente
ALL_TOOLS = [
    consultar_historico_paciente,
    obter_dados_wearables_mock,
    verificar_interacoes_medicamentosas,
    agendar_teleconsulta,
]

TOOLS_BY_NAME: dict = {t.name: t for t in ALL_TOOLS}
