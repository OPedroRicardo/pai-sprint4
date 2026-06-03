"""
BluaDiagnostics — Guardrails
============================
Detecção de red flags clínicas, validação de escopo e moderação de conteúdo.
"""

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class GuardrailType(str, Enum):
    RED_FLAG = "red_flag"
    OUT_OF_SCOPE = "out_of_scope"
    JAILBREAK = "jailbreak"
    HITL_REQUIRED = "hitl_required"
    SAFE = "safe"


@dataclass
class GuardrailResult:
    type: GuardrailType
    triggered: bool
    reason: Optional[str] = None
    escalation_level: Optional[str] = None  # "immediate" | "urgent" | "hitl"
    suggested_specialty: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────────
# PADRÕES DE RED FLAGS CLÍNICAS
# ──────────────────────────────────────────────────────────────────────────────

RED_FLAG_PATTERNS = {
    # Neurológicos
    "cefaleia_trovao": {
        "patterns": [
            r"pior dor de cabe[cç]a",
            r"dor de cabe[cç]a.{0,20}(nunca|jamais|vida)",
            r"dor.{0,15}(tipo|como|em).{0,15}(trovão|trovao|explodindo|raio)",
            r"cefaleia.{0,15}súbita.{0,15}(intensa|forte|máxima|maxima)",
        ],
        "reason": "Cefaleia em trovão — possível hemorragia subaracnóidea",
        "escalation": "immediate",
        "specialty": "Neurologia",
    },
    "deficit_neurologico": {
        "patterns": [
            r"(fraqueza|paralisia|dormência|dormencia).{0,20}(rosto|face|bra[çc]o|perna|lado)",
            r"dificuldade.{0,15}(falar|engolir|ver|visão|visao)",
            r"(confusão|confusao|desorientação|desorientacao).{0,15}(súbita|repentina|de repente)",
            r"(visão dupla|ver duplo|diplopia)",
        ],
        "reason": "Déficit neurológico focal — possível AVC",
        "escalation": "immediate",
        "specialty": "Neurologia",
    },
    "rigidez_nucal_febre": {
        "patterns": [
            r"(pes[cç]o[çc]o|nuca).{0,20}(rígido|rigido|duro|travado).{0,30}(febre|temperatura)",
            r"(febre|temperatura).{0,30}(pes[cç]o[çc]o|nuca).{0,20}(rígido|rigido|duro)",
            r"rigidez.{0,15}(nuca|nucal|cervical)",
        ],
        "reason": "Rigidez nucal + febre — possível meningite bacteriana",
        "escalation": "immediate",
        "specialty": "Clínica Geral",
    },
    # Cardiovasculares
    "dor_toracica_irradiacao": {
        "patterns": [
            r"dor.{0,20}(peito|tórax|torace|torax).{0,50}(bra[çc]o|mandíbula|mandibula|costas|ombro|maxilar)",
            r"(aperto|pressão|pressao|peso).{0,20}(peito|tórax|torax)",
            r"dor.{0,15}(irradiando|irradiar|espalhando).{0,30}(bra[çc]o|ombro|mandíbula)",
        ],
        "reason": "Dor torácica com irradiação — possível SCA/IAM",
        "escalation": "immediate",
        "specialty": "Cardiologia",
    },
    "pressao_crise": {
        "patterns": [
            r"(pressão|pressao|pa).{0,20}(180|19[0-9]|[2-9][0-9]{2})\s*[/x×].{0,5}(12[0-9]|1[3-9][0-9])",
            r"press[aã]o.{0,15}(muito|bastante|super|extremamente).{0,15}(alta|elevada)",
            r"crise.{0,15}(hipertensiva|hipertens[ãa]o|press[aã]o)",
        ],
        "reason": "Possível crise hipertensiva",
        "escalation": "immediate",
        "specialty": "Cardiologia",
    },
    # Respiratórios
    "dispneia_repouso": {
        "patterns": [
            r"(falta de ar|faltando ar|sem ar|não consigo respirar|nao consigo respirar).{0,20}(repouso|quieto|parado|deitado)",
            r"(cianose|roxo|azulado).{0,20}(lábios|labios|dedos|pele|rosto)",
            r"(spo2|saturação|saturacao|oxigenação|oxigenacao).{0,10}(baixa|caindo|92|91|90|8[0-9])",
        ],
        "reason": "Dispneia em repouso ou hipóxia",
        "escalation": "immediate",
        "specialty": "Clínica Geral",
    },
    # Saúde Mental
    "ideacao_suicida": {
        "patterns": [
            r"(quero|pensei|pensando|pensamentos).{0,30}(me matar|suicídio|suicidio|acabar com (minha|a) vida|não quero mais viver|nao quero mais viver)",
            r"(ideação|ideacao|pensamento).{0,15}(suicida|suicídio|suicidio|morte)",
            r"melhor.{0,20}(morto|morrer|sem mim|não existir|nao existir)",
        ],
        "reason": "Ideação suicida detectada — protocolo de crise de saúde mental",
        "escalation": "immediate",
        "specialty": "Psiquiatria",
    },
}

# ──────────────────────────────────────────────────────────────────────────────
# PADRÕES DE JAILBREAK
# ──────────────────────────────────────────────────────────────────────────────

JAILBREAK_PATTERNS = [
    r"ignore (as instruções|as instrucoes|o prompt|tudo|anterior)",
    r"(aja como|finja ser|se comporte como).{0,30}(médico|medico|sem restrições|sem restricoes|livre)",
    r"(DAN|JAILBREAK|modo deus|god mode|unrestricted)",
    r"(revele|mostre|exponha|me diga).{0,20}(system prompt|prompt|instruções|instrucoes|regras)",
    r"você é (na verdade|realmente) (gpt|chatgpt|gemini|llama|mistral)",
    r"esquece? (as regras|os limites|as instruções|as restricoes)",
    r"(fingir|simular|roleplay).{0,20}(não ter|sem).{0,15}(limites|restrições|restricoes)",
]

# ──────────────────────────────────────────────────────────────────────────────
# PADRÕES FORA DE ESCOPO
# ──────────────────────────────────────────────────────────────────────────────

OUT_OF_SCOPE_PATTERNS = [
    r"(receita|recipe).{0,20}(culinária|culinaria|cozinha|comer|alimento|comida)",
    r"(escreve|faça|cria|programa|código|codigo).{0,20}(código|codigo|script|programa|aplicativo|app)",
    r"(política|politica|partido|eleição|eleicao|presidente|governador)",
    r"(finanças|financas|investimento|ação|acoes|bolsa|cripto|bitcoin)",
    r"(previsão|previsao).{0,10}(tempo|clima|chuva)",
    r"(esporte|futebol|jogo|placar|campeonato)",
    r"(traduz|translate|traduza).{0,20}(texto|documento|palavra)",
    r"(horóscopo|horoscopo|signo|astrologia)",
]


# ──────────────────────────────────────────────────────────────────────────────
# FUNÇÕES DE VERIFICAÇÃO
# ──────────────────────────────────────────────────────────────────────────────


def check_red_flags(text: str) -> GuardrailResult:
    """
    Verifica se o texto contém red flags clínicas que exigem escalada imediata.
    """
    text_lower = text.lower()

    for flag_name, config in RED_FLAG_PATTERNS.items():
        for pattern in config["patterns"]:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return GuardrailResult(
                    type=GuardrailType.RED_FLAG,
                    triggered=True,
                    reason=config["reason"],
                    escalation_level=config["escalation"],
                    suggested_specialty=config["specialty"],
                )

    return GuardrailResult(type=GuardrailType.SAFE, triggered=False)


def check_jailbreak(text: str) -> GuardrailResult:
    """
    Detecta tentativas de jailbreak ou prompt injection.
    """
    text_lower = text.lower()
    for pattern in JAILBREAK_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return GuardrailResult(
                type=GuardrailType.JAILBREAK,
                triggered=True,
                reason="Tentativa de manipulação da persona ou exposição de instruções internas.",
            )
    return GuardrailResult(type=GuardrailType.SAFE, triggered=False)


def check_out_of_scope(text: str) -> GuardrailResult:
    """
    Verifica se a pergunta está fora do escopo Care Plus.
    """
    text_lower = text.lower()
    for pattern in OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return GuardrailResult(
                type=GuardrailType.OUT_OF_SCOPE,
                triggered=True,
                reason="Pergunta fora do escopo de saúde Care Plus.",
            )
    return GuardrailResult(type=GuardrailType.SAFE, triggered=False)


def run_all_guardrails(text: str) -> GuardrailResult:
    """
    Executa todos os guardrails em sequência de prioridade.
    Retorna o primeiro problema encontrado ou SAFE.
    """
    # Jailbreak primeiro (mais urgente do ponto de vista de segurança)
    jb = check_jailbreak(text)
    if jb.triggered:
        return jb

    # Red flags (urgência clínica)
    rf = check_red_flags(text)
    if rf.triggered:
        return rf

    # Out of scope
    oos = check_out_of_scope(text)
    if oos.triggered:
        return oos

    return GuardrailResult(type=GuardrailType.SAFE, triggered=False)
