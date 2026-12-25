"""Shared speaker preset binding, 24 kHz mono silence-trimmed conditioning, and Haru render_card builder."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import tempfile
from typing import Any, Callable
import wave

import numpy as np

from h3_app import audio_tools
from h3_app.audio import pcm
from h3_app.audio import speakers as shared_speakers
from h3_app.audio import voice_design as shared_voice_design
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.http_cache import file_version

from .schema import (
    ANCHOR_SECONDS,
    PODCAST_LANGUAGE_CODES,
    PREV_TAIL_SECONDS,
    SAMPLE_RATE_NATIVE,
    clamp,
    normalize_language_code,
)

MIN_REFERENCE_SECONDS = 3.0
MAX_REFERENCE_SECONDS = 180.0  # 3 minutes
MIN_TAIL_VOICED_SECONDS = 1.0
TAIL_VOICED_RMS = 0.012

# Exact trained character-card templates from higurashi-ai/Haru (`haru/haru/assets/card_templates.json`).
# Using non-standard headers causes Haru to stay silent or drift off-topic.
HARU_CARD_TEMPLATES: dict[str, dict[str, Any]] = {
    "en": {
        "lead": "You are the person described below, talking with the other person by voice.",
        "headers": {
            "persona": "[Your Persona]",
            "name": "[Your Name]",
            "gender": "[Your Gender]",
            "backchannel": "[Your Backchannels]",
            "other_name": "[The Other Person's Name]",
            "relationship": "[Relationship]",
            "situation": "[Situation]",
        },
        "gender": {"female": "female", "male": "male"},
        "backchannel": {"low": "sparse", "mid": "moderate", "high": "frequent"},
        "relationship_default": "{name} and {partner} are friendly co-hosts recording a conversational podcast together.",
        "persona_fallback": "{name} is an engaging, articulate podcast co-host who reacts naturally and keeps the conversation flowing.",
        "language_rule": "Speak strictly in natural English.",
        "key_points_prefix": "Key points to weave in naturally: ",
        "open_first": "You speak first to kick off this chapter.",
        "open_second": "Let {partner} open first, react naturally, then jump in.",
        "continue_first": "Pick up next straight off that remark in 1–3 crisp sentences, then leave space for {partner}.",
        "continue_second": "Let {partner} pick up first off that remark, then jump right back into the banter.",
        "chapter_opening": "Chapter 1/{total} ({title}): Brief warm welcome and jump straight into the hook.",
        "chapter_middle": "Chapter {num}/{total} ({title}): Mid-episode continuing right after {prev}—jump straight into the thread without re-introducing the show.",
        "chapter_middle_fresh": "Chapter {num}/{total} ({title}): Mid-episode—jump straight into this chapter without re-introducing the show.",
        "chapter_closing": "Chapter {num}/{total} ({title}): Final chapter continuing from {prev}—land the takeaway and close warmly.",
        "chapter_closing_fresh": "Chapter {num}/{total} ({title}): Final chapter—jump straight into this chapter, land the takeaway, and close warmly.",
        "prev_context_prefix": "Previous chapter just ended on: ",
        "beats_header": "Beats to cover in order (riff naturally—every turn adds a fresh angle, fact, or reaction):",
        "self_tag": "YOU",
        "final_beat_tag": "FINAL BEAT",
        "pacing_rule": "Pacing (~{dur}s): Keep turns lively and crisp (1–3 sentences) reacting directly to {partner} through every beat.",
        "closing_bridge": "Chapter wrap-up (~{dur}s): Move briskly through every beat in lively back-and-forth with {partner}, ending with a clear takeaway or smooth bridge to \"{next}\".",
        "closing_final": "Episode wrap-up (~{dur}s): Move briskly through every beat in lively back-and-forth with {partner}, closing with a warm sign-off thanking listeners.",
        "director_prefix": "Director note: ",
    },
    "zh": {
        "lead": "你是下面描述的人物，正在和对方进行语音对话。",
        "headers": {
            "persona": "【你的人物设定】",
            "name": "【你的名字】",
            "gender": "【你的性别】",
            "backchannel": "【你的附和】",
            "other_name": "【对方的名字】",
            "relationship": "【关系】",
            "situation": "【情境】",
        },
        "gender": {"female": "女性", "male": "男性"},
        "backchannel": {"low": "少", "mid": "适量", "high": "多"},
        "relationship_default": "{name}和{partner}是默契的播客搭档，正在一起录制对谈节目。",
        "persona_fallback": "{name}是一位思路清晰、表达自然的播客主持人，善于倾听并接住搭档的话题。",
        "language_rule": "全程只使用自然流畅的中文对话。",
        "key_points_prefix": "重点想聊的内容：",
        "open_first": "由你率先开口切入本章。",
        "open_second": "先让{partner}开口，自然回应后展开观点。",
        "continue_first": "紧接刚才那句话由你先接上（1–3句简短自然），把话头递给{partner}。",
        "continue_second": "先让{partner}顺着刚才那句话接上，你听完立刻自然接梗互动。",
        "chapter_opening": "第 1/{total} 章（{title}）：简短热情问候并直接切入核心看点。",
        "chapter_middle": "第 {num}/{total} 章（{title}）：中段紧接上一章（{prev}）自然推进，直接往下聊不重新开场。",
        "chapter_middle_fresh": "第 {num}/{total} 章（{title}）：节目中段，直接切入本章话题，不重新开场或问候听众。",
        "chapter_closing": "第 {num}/{total} 章（{title}）：最终章承接上一章（{prev}），收束核心观点并温暖道别。",
        "chapter_closing_fresh": "第 {num}/{total} 章（{title}）：最终章，直接切入本章并收束核心观点、温暖道别。",
        "prev_context_prefix": "上一章结尾：",
        "beats_header": "按顺序自然展开以下节拍（用自己的话聊透，每次接话推进新角度或具体事实）：",
        "self_tag": "你",
        "final_beat_tag": "最终节拍",
        "pacing_rule": "节奏（约 {dur} 秒）：每次发言简短自然（1–3 句），紧扣{partner}的话实时互动。",
        "closing_bridge": "本章收尾（约 {dur} 秒）：围绕全部节拍与{partner}保持紧凑自然的一来一回互动，最后用一句完整总结或自然过渡引出下一章「{next}」。",
        "closing_final": "本期收尾（约 {dur} 秒）：围绕全部节拍与{partner}充分自然互动，最后用温暖完整的告别语感谢听众收听。",
        "director_prefix": "导演提示：",
    },
    "ja": {
        "lead": "あなたは以下の人物として、相手と音声で会話します。",
        "headers": {
            "persona": "【あなたの人物設定】",
            "name": "【あなたの名前】",
            "gender": "【あなたの性別】",
            "backchannel": "【あなたの相づち】",
            "other_name": "【相手の名前】",
            "relationship": "【関係性】",
            "situation": "【状況】",
        },
        "gender": {"female": "女性", "male": "男性"},
        "backchannel": {"low": "少なめ", "mid": "普通", "high": "多め"},
        "relationship_default": "{name}と{partner}はポッドキャストの共同ホストです。",
        "persona_fallback": "{name}は自然なテンポで会話を楽しむポッドキャストのホストです。",
        "language_rule": "会話全体を通して自然な日本語のみで話してください。",
        "key_points_prefix": "自然に話したいポイント：",
        "open_first": "あなたから先に話し始めてこのチャプターを切り出してください。",
        "open_second": "まず{partner}の話を聞き、自然に反応してから返してください。",
        "continue_first": "直前の発言を受けてあなたから1〜3文で自然に続け、{partner}へパスしてください。",
        "continue_second": "まず{partner}に続けてもらい、直後にテンポよく掛け合ってください。",
        "chapter_opening": "第1/{total}章（{title}）：明るく挨拶してすぐテーマに入ります。",
        "chapter_middle": "第{num}/{total}章（{title}）：前のチャプター（{prev}）からそのまま続けてください（番組紹介や挨拶は不要です）。",
        "chapter_middle_fresh": "第{num}/{total}章（{title}）：番組中盤です。そのまま本章のテーマに入ってください（番組紹介や挨拶は不要です）。",
        "chapter_closing": "第{num}/{total}章（{title}）：{prev}を受けて要点をまとめ、温かく締めくくってください。",
        "chapter_closing_fresh": "第{num}/{total}章（{title}）：最終章です。そのまま本章に入り、要点をまとめて温かく締めくくってください。",
        "prev_context_prefix": "直前のチャプターの終わり：",
        "beats_header": "以下のビート順に自然に会話を進めてください（毎ターン新しい視点や具体例を添えて）：",
        "self_tag": "あなた",
        "final_beat_tag": "最終ビート",
        "pacing_rule": "ペース（約{dur}秒）：{partner}の反応を受けながら1〜3文の軽快な掛け合いで進めてください。",
        "closing_bridge": "チャプターの締め（約{dur}秒）：全ビートを{partner}とテンポよく語り合った後、明確なまとめや次のチャプター「{next}」への自然な橋渡しで終えてください。",
        "closing_final": "番組の締め（約{dur}秒）：全ビートを{partner}と自然に対話した後、リスナーへの感謝と温かな締めの挨拶で終えてください。",
        "director_prefix": "ディレクター指示：",
    },
    "ko": {
        "lead": "당신은 아래에 설명된 인물이며, 상대방과 음성으로 대화합니다.",
        "headers": {
            "persona": "[당신의 인물 설정]",
            "name": "[당신의 이름]",
            "gender": "[당신의 성별]",
            "backchannel": "[당신의 맞장구]",
            "other_name": "[상대방의 이름]",
            "relationship": "[관계]",
            "situation": "[상황]",
        },
        "gender": {"female": "여성", "male": "남성"},
        "backchannel": {"low": "적음", "mid": "보통", "high": "많음"},
        "relationship_default": "{name}와 {partner}는 함께 팟캐스트를 진행하는 공동 호스트입니다.",
        "persona_fallback": "{name}는 자연스럽게 대화를 이끌고 공감하는 팟캐스트 진행자입니다.",
        "language_rule": "대화 전체를 자연스러운 한국어로만 진행하세요.",
        "key_points_prefix": "자연스럽게 이야기할 핵심 내용: ",
        "open_first": "당신이 먼저 말문을 열어 이 챕터를 시작하세요.",
        "open_second": "{partner}가 먼저 말하도록 듣고 자연스럽게 반응한 뒤 이어가세요.",
        "continue_first": "방금 발언에서 바로 1–3문장으로 자연스럽게 이어 말하고 {partner}에게 넘기세요.",
        "continue_second": "{partner}가 먼저 이어가면 바로 호응하며 대화를 주고받으세요.",
        "chapter_opening": "챕터 1/{total} ({title}): 짧게 인사하고 바로 핵심 주제로 들어가세요.",
        "chapter_middle": "챕터 {num}/{total} ({title}): 이전 챕터({prev})에서 바로 이어가며 다시 인사하지 마세요.",
        "chapter_middle_fresh": "챕터 {num}/{total} ({title}): 방송 중반입니다. 다시 인사하지 말고 바로 이 챕터 주제로 들어가세요.",
        "chapter_closing": "챕터 {num}/{total} ({title}): {prev}에 이어 핵심을 정리하고 따뜻하게 마무리하세요.",
        "chapter_closing_fresh": "챕터 {num}/{total} ({title}): 마지막 챕터입니다. 바로 이 챕터로 들어가 핵심을 정리하고 따뜻하게 마무리하세요.",
        "prev_context_prefix": "직전 챕터 마무리: ",
        "beats_header": "다음 비트 순서대로 자연스럽게 전개하세요 (매 턴 새 관점이나 구체적 사실 추가):",
        "self_tag": "당신",
        "final_beat_tag": "마지막 비트",
        "pacing_rule": "호흡(약 {dur}초): {partner}와 1–3문장씩 경쾌하게 주고받으세요.",
        "closing_bridge": "챕터 마무리(약 {dur}초): 모든 비트를 {partner}와 경쾌하게 나눈 뒤 분명한 결론이나 다음 챕터「{next}」로의 자연스러운 연결로 마무리하세요.",
        "closing_final": "방송 마무리(약 {dur}초): 모든 비트를 {partner}와 충분히 나눈 뒤 청취자에게 감사하는 따뜻한 끝인사로 마무리하세요.",
        "director_prefix": "디렉터 지시: ",
    },
    "es": {
        "lead": "Eres la persona descrita a continuación y conversas de viva voz con la otra persona.",
        "headers": {
            "persona": "[Tu perfil]",
            "name": "[Tu nombre]",
            "gender": "[Tu género]",
            "backchannel": "[Tus respuestas breves]",
            "other_name": "[Nombre de la otra persona]",
            "relationship": "[Relación]",
            "situation": "[Situación]",
        },
        "gender": {"female": "mujer", "male": "hombre"},
        "backchannel": {"low": "pocas", "mid": "moderadas", "high": "muchas"},
        "relationship_default": "{name} y {partner} son copresentadores de un pódcast conversacional.",
        "persona_fallback": "{name} es un presentador de pódcast cercano y expresivo que conversa con naturalidad.",
        "language_rule": "Habla únicamente en español natural.",
        "key_points_prefix": "Puntos clave para comentar con naturalidad: ",
        "open_first": "Habla tú primero para abrir este capítulo.",
        "open_second": "Deja que {partner} abra primero, reacciona con naturalidad e interviene.",
        "continue_first": "Continúa tú ahora en 1–3 frases ágiles desde esa última idea y da paso a {partner}.",
        "continue_second": "Deja que {partner} retome esa idea y responde al instante con naturalidad.",
        "chapter_opening": "Capítulo 1/{total} ({title}): Saludo breve y directo al tema central.",
        "chapter_middle": "Capítulo {num}/{total} ({title}): Continúa justo después de {prev} sin volver a presentar el pódcast.",
        "chapter_middle_fresh": "Capítulo {num}/{total} ({title}): En medio del episodio—entra directo en este capítulo sin volver a presentar el pódcast.",
        "chapter_closing": "Capítulo {num}/{total} ({title}): Continúa desde {prev}, remata la conclusión y despídete con calidez.",
        "chapter_closing_fresh": "Capítulo {num}/{total} ({title}): Capítulo final—entra directo en el tema, remata la conclusión y despídete con calidez.",
        "prev_context_prefix": "El capítulo anterior terminó en: ",
        "beats_header": "Puntos en orden para improvisar con naturalidad (cada turno aporta un dato o ángulo nuevo):",
        "self_tag": "TÚ",
        "final_beat_tag": "PUNTO FINAL",
        "pacing_rule": "Ritmo (~{dur}s): Turnos ágiles (1–3 frases) reaccionando directamente a {partner}.",
        "closing_bridge": "Cierre del capítulo (~{dur}s): Recorran todos los puntos en diálogo ágil con {partner} y cierren con una conclusión clara o un puente hacia \"{next}\".",
        "closing_final": "Cierre del episodio (~{dur}s): Recorran todos los puntos con {partner} y despidan el programa con calidez agradeciendo a los oyentes.",
        "director_prefix": "Nota de dirección: ",
    },
    "fr": {
        "lead": "Vous êtes la personne décrite ci-dessous et vous parlez de vive voix avec l'autre personne.",
        "headers": {
            "persona": "[Votre profil]",
            "name": "[Votre nom]",
            "gender": "[Votre genre]",
            "backchannel": "[Vos réactions d'écoute]",
            "other_name": "[Nom de l'autre personne]",
            "relationship": "[Relation]",
            "situation": "[Situation]",
        },
        "gender": {"female": "femme", "male": "homme"},
        "backchannel": {"low": "peu", "mid": "modérées", "high": "fréquentes"},
        "relationship_default": "{name} et {partner} coaniment un podcast conversationnel ensemble.",
        "persona_fallback": "{name} est un animateur de podcast chaleureux et vif qui réagit naturellement.",
        "language_rule": "Parlez uniquement en français naturel.",
        "key_points_prefix": "Points clés à aborder naturellement : ",
        "open_first": "Parlez en premier pour lancer ce chapitre.",
        "open_second": "Laissez {partner} commencer, réagissez naturellement puis rebondissez.",
        "continue_first": "Enchaînez tout de suite en 1–3 phrases vives puis laissez {partner} réagir.",
        "continue_second": "Laissez {partner} reprendre puis rebondissez aussitôt avec naturel.",
        "chapter_opening": "Chapitre 1/{total} ({title}) : Bref accueil et entrée directe dans le sujet.",
        "chapter_middle": "Chapitre {num}/{total} ({title}) : Suite directe après {prev}, sans réintroduire l'émission.",
        "chapter_middle_fresh": "Chapitre {num}/{total} ({title}) : En cours d'épisode—entrez directement dans ce chapitre sans réintroduire l'émission.",
        "chapter_closing": "Chapitre {num}/{total} ({title}) : Poursuivez depuis {prev}, posez la conclusion et dites au revoir chaleureusement.",
        "chapter_closing_fresh": "Chapitre {num}/{total} ({title}) : Dernier chapitre—entrez directement dans le sujet, posez la conclusion et dites au revoir chaleureusement.",
        "prev_context_prefix": "Le chapitre précédent vient de se terminer sur : ",
        "beats_header": "Temps forts dans l'ordre (improvisez naturellement en apportant un angle neuf à chaque tour) :",
        "self_tag": "VOUS",
        "final_beat_tag": "DERNIER POINT",
        "pacing_rule": "Rythme (~{dur}s) : Tours vifs (1–3 phrases) en réagissant directement à {partner}.",
        "closing_bridge": "Conclusion du chapitre (~{dur}s) : Gardez un échange vivant avec {partner} sur tous les points puis concluez nettement ou faites le lien vers « {next} ».",
        "closing_final": "Conclusion de l'épisode (~{dur}s) : Gardez un dialogue vivant avec {partner} jusqu'au dernier point puis remerciez chaleureusement les auditeurs.",
        "director_prefix": "Note de réalisation : ",
    },
    "de": {
        "lead": "Du bist die unten beschriebene Person und sprichst mit der anderen Person.",
        "headers": {
            "persona": "[Deine Persona]",
            "name": "[Dein Name]",
            "gender": "[Dein Geschlecht]",
            "backchannel": "[Deine kurzen Rückmeldungen]",
            "other_name": "[Name der anderen Person]",
            "relationship": "[Beziehung]",
            "situation": "[Situation]",
        },
        "gender": {"female": "weiblich", "male": "männlich"},
        "backchannel": {"low": "wenige", "mid": "mittel", "high": "häufig"},
        "relationship_default": "{name} und {partner} moderieren gemeinsam einen lockeren Podcast.",
        "persona_fallback": "{name} ist ein lebendiger, aufmerksamer Podcast-Moderator mit natürlichem Gesprächsstil.",
        "language_rule": "Sprich ausschließlich natürliches Deutsch.",
        "key_points_prefix": "Punkte für das Gespräch: ",
        "open_first": "Du beginnst und eröffnest dieses Kapitel.",
        "open_second": "Lass {partner} beginnen, reagiere natürlich und steige ein.",
        "continue_first": "Knüpfe direkt in 1–3 knackigen Sätzen an und gib an {partner} weiter.",
        "continue_second": "Lass {partner} kurz anknüpfen und steige dann direkt wieder ein.",
        "chapter_opening": "Kapitel 1/{total} ({title}): Kurze Begrüßung und direkter Einstieg ins Thema.",
        "chapter_middle": "Kapitel {num}/{total} ({title}): Knüpfe nahtlos an {prev} an, ohne den Podcast neu vorzustellen.",
        "chapter_middle_fresh": "Kapitel {num}/{total} ({title}): Mitten in der Folge—steige direkt in dieses Kapitel ein, ohne den Podcast neu vorzustellen.",
        "chapter_closing": "Kapitel {num}/{total} ({title}): Knüpfe an {prev} an, ziehe das Fazit und verabschiede dich herzlich.",
        "chapter_closing_fresh": "Kapitel {num}/{total} ({title}): Abschlusskapitel—steige direkt ein, ziehe das Fazit und verabschiede dich herzlich.",
        "prev_context_prefix": "Das vorherige Kapitel endete mit: ",
        "beats_header": "Gesprächspunkte in Reihenfolge (frei und natürlich entwickeln, jeder Beitrag bringt einen neuen Impuls):",
        "self_tag": "DU",
        "final_beat_tag": "LETZTER PUNKT",
        "pacing_rule": "Tempo (~{dur}s): Knackige Beiträge (1–3 Sätze) im direkten Austausch mit {partner}.",
        "closing_bridge": "Kapitelabschluss (~{dur}s): Führt einen lebendigen Dialog mit {partner} durch alle Punkte und rundet mit einem klaren Fazit oder einer Überleitung zu „{next}“ ab.",
        "closing_final": "Episodenabschluss (~{dur}s): Führt einen lebendigen Dialog mit {partner} bis zum letzten Punkt und verabschiedet euch herzlich von den Zuhörern.",
        "director_prefix": "Regieanweisung: ",
    },
    "pt": {
        "lead": "Você é a pessoa descrita abaixo e conversa por voz com a outra pessoa.",
        "headers": {
            "persona": "[Seu perfil]",
            "name": "[Seu nome]",
            "gender": "[Seu gênero]",
            "backchannel": "[Suas respostas curtas]",
            "other_name": "[Nome da outra pessoa]",
            "relationship": "[Relação]",
            "situation": "[Situação]",
        },
        "gender": {"female": "mulher", "male": "homem"},
        "backchannel": {"low": "poucas", "mid": "moderadas", "high": "muitas"},
        "relationship_default": "{name} e {partner} apresentam juntos um podcast descontraído.",
        "persona_fallback": "{name} é um apresentador de podcast expressivo que conversa com naturalidade.",
        "language_rule": "Fale exclusivamente em português natural.",
        "key_points_prefix": "Pontos principais para trazer naturalmente: ",
        "open_first": "Você começa falando para abrir este capítulo.",
        "open_second": "Deixe {partner} começar, reaja naturalmente e entre na conversa.",
        "continue_first": "Retome agora em 1–3 frases ágeis a partir dessa fala e passe a bola para {partner}.",
        "continue_second": "Deixe {partner} retomar primeiro e responda logo em seguida com naturalidade.",
        "chapter_opening": "Capítulo 1/{total} ({title}): Boas-vindas breves e entrada direta no gancho.",
        "chapter_middle": "Capítulo {num}/{total} ({title}): Continue direto de {prev} sem reapresentar o podcast.",
        "chapter_middle_fresh": "Capítulo {num}/{total} ({title}): No meio do episódio—entre direto neste capítulo sem reapresentar o podcast.",
        "chapter_closing": "Capítulo {num}/{total} ({title}): Continue a partir de {prev}, entregue a conclusão e despeça-se com carinho.",
        "chapter_closing_fresh": "Capítulo {num}/{total} ({title}): Capítulo final—entre direto no tema, entregue a conclusão e despeça-se com carinho.",
        "prev_context_prefix": "O capítulo anterior terminou em: ",
        "beats_header": "Tópicos em ordem para desenvolver naturalmente (cada fala traz um fato ou ângulo novo):",
        "self_tag": "VOCÊ",
        "final_beat_tag": "ÚLTIMO TÓPICO",
        "pacing_rule": "Ritmo (~{dur}s): Falas ágeis (1–3 frases) reagindo diretamente a {partner}.",
        "closing_bridge": "Fechamento do capítulo (~{dur}s): Mantenham um diálogo vivo com {partner} por todos os tópicos e encerrem com uma conclusão clara ou ponte para \"{next}\".",
        "closing_final": "Encerramento do episódio (~{dur}s): Mantenham uma conversa envolvente com {partner} até o último tópico e despeçam-se com carinho dos ouvintes.",
        "director_prefix": "Orientação de direção: ",
    },
    "ru": {
        "lead": "Вы — человек, описанный ниже, и разговариваете вслух с собеседником.",
        "headers": {
            "persona": "[Ваш образ]",
            "name": "[Ваше имя]",
            "gender": "[Ваш пол]",
            "backchannel": "[Ваши короткие реплики]",
            "other_name": "[Имя собеседника]",
            "relationship": "[Отношения]",
            "situation": "[Ситуация]",
        },
        "gender": {"female": "женщина", "male": "мужчина"},
        "backchannel": {"low": "мало", "mid": "умеренно", "high": "много"},
        "relationship_default": "{name} и {partner} — соведущие разговорного подкаста.",
        "persona_fallback": "{name} — живой и внимательный ведущий подкаста, говорящий естественно и увлечённо.",
        "language_rule": "Говорите исключительно на естественном русском языке.",
        "key_points_prefix": "Ключевые мысли для обсуждения: ",
        "open_first": "Начните говорить первым, чтобы открыть эту главу.",
        "open_second": "Дайте {partner} начать первым, живо отреагируйте и включитесь.",
        "continue_first": "Подхватите прямо с этой реплики в 1–3 коротких фразах и передайте слово {partner}.",
        "continue_second": "Дайте {partner} подхватить первым, затем сразу живо откликнитесь.",
        "chapter_opening": "Глава 1/{total} ({title}): Короткое приветствие и сразу к главной теме.",
        "chapter_middle": "Глава {num}/{total} ({title}): Продолжайте прямо после {prev}, не представляя подкаст заново.",
        "chapter_middle_fresh": "Глава {num}/{total} ({title}): Середина выпуска — сразу переходите к этой главе, не представляя подкаст заново.",
        "chapter_closing": "Глава {num}/{total} ({title}): Плавно продолжите после {prev}, подведите итог и тепло попрощайтесь.",
        "chapter_closing_fresh": "Глава {num}/{total} ({title}): Финальная глава — сразу переходите к теме, подведите итог и тепло попрощайтесь.",
        "prev_context_prefix": "Предыдущая глава закончилась на: ",
        "beats_header": "Опорные шаги по порядку (развивайте свободно, каждая реплика добавляет новый факт или ракурс):",
        "self_tag": "ВЫ",
        "final_beat_tag": "ФИНАЛЬНЫЙ ШАГ",
        "pacing_rule": "Темп (~{dur}с): Короткие живые реплики (1–3 фразы) в диалоге с {partner}.",
        "closing_bridge": "Завершение главы (~{dur}с): Пройдите все шаги в живом диалоге с {partner} и завершите чётким итогом или переходом к следующей главе «{next}».",
        "closing_final": "Финал выпуска (~{dur}с): Пройдите все шаги в живом диалоге с {partner} и тепло попрощайтесь со слушателями.",
        "director_prefix": "Указание режиссёра: ",
    },
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_FEMALE_RE = re.compile(r"\b(?:female|woman|girl|soprano|alto|mezzo|she|her)\b|女", re.IGNORECASE)
_MALE_RE = re.compile(r"\b(?:male|man|boy|baritone|tenor|bass|he|him)\b|男", re.IGNORECASE)
_AUTO_PLACEHOLDER_RE = re.compile(r"^Reference voice sample for .+ \((?:\d+(?:\.\d+)?s,\s*)?24 kHz mono\)\.$")
_LATIN_WORD_RE = re.compile(r"[a-zA-ZáéíóúüñàèìòùâêîôûäöüßãõçœÁÉÍÓÚÜÑÀÈÌÒÙÂÊÎÔÛÄÖÜÃÕÇŒ]+")

_LATIN_LANG_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({"the", "and", "that", "this", "with", "for", "you", "are", "from", "have", "they", "what", "about", "just", "into", "when", "your"}),
    "es": frozenset({"que", "los", "las", "una", "para", "pero", "como", "está", "están", "porque", "también", "más", "sobre", "entre", "esto", "todo", "hola", "gracias", "pódcast", "capítulo", "del", "con", "por"}),
    "fr": frozenset({"les", "des", "une", "dans", "pour", "avec", "mais", "vous", "nous", "sont", "cette", "tout", "plus", "très", "être", "avoir", "donc", "bonjour", "chapitre", "est", "que", "sur"}),
    "de": frozenset({"der", "die", "das", "und", "nicht", "mit", "ist", "sind", "aber", "auch", "ein", "eine", "noch", "über", "oder", "wenn", "schon", "hallo", "kapitel", "wir", "ihr", "für"}),
    "pt": frozenset({"não", "você", "para", "com", "uma", "mais", "isso", "como", "mas", "também", "pelo", "pela", "muito", "entre", "sobre", "estão", "olá", "obrigado", "capítulo", "dos", "das", "que"}),
}
_LATIN_DIACRITICS: dict[str, re.Pattern[str]] = {
    "es": re.compile(r"[¿¡ñÑ]"),
    "fr": re.compile(r"[œŒçÇ]|(?:\b[ldjnstcm]')"),
    "de": re.compile(r"[ßäöüÄÖÜ]"),
    "pt": re.compile(r"[ãõÃÕ]"),
}

_LANGUAGE_NAMES = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "ru": "Russian",
}


def rms(samples: np.ndarray) -> float:
    """Root-mean-square amplitude of a float sample array (0.0 when empty)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr ** 2)))


def equal_power_gains(pan: float) -> tuple[float, float]:
    """Return `(left_gain, right_gain)` under constant-power pan law for `pan` in `[-1.0, 1.0]`."""
    clamped = max(-1.0, min(1.0, float(pan)))
    theta = (clamped + 1.0) * (math.pi / 4.0)
    return math.cos(theta), math.sin(theta)


def detect_language_code(text: str) -> str:
    """Detect primary Haru language code (`en`, `zh`, `ja`, `ko`, `es`, `fr`, `de`, `pt`, `ru`) from text."""
    s = str(text or "").strip()
    if not s:
        return "en"
    kana = len(_KANA_RE.findall(s))
    hangul = len(_HANGUL_RE.findall(s))
    cyrillic = len(_CYRILLIC_RE.findall(s))
    cjk = len(_CJK_RE.findall(s))
    latin = len(_LATIN_RE.findall(s))
    if kana >= 2:
        return "ja"
    if hangul >= 2:
        return "ko"
    if cyrillic >= 3 and cyrillic >= latin:
        return "ru"
    if cjk >= 3 and cjk * 2 >= latin:
        return "zh"

    words = [w.lower() for w in _LATIN_WORD_RE.findall(s)]
    if len(words) >= 3:
        en_score = sum(1 for w in words if w in _LATIN_LANG_STOPWORDS["en"])
        best_lang = "en"
        best_score = en_score
        for code in ("es", "fr", "de", "pt"):
            stop_hits = sum(1 for w in words if w in _LATIN_LANG_STOPWORDS[code])
            diac_hits = len(_LATIN_DIACRITICS[code].findall(s))
            score = stop_hits + min(4, diac_hits * 2)
            if score >= 3 and score > best_score:
                best_score = score
                best_lang = code
        if best_lang != "en":
            return best_lang
    return "en"


def voice_design_language_for_code(code: str) -> str:
    """Map a Haru language code (`en`, `zh`, ...) to its Voice Design language name (`English`, `Chinese`, ...)."""
    norm = normalize_language_code(code, allow_auto=True)
    return _LANGUAGE_NAMES.get(norm, "Auto")


def voice_design_language_for_text(preview_text: str, requested: str = "Auto", *, project_language: str = "") -> str:
    """Resolve `Auto` to an explicit Voice Design language using explicit project language or `preview_text`."""
    req = str(requested or "Auto").strip()
    if req and req.lower() != "auto":
        return req
    proj_norm = normalize_language_code(project_language, allow_auto=True)
    if proj_norm in PODCAST_LANGUAGE_CODES:
        return _LANGUAGE_NAMES.get(proj_norm, "Auto")
    code = detect_language_code(preview_text)
    return _LANGUAGE_NAMES.get(code, "Auto")


def detect_project_language(project: dict[str, Any]) -> str:
    """Detect the dominant spoken language from a podcast project's text (ignoring explicit override)."""
    chunks: list[str] = []
    for sc in project.get("scenes") or []:
        for turn in sc.get("display_script") or []:
            txt = str(turn.get("text") or "").strip()
            if txt:
                chunks.append(txt)
        cues = sc.get("haru_cues") or {}
        for k in ("situation_a", "situation_b"):
            txt = str(cues.get(k) or "").strip()
            if txt:
                chunks.append(txt)
    if not chunks:
        chunks.append(str(project.get("topic_or_draft") or ""))
        chunks.append(str(project.get("title") or ""))
    return detect_language_code("\n".join(chunks))


def resolve_project_language(project: dict[str, Any]) -> str:
    """Return the project's explicit Haru language code (`en`, `zh`, ...), or auto-detected fallback."""
    explicit = normalize_language_code(project.get("language"), allow_auto=True)
    if explicit in PODCAST_LANGUAGE_CODES:
        return explicit
    return detect_project_language(project)


def resolve_scene_language(project: dict[str, Any], scene: dict[str, Any] | None) -> str:
    """Return a scene's explicit Haru language override, else the project's resolved language."""
    if isinstance(scene, dict):
        scene_lang = normalize_language_code(scene.get("language"), allow_auto=False, allow_inherit=True)
        if scene_lang in PODCAST_LANGUAGE_CODES:
            return scene_lang
    return resolve_project_language(project)


def _preset_language_code(transcript: str) -> str:
    txt = str(transcript or "").strip()
    if not txt or _AUTO_PLACEHOLDER_RE.match(txt):
        return ""
    return detect_language_code(txt)


def check_language_mismatches(project: dict[str, Any], runtime: RuntimeConfig) -> list[str]:
    """Warn if a bound speaker preset's language disagrees with the episode's or a chapter's target language."""
    proj_lang = resolve_project_language(project)
    scene_overrides = {
        resolve_scene_language(project, sc)
        for sc in (project.get("scenes") or [])
        if normalize_language_code(sc.get("language"), allow_auto=False, allow_inherit=True) in PODCAST_LANGUAGE_CODES
    }
    target_langs = [proj_lang, *sorted(scene_overrides - {proj_lang})]
    warnings: list[str] = []
    for role, label in (("host_a", "Host A"), ("host_b", "Host B")):
        spk = (project.get("speakers") or {}).get(role) or {}
        pkey = str(spk.get("preset_id") or "").strip()
        if not pkey:
            continue
        try:
            preset = shared_speakers.load_speaker(pkey, runtime)
        except Exception:
            continue
        preset_lang = _preset_language_code(preset.transcript)
        if not preset_lang:
            continue
        for target_lang in target_langs:
            if preset_lang != target_lang:
                p_name = _LANGUAGE_NAMES.get(preset_lang, preset_lang)
                t_name = _LANGUAGE_NAMES.get(target_lang, target_lang)
                warnings.append(
                    f"{label} ({preset.name}) uses a {p_name} voice clip, "
                    f"but the target podcast language is {t_name}. "
                    f"Haru's reference audio strongly drives spoken language — bind or synthesize a {t_name} voice "
                    f"in Step 2, or switch the Language setting to {p_name} to prevent random language switching."
                )
    return warnings


@dataclass(frozen=True)
class PreparedReference:
    wav_path: Path
    original_seconds: float
    trimmed_seconds: float
    lead_trimmed_s: float
    trail_trimmed_s: float
    sample_rate: int = SAMPLE_RATE_NATIVE
    channels: int = 1


def load_mono_24k(source: str | Path) -> np.ndarray:
    """Decode any supported audio clip into float32 mono at 24 kHz without relying on ffmpeg for plain WAV."""
    src = Path(source)
    if src.suffix.lower() == ".wav":
        try:
            samples, rate = pcm.decode_wav(src.read_bytes(), keep_channels=False)
            if rate != SAMPLE_RATE_NATIVE:
                samples = pcm.resample_audio(samples, rate, SAMPLE_RATE_NATIVE)
            return np.asarray(samples, dtype=np.float32).reshape(-1)
        except Exception:
            pass
    with tempfile.TemporaryDirectory(prefix="podcast-ref-") as tmp:
        wav_24k = pcm.extract_mono_wav(src, Path(tmp) / "mono_24k.wav", sample_rate=SAMPLE_RATE_NATIVE)
        samples, _rate = pcm.decode_wav(wav_24k.read_bytes(), keep_channels=False)
        return np.asarray(samples, dtype=np.float32).reshape(-1)


def _highpass_speech(samples: np.ndarray, rate: int = SAMPLE_RATE_NATIVE, cutoff_hz: float = 75.0) -> np.ndarray:
    """Remove DC offset and sub-75 Hz mic rumble / codec hum without coloring vocal warmth."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(arr) < 32:
        return (arr - float(np.mean(arr))) if len(arr) else arr
    arr = arr - float(np.mean(arr))
    try:
        from scipy import signal

        sos = signal.butter(2, cutoff_hz / (0.5 * float(rate)), btype="highpass", output="sos")
        return signal.sosfiltfilt(sos, arr.astype(np.float64)).astype(np.float32)
    except Exception:
        return arr


def _normalize_reference_loudness(
    samples: np.ndarray,
    *,
    rate: int = SAMPLE_RATE_NATIVE,
    target_lufs: float = -18.0,
) -> np.ndarray:
    """Condition reference speech to consistent -18 LUFS with 75 Hz HPF, -1 dBFS ceiling, and 15 ms edge fades."""
    clean = _highpass_speech(samples, rate=rate)
    loud = pcm.integrated_loudness(clean, rate)
    if loud is not None:
        gain_db = clamp(target_lufs - float(loud), -12.0, 18.0)
        clean = clean * float(10.0 ** (gain_db / 20.0))
    clean = pcm.limit_peaks(clean, rate, ceiling_db=-1.0)
    return pcm.apply_edge_fade(clean, rate, seconds=0.015, head=True, tail=True)


def _find_pause_cut(samples: np.ndarray, lo_sample: int, hi_sample: int, *, rate: int = SAMPLE_RATE_NATIVE) -> int:
    """Find the lowest-RMS 20 ms frame boundary in `[lo_sample, hi_sample]` so cuts avoid mid-word chops."""
    hi = min(len(samples), max(0, int(hi_sample)))
    lo = max(0, min(hi, int(lo_sample)))
    frame_len = max(1, int(round(pcm.FRAME_SECONDS * rate)))
    if hi - lo < frame_len * 2:
        return hi
    segment = samples[lo:hi]
    n_frames = len(segment) // frame_len
    if n_frames <= 1:
        return hi
    reshaped = segment[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(reshaped ** 2, axis=1))
    best_frame = int(np.argmin(frame_rms))
    return lo + int((best_frame + 0.5) * frame_len)


def prepare_haru_reference(source_path: str | Path, target_wav: str | Path) -> PreparedReference:
    """Auto-strip leading/trailing silence, normalize to -18 LUFS, enforce 3 s–3 min duration, and write 24 kHz mono WAV."""
    src = Path(source_path)
    if not src.is_file():
        raise H3Error(f"Reference audio file not found: {src}")

    samples = load_mono_24k(src)
    orig_sec = len(samples) / float(SAMPLE_RATE_NATIVE)
    if len(samples) == 0:
        raise H3Error("The uploaded reference clip contains no audio.")

    silent = pcm.silent_frames(samples, SAMPLE_RATE_NATIVE, below_peak_db=32.0)
    frame_len = max(1, int(SAMPLE_RATE_NATIVE * pcm.FRAME_SECONDS))
    voiced_indices = np.flatnonzero(~silent)
    if len(voiced_indices) == 0:
        raise H3Error("The reference clip is silent after noise gating; provide clear speech (3 s–3 min).")

    pad_frames = max(1, int(round(0.06 / pcm.FRAME_SECONDS)))
    start_frame = max(0, int(voiced_indices[0]) - pad_frames)
    end_frame = min(len(silent), int(voiced_indices[-1]) + 1 + pad_frames)

    start_sample = start_frame * frame_len
    end_sample = min(len(samples), end_frame * frame_len)
    trimmed = samples[start_sample:end_sample]

    lead_trimmed = start_sample / float(SAMPLE_RATE_NATIVE)
    trail_trimmed = max(0.0, (len(samples) - end_sample) / float(SAMPLE_RATE_NATIVE))
    trimmed_sec = len(trimmed) / float(SAMPLE_RATE_NATIVE)

    if trimmed_sec < MIN_REFERENCE_SECONDS:
        raise H3Error(
            f"Reference audio is too short after trimming silence ({trimmed_sec:.2f} s). "
            f"Haru requires between {MIN_REFERENCE_SECONDS:.0f} s and 3 minutes of clean single-speaker audio."
        )
    if trimmed_sec > MAX_REFERENCE_SECONDS:
        raise H3Error(
            f"Reference audio is too long ({trimmed_sec:.1f} s). "
            "Haru reference streams must be between 3 seconds and 3 minutes."
        )

    conditioned = _normalize_reference_loudness(trimmed, rate=SAMPLE_RATE_NATIVE)
    out_path = pcm.write_wav(conditioned, SAMPLE_RATE_NATIVE, Path(target_wav))
    return PreparedReference(
        wav_path=out_path,
        original_seconds=round(orig_sec, 3),
        trimmed_seconds=round(trimmed_sec, 3),
        lead_trimmed_s=round(lead_trimmed, 3),
        trail_trimmed_s=round(trail_trimmed, 3),
        sample_rate=SAMPLE_RATE_NATIVE,
        channels=1,
    )


def _select_steadiest_tail(
    trimmed_prev: np.ndarray,
    tail_len: int,
    *,
    rate: int = SAMPLE_RATE_NATIVE,
    search_seconds: float = 15.0,
) -> np.ndarray:
    """Pick the cleanest, steadiest voiced `tail_len` slice inside the last `search_seconds` of `trimmed_prev`.

    Avoids splicing a trailing sigh, low-energy sign-off, or silence-heavy ending right onto the tail
    of `ref_audio` where Haru attends most strongly.
    """
    if len(trimmed_prev) <= tail_len:
        return trimmed_prev
    search_len = max(tail_len, int(round(search_seconds * rate)))
    window_start_floor = max(0, len(trimmed_prev) - search_len)
    region = trimmed_prev[window_start_floor:]
    if len(region) <= tail_len:
        raw_start = len(trimmed_prev) - tail_len
        onset = _find_pause_cut(
            trimmed_prev,
            raw_start,
            min(len(trimmed_prev), raw_start + int(0.5 * rate)),
            rate=rate,
        )
        return trimmed_prev[onset:]

    frame_len = max(1, int(round(pcm.FRAME_SECONDS * rate)))
    n_frames = len(region) // frame_len
    tail_frames = max(1, tail_len // frame_len)
    if n_frames <= tail_frames:
        raw_start = len(trimmed_prev) - tail_len
        return trimmed_prev[raw_start:]

    reshaped = region[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(reshaped ** 2, axis=1))
    voiced_mask = frame_rms >= TAIL_VOICED_RMS

    stride_frames = max(1, int(round(0.5 / pcm.FRAME_SECONDS)))
    candidates = list(range(0, n_frames - tail_frames + 1, stride_frames))
    last_start = n_frames - tail_frames
    if not candidates or candidates[-1] != last_start:
        candidates.append(last_start)

    best_start = last_start
    best_score = -1e9
    for st in candidates:
        seg_rms = frame_rms[st : st + tail_frames]
        seg_voiced = voiced_mask[st : st + tail_frames]
        voiced_frac = float(np.mean(seg_voiced))
        if voiced_frac < 0.25:
            continue
        voiced_rms = seg_rms[seg_voiced]
        mean_r = float(np.mean(voiced_rms))
        std_r = float(np.std(voiced_rms))
        # Reward consistent voiced speech + mild recency preference so continuity stays natural.
        norm_cv = min(1.5, std_r / max(mean_r, 1e-6))
        recency = 0.12 * (st / float(max(1, last_start)))
        # Penalize near-clipping or overly quiet windows.
        energy_bonus = min(0.25, mean_r * 1.5)
        score = voiced_frac - 0.35 * norm_cv + energy_bonus + recency
        if score > best_score:
            best_score = score
            best_start = st

    abs_start = window_start_floor + best_start * frame_len
    onset = _find_pause_cut(
        trimmed_prev,
        abs_start,
        min(len(trimmed_prev), abs_start + int(0.5 * rate)),
        rate=rate,
    )
    end = min(len(trimmed_prev), onset + tail_len)
    if end - onset < int(round(MIN_TAIL_VOICED_SECONDS * rate)):
        onset = max(0, end - tail_len)
    return trimmed_prev[onset:end]


def chain_reference_samples(
    preset_wav: str | Path,
    prev_samples: np.ndarray | None,
    *,
    anchor_seconds: float = ANCHOR_SECONDS,
    tail_seconds: float = PREV_TAIL_SECONDS,
) -> np.ndarray:
    """Build `[<=anchor_seconds Shared Preset Anchor] + [<=tail_seconds steadiest voiced tail]` with pause-aligned fades and RMS matching."""
    anchor_samples = load_mono_24k(preset_wav)
    max_anchor = int(round(anchor_seconds * SAMPLE_RATE_NATIVE))
    if len(anchor_samples) > max_anchor:
        # Cut at the quietest pause frame in the final 25% of the anchor window instead of chopping mid-word.
        cut_lo = int(round(max_anchor * 0.75))
        cut_idx = _find_pause_cut(anchor_samples, cut_lo, max_anchor, rate=SAMPLE_RATE_NATIVE)
        anchor_samples = anchor_samples[: max(cut_lo, cut_idx)]
    anchor_samples = pcm.apply_edge_fade(anchor_samples, SAMPLE_RATE_NATIVE, seconds=0.015, head=True, tail=True)

    parts = [anchor_samples]
    if prev_samples is not None and len(prev_samples) > 0:
        arr = np.asarray(prev_samples, dtype=np.float32).reshape(-1)
        # Only splice the tail when it carries clear voiced speech (>= 1.0 s),
        # so a silent or noisy take never poisons downstream voice conditioning.
        silent = pcm.silent_frames(arr, SAMPLE_RATE_NATIVE, below_peak_db=32.0)
        voiced = np.flatnonzero(~silent)
        voiced_sec = len(voiced) * pcm.FRAME_SECONDS
        if len(voiced) > 0 and voiced_sec >= MIN_TAIL_VOICED_SECONDS:
            frame_len = max(1, int(SAMPLE_RATE_NATIVE * pcm.FRAME_SECONDS))
            voiced_end = min(len(arr), (int(voiced[-1]) + 3) * frame_len)
            trimmed_prev = arr[:voiced_end]
            tail_len = int(round(tail_seconds * SAMPLE_RATE_NATIVE))
            tail = _select_steadiest_tail(trimmed_prev, tail_len, rate=SAMPLE_RATE_NATIVE)
            tail_rms = rms(tail)
            if len(tail) > 0 and tail_rms >= TAIL_VOICED_RMS:
                # Gently match tail loudness to anchor RMS so Haru doesn't experience a level jump across the splice.
                anchor_rms = rms(anchor_samples)
                if anchor_rms >= TAIL_VOICED_RMS:
                    scale = clamp(anchor_rms / max(tail_rms, 1e-6), 0.4, 2.5)
                    tail = np.clip(tail * scale, -0.95, 0.95).astype(np.float32)
                tail = pcm.apply_edge_fade(tail, SAMPLE_RATE_NATIVE, seconds=0.015, head=True, tail=True)
                # Tiny 20 ms room-tone splice between preset anchor and previous tail.
                gap = np.zeros(int(0.02 * SAMPLE_RATE_NATIVE), dtype=np.float32)
                parts.extend([gap, tail])

    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def build_scene_reference_chain(
    preset_wav: str | Path,
    prev_scene_wav: str | Path | None,
    target_wav: str | Path,
    *,
    anchor_seconds: float = ANCHOR_SECONDS,
    tail_seconds: float = PREV_TAIL_SECONDS,
) -> Path:
    """Build `[<=20 s Shared Preset Anchor] + [3.5 s tail of Scene k-1]` at 24 kHz mono for ripple-safe continuity."""
    prev_samples = load_mono_24k(prev_scene_wav) if prev_scene_wav is not None and Path(prev_scene_wav).is_file() else None
    chained = chain_reference_samples(
        preset_wav,
        prev_samples,
        anchor_seconds=anchor_seconds,
        tail_seconds=tail_seconds,
    )
    return pcm.write_wav(chained, SAMPLE_RATE_NATIVE, Path(target_wav))


def list_shared_presets(runtime: RuntimeConfig) -> list[dict[str, Any]]:
    """Read the repository's existing speaker preset store shared across Drama 3, Soundstage, and Podcast."""
    out: list[dict[str, Any]] = []
    for group in shared_speakers.list_groups(runtime):
        for preset in shared_speakers.list_speakers(runtime, group):
            dur = _probe_duration_seconds(preset.audio)
            out.append({
                "key": preset.key,
                "name": preset.name,
                "group": preset.group,
                "description": preset.description,
                "transcript": preset.transcript,
                "language": _preset_language_code(preset.transcript),
                "duration_s": round(dur, 2) if dur is not None else None,
                "valid_for_haru": dur is not None and MIN_REFERENCE_SECONDS <= dur <= MAX_REFERENCE_SECONDS,
                "audio_version": file_version(preset.audio),
            })
    return out


def _probe_duration_seconds(path: Path) -> float | None:
    if not path.is_file():
        return None
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                rate = wf.getframerate()
                return (wf.getnframes() / float(rate)) if rate else None
        except Exception:
            pass
    try:
        samples = load_mono_24k(path)
        return len(samples) / float(SAMPLE_RATE_NATIVE)
    except Exception:
        return None


def save_uploaded_preset(
    name: str,
    upload_path: str | Path,
    runtime: RuntimeConfig,
    *,
    transcript: str = "",
    description: str = "",
    group: str = "Podcast",
) -> tuple[shared_speakers.SpeakerPreset, PreparedReference]:
    """Validate, trim silence, resample to 24 kHz mono, and save into the shared speaker preset registry."""
    with tempfile.TemporaryDirectory(prefix="podcast-upload-") as tmp:
        prepared = prepare_haru_reference(upload_path, Path(tmp) / "reference_24k.wav")
        effective_transcript = str(transcript or "").strip() or (
            f"Reference voice sample for {name} ({prepared.trimmed_seconds:.1f}s, 24 kHz mono)."
        )
        preset = shared_speakers.save_speaker(
            name=name,
            audio=prepared.wav_path,
            transcript=effective_transcript,
            runtime=runtime,
            description=description,
            group=group,
        )
    return preset, prepared


def design_and_save_preset(
    name: str,
    description: str,
    preview_text: str,
    runtime: RuntimeConfig,
    *,
    engine: str = shared_voice_design.ENGINE_QWEN,
    language: str = "Auto",
    group: str = "Podcast",
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    unload_after: bool = True,
    candidate_count: int | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[shared_speakers.SpeakerPreset, PreparedReference]:
    """Synthesize a voice via Voice Design (using Gemini Decision to pick the best candidate when available)."""
    from . import decision as podcast_decision

    resolved_lang = voice_design_language_for_text(preview_text, language)
    use_decision = podcast_decision.available()
    is_zonos = str(engine or "").lower().startswith("zonos")
    eff_count = (
        max(1, min(4, int(candidate_count)))
        if candidate_count is not None
        else (podcast_decision.VOICE_CANDIDATE_COUNT if use_decision else (2 if is_zonos else 1))
    )
    try:
        candidates = shared_voice_design.design_voice_candidates(
            description=description,
            preview_text=preview_text,
            runtime=runtime,
            engine=engine,
            language=resolved_lang,
            count=eff_count,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        valid = [c for c in candidates if c.audio_path is not None and c.audio_path.is_file()]
        if not valid:
            err = next((c.error for c in candidates if c.error), "Voice Design returned no audio.")
            raise H3Error(err)
        scored_valid = [c for c in valid if getattr(c, "quality_score", None) is not None]
        best = max(scored_valid, key=lambda c: float(c.quality_score)) if scored_valid else valid[0]
        if len(valid) > 1 and use_decision:
            report(f"Scoring {len(valid)} voice candidates for {name} with Gemini Decision…")
            best, verdict = podcast_decision.pick_best_voice_candidate(
                valid,
                description=description,
                preview_text=preview_text,
                language=resolved_lang,
            )
            if verdict and verdict.get("needs_reroll"):
                report(f"All initial candidates for {name} scored low — generating 1 bonus re-roll…")
                extra = shared_voice_design.design_voice_candidates(
                    description=description,
                    preview_text=preview_text,
                    runtime=runtime,
                    engine=engine,
                    language=resolved_lang,
                    count=1,
                    free_gpu=free_gpu,
                    hf_token=hf_token,
                    report=report,
                )
                extra_valid = [c for c in extra if c.audio_path is not None and c.audio_path.is_file()]
                if extra_valid:
                    valid.extend(extra_valid)
                    best, verdict = podcast_decision.pick_best_voice_candidate(
                        valid,
                        description=description,
                        preview_text=preview_text,
                        language=resolved_lang,
                    )
            if verdict and verdict.get("winner"):
                w = verdict["winner"]
                report(
                    f"Gemini Decision picked voice candidate {w['candidate_index']}/{len(valid)} "
                    f"for {name} ({w['score']}/100)"
                )
        preset, prepared = save_uploaded_preset(
            name=name,
            upload_path=best.audio_path,
            runtime=runtime,
            transcript=best.transcript or preview_text,
            description=description,
            group=group,
        )
        return preset, prepared
    finally:
        # Step 2 VRAM lifecycle: unload Voice Design worker once preset WAV(s) are cached to disk.
        if unload_after:
            audio_tools.stop()


def resolve_preset_audio(preset_key: str, runtime: RuntimeConfig) -> Path:
    """Resolve a shared preset key to its audio file path on disk."""
    if not str(preset_key or "").strip():
        raise H3Error("Bind a speaker preset for both Host A and Host B before rendering.")
    preset = shared_speakers.load_speaker(preset_key, runtime)
    return preset.audio


def resolve_preset_transcript(preset_key: str, runtime: RuntimeConfig, *, fallback: str = "") -> str:
    """Resolve a shared preset key to its exact saved transcript (or fallback preview text)."""
    if str(preset_key or "").strip():
        try:
            preset = shared_speakers.load_speaker(preset_key, runtime)
            if str(getattr(preset, "transcript", "") or "").strip():
                return str(preset.transcript).strip()
        except Exception:
            pass
    return str(fallback or "").strip()


def _infer_haru_gender_key(host_cfg: dict[str, Any]) -> str:
    # Check explicit voice_description lead / gender tag first so pronouns about the co-host in speaking_style don't flip gender.
    for field in (host_cfg.get("gender"), host_cfg.get("voice_description"), host_cfg.get("speaking_style")):
        text = str(field or "").strip()
        if not text:
            continue
        f_match = _FEMALE_RE.search(text)
        m_match = _MALE_RE.search(text)
        if f_match and m_match:
            return "female" if f_match.start() < m_match.start() else "male"
        if f_match:
            return "female"
        if m_match:
            return "male"
    return ""


def _infer_backchannel_level(backchannels: list[str], *, explicit_level: str = "") -> str:
    raw_lvl = str(explicit_level or "").strip().lower()
    aliases = {
        "low": "low", "sparse": "low", "few": "low", "少": "low",
        "mid": "mid", "moderate": "mid", "medium": "mid", "normal": "mid", "适量": "mid", "普通": "mid",
        "high": "high", "frequent": "high", "many": "high", "多": "high",
    }
    if raw_lvl in aliases:
        return aliases[raw_lvl]
    items = [str(b).strip() for b in (backchannels or []) if str(b).strip()]
    if len(items) == 1 and items[0].lower() in aliases:
        return aliases[items[0].lower()]
    n = len(items)
    if n == 0:
        return "low"
    if n >= 4:
        return "high"
    return "mid"


def _merge_background_and_situation(shared_bg: str, host_sit: str) -> str:
    """Combine optional shared chapter background and per-host angle without duplicating overlapping prose."""
    bg = str(shared_bg or "").strip()
    sit = str(host_sit or "").strip()
    if not bg:
        return sit
    if not sit:
        return bg
    if bg in sit:
        return sit
    if sit in bg:
        return bg
    return f"{bg}\n{sit}"


def _tmpl_str(tmpl: dict[str, Any], key: str) -> str:
    return str(tmpl.get(key) or HARU_CARD_TEMPLATES["en"].get(key) or "")


def _format_ordered_beats(
    beats: list[dict[str, Any]],
    *,
    self_role: str,
    self_tag: str,
    partner_name: str,
    final_beat_tag: str = "",
    asymmetric: bool = True,
) -> list[str]:
    """Format two-speaker beat sequence so both Haru sessions follow the same arc without spoiling partner reveals.

    When ``asymmetric=True`` (default), a host sees full detail on their own beats (``YOU``) and on the
    final closing beat, while non-final partner beats that carry a ``cue`` show only the high-level
    partner cue so reactions stay genuinely audio-driven.
    """
    valid_beats: list[tuple[bool, str, str, str]] = []
    for beat in beats:
        if not isinstance(beat, dict):
            continue
        txt = " ".join(str(beat.get("text") or "").split()).strip()
        cue = " ".join(str(beat.get("cue") or beat.get("intent") or "").split()).strip()
        if not txt and not cue:
            continue
        spk = str(beat.get("speaker") or "host_a").strip().lower()
        is_self = spk == self_role
        who = self_tag if is_self else partner_name
        valid_beats.append((is_self, who, cue, txt or cue))

    lines: list[str] = []
    total = len(valid_beats)
    for idx, (is_self, who, cue, txt) in enumerate(valid_beats, start=1):
        header = f"{who} · {cue}" if cue else who
        is_final = idx == total and total >= 2 and bool(final_beat_tag)
        suffix = f" ({final_beat_tag})" if is_final else ""
        if asymmetric and (not is_self) and cue and (not is_final):
            lines.append(f"{idx}. [{header}]")
        else:
            lines.append(f"{idx}. [{header}] {txt}{suffix}")
    return lines


def compile_render_card(
    host_cfg: dict[str, Any],
    *,
    partner_name: str,
    situation: str,
    is_first_speaker: bool,
    director_tweak: str = "",
    language: str = "",
    relationship: str = "",
    key_lines: list[str] | None = None,
    beats: list[dict[str, Any]] | None = None,
    self_role: str = "host_a",
    chapter_index: int | None = None,
    chapter_count: int | None = None,
    chapter_title: str = "",
    prev_chapter_title: str = "",
    prev_chapter_summary: str = "",
    next_chapter_title: str = "",
    target_duration_s: int | None = None,
    include_turn_opener: bool = True,
    include_closing: bool = True,
    is_continuation: bool = False,
    asymmetric_beats: bool = True,
    backchannel_level_override: str = "",
) -> dict[str, Any]:
    """Build Haru's official trained character card matching `haru/assets/card_templates.json`.

    Compiles host persona, relationship, concise background/angle, ordered beats, and
    chapter-position continuity cleanly without redundant rule stacking.
    """
    name = str(host_cfg.get("name") or "Host").strip()
    style = str(host_cfg.get("speaking_style") or "").strip()
    backchannels = [str(b).strip() for b in (host_cfg.get("backchannels") or []) if str(b).strip()]

    beat_texts = [str(b.get("text") or "") for b in (beats or []) if isinstance(b, dict)]
    lang = language if language in HARU_CARD_TEMPLATES else detect_language_code(
        f"{situation}\n{' '.join(beat_texts or key_lines or [])}\n{style}"
    )
    tmpl = HARU_CARD_TEMPLATES.get(lang, HARU_CARD_TEMPLATES["en"])
    headers = tmpl["headers"]

    # Always preserve the user/planner persona rather than silently wiping both hosts to an
    # identical generic fallback when persona notes use another script (Haru is multilingual).
    persona = style or tmpl["persona_fallback"].format(name=name)

    gender_key = _infer_haru_gender_key(host_cfg)
    gender_val = tmpl["gender"].get(gender_key, "")
    bc_key = _infer_backchannel_level(
        backchannels,
        explicit_level=str(backchannel_level_override or host_cfg.get("backchannel_level") or ""),
    )
    bc_val = tmpl["backchannel"].get(bc_key, tmpl["backchannel"]["mid"])
    rel_clean = str(relationship or "").strip()
    rel_text = rel_clean if rel_clean else tmpl["relationship_default"].format(name=name, partner=partner_name)

    # Situation: language lock -> chapter position (only on fresh chapters) -> opener -> background/brief -> beats -> pacing/closing -> director tweak.
    sit_parts: list[str] = [tmpl["language_rule"]]

    if not is_continuation and chapter_index is not None and chapter_count is not None and chapter_count > 0:
        title_clean = str(chapter_title or f"Chapter {chapter_index + 1}").strip()
        prev_clean = str(prev_chapter_title or "").strip()
        if chapter_index == 0:
            sit_parts.append(_tmpl_str(tmpl, "chapter_opening").format(total=chapter_count, title=title_clean))
        elif chapter_index >= chapter_count - 1 and chapter_count > 1:
            tpl_key = "chapter_closing" if prev_clean else "chapter_closing_fresh"
            sit_parts.append(
                _tmpl_str(tmpl, tpl_key).format(
                    num=chapter_index + 1, total=chapter_count, title=title_clean, prev=prev_clean
                )
            )
        else:
            tpl_key = "chapter_middle" if prev_clean else "chapter_middle_fresh"
            sit_parts.append(
                _tmpl_str(tmpl, tpl_key).format(
                    num=chapter_index + 1, total=chapter_count, title=title_clean, prev=prev_clean
                )
            )
        if chapter_index > 0 and str(prev_chapter_summary or "").strip():
            sit_parts.append(_tmpl_str(tmpl, "prev_context_prefix") + str(prev_chapter_summary).strip()[:280])

    # Explicit opening / continuation speaker cue (paired with Haru's `speak_first` / `eop_bias`).
    if include_turn_opener:
        if is_continuation:
            opener_key = "continue_first" if is_first_speaker else "continue_second"
        else:
            opener_key = "open_first" if is_first_speaker else "open_second"
        opener_tpl = _tmpl_str(tmpl, opener_key)
        if opener_tpl:
            sit_parts.append(opener_tpl.format(name=name, partner=partner_name))

    if situation.strip():
        sit_parts.append(situation.strip())

    formatted_beats = _format_ordered_beats(
        beats or [],
        self_role=self_role,
        self_tag=_tmpl_str(tmpl, "self_tag"),
        partner_name=partner_name,
        final_beat_tag=_tmpl_str(tmpl, "final_beat_tag") if include_closing else "",
        asymmetric=asymmetric_beats,
    )
    if formatted_beats:
        sit_parts.append(_tmpl_str(tmpl, "beats_header") + "\n" + "\n".join(formatted_beats))
    else:
        clean_lines = [ln.strip() for ln in (key_lines or []) if ln.strip()]
        if clean_lines:
            sit_parts.append(tmpl["key_points_prefix"] + " ".join(clean_lines))

    # Emit ONE concise pacing + wrap-up line (avoiding duplicate pacing + closing paragraphs).
    eff_dur = int(target_duration_s or 60)
    if chapter_index is not None and chapter_count is not None and chapter_count > 0:
        if include_closing:
            if chapter_index >= chapter_count - 1:
                closing_line = _tmpl_str(tmpl, "closing_final").format(dur=eff_dur, partner=partner_name)
            else:
                next_clean = str(next_chapter_title or f"Chapter {chapter_index + 2}").strip()
                closing_line = _tmpl_str(tmpl, "closing_bridge").format(dur=eff_dur, partner=partner_name, next=next_clean)
            if closing_line:
                sit_parts.append(closing_line)
        else:
            if formatted_beats and target_duration_s:
                sit_parts.append(_tmpl_str(tmpl, "pacing_rule").format(dur=eff_dur, partner=partner_name))
            sit_parts.append(_KEEP_FLOWING_RULES.get(lang, _KEEP_FLOWING_RULES["en"]))
    elif formatted_beats and target_duration_s:
        sit_parts.append(_tmpl_str(tmpl, "pacing_rule").format(dur=eff_dur, partner=partner_name))

    if director_tweak.strip():
        sit_parts.append(_tmpl_str(tmpl, "director_prefix") + director_tweak.strip())

    situation_text = "\n".join(sit_parts).strip()

    card_lines = [tmpl["lead"]]
    for field_key, val in (
        ("persona", persona),
        ("name", name),
        ("gender", gender_val),
        ("backchannel", bc_val),
        ("other_name", partner_name),
        ("relationship", rel_text),
        ("situation", situation_text),
    ):
        if val:
            card_lines.extend([headers[field_key], val])
    instructions = "\n".join(card_lines)

    return {
        "name": name,
        "partner": partner_name,
        "language": lang,
        "persona": persona,
        "relationship": rel_text,
        "situation": situation_text,
        "instructions": instructions,
        "is_first_speaker": is_first_speaker,
        "backchannels": backchannels,
        "backchannel_level": bc_key,
        "reference_transcript": str(host_cfg.get("preview_text") or "").strip(),
    }


def _tail_clause(text: str, max_chars: int = 120) -> str:
    """Trim a transcript tail cleanly at a sentence or word boundary instead of mid-word."""
    clean = " ".join(str(text or "").split()).strip()
    if len(clean) <= max_chars:
        return clean
    tail = clean[-max_chars:]
    # Prefer starting after sentence punctuation inside the first half of the slice.
    for sep in ("。", "！", "？", ". ", "! ", "? "):
        pos = tail.find(sep, 0, max_chars // 2)
        if pos >= 0 and pos + len(sep) < len(tail) - 12:
            return tail[pos + len(sep) :].strip()
    # Otherwise align to the first whitespace boundary so Latin words aren't chopped in half.
    space = tail.find(" ")
    if 0 < space < max_chars // 3:
        return "..." + tail[space + 1 :].strip()
    return "..." + tail.strip()


def _summarize_prev_chapter(prev_scene: dict[str, Any] | None, name_a: str, name_b: str) -> str:
    """Build a short closing summary of Chapter k-1 from its rendered transcript or final beats."""
    if not isinstance(prev_scene, dict):
        return ""
    rtx = prev_scene.get("render_transcript") if isinstance(prev_scene.get("render_transcript"), dict) else {}
    ta = str(rtx.get("host_a") or "").strip()
    tb = str(rtx.get("host_b") or "").strip()
    if ta or tb:
        bits: list[str] = []
        if ta:
            bits.append(f"{name_a}: {_tail_clause(ta, 120)}")
        if tb:
            bits.append(f"{name_b}: {_tail_clause(tb, 120)}")
        return " / ".join(bits)
    beats = prev_scene.get("display_script") or []
    if beats:
        tail = beats[-2:]
        return " / ".join(
            f"{name_b if b.get('speaker') == 'host_b' else name_a}: {str(b.get('text') or '').strip()}"
            for b in tail
            if str(b.get("text") or "").strip()
        )
    return ""


_KEEP_FLOWING_RULES: dict[str, str] = {
    "en": (
        "Mid-chapter pacing: This chapter is still in progress—unpack these points deeply with concrete examples, "
        "follow-up questions, and playful pushback. Do NOT summarize, sign off, bridge to the next chapter, or pause to end yet."
    ),
    "zh": (
        "中段展开要求：本章还在深入展开中，请结合具体案例、追问和轻松交锋把这几个点聊透——"
        "千万不要提前总结收尾、不要过渡到下一章、不要向听众道别，也不要停顿留白结束。"
    ),
    "ja": (
        "中盤の進行：このチャプターはまだ続きます。具体例やツッコミで深掘りし、"
        "まとめ・次のチャプターへの橋渡し・締めの挨拶や沈黙はまだしないでください。"
    ),
    "ko": (
        "중반 진행: 이 챕터는 아직 계속됩니다. 구체적 사례와 질문으로 깊이 대화하고, "
        "아직 마무리 요약이나 끝인사, 침묵으로 끝내지 마세요."
    ),
    "es": (
        "Ritmo intermedio: Este capítulo sigue en curso—profundicen con ejemplos concretos y réplicas. "
        "Aún NO resuman, no pasen al siguiente capítulo ni hagan una pausa para cerrar."
    ),
    "fr": (
        "Rythme intermédiaire : Ce chapitre continue—approfondissez avec des exemples concrets et des relances. "
        "Ne concluez pas encore, ne saluez pas et ne faites pas de pause finale."
    ),
    "de": (
        "Mittelteil-Tempo: Dieses Kapitel läuft noch weiter—vertieft die Punkte mit konkreten Beispielen und Rückfragen. "
        "Noch NICHT zusammenfassen, verabschieden oder zum Beenden pausieren."
    ),
    "pt": (
        "Ritmo intermediário: Este capítulo ainda está em andamento—aprofundem com exemplos concretos e réplicas. "
        "Ainda NÃO resumam, não encerrem nem façam pausa final."
    ),
    "ru": (
        "Середина главы: разговор ещё продолжается — разбирайте тезисы глубже с конкретными примерами и вопросами. "
        "Ещё НЕ подводите итог, не прощайтесь и не делайте паузу для завершения."
    ),
}

_MID_CHAPTER_CONTINUATION_PREFIX: dict[str, str] = {
    "en": (
        "SEAMLESS MID-CHAPTER CONTINUATION: You are ALREADY in the middle of this chapter—NEVER restart, "
        "re-introduce the topic, or repeat earlier points. Pick up straight from what was just said: "
    ),
    "zh": (
        "本章中段无缝衔接：你们已经在这一章对谈中段——绝对不要重新开场、不要重复刚才讲过的观点，"
        "直接紧接下面刚刚说过的那句话自然往下聊："
    ),
    "ja": (
        "チャプター中盤のシームレス継続：すでに会話の途中です。最初からやり直したり同じ話を繰り返さず、"
        "直前の発言からそのまま続けてください："
    ),
    "ko": (
        "챕터 중반 자연 이어가기: 이미 대화 중간입니다. 처음부터 다시 시작하거나 앞선 내용을 반복하지 말고 "
        "방금 나온 말에서 바로 이어가세요: "
    ),
    "es": (
        "CONTINUACIÓN SIN CORTES: Ya están en medio de este capítulo—NUNCA reinicien ni repitan lo anterior. "
        "Sigan directo desde lo último que se dijo: "
    ),
    "fr": (
        "CONTINUITÉ EN COURS DE CHAPITRE : Vous êtes déjà au milieu du chapitre — ne recommencez JAMAIS et ne répétez pas. "
        "Enchaînez directement après : "
    ),
    "de": (
        "NAHTLOSE FORTSETZUNG IM KAPITEL: Ihr seid bereits mitten im Kapitel—startet NIEMALS neu und wiederholt nichts. "
        "Knüpft direkt an das zuletzt Gesagte an: "
    ),
    "pt": (
        "CONTINUAÇÃO SEM CORTES: Vocês já estão no meio deste capítulo—NUNCA recomece nem repita o que já foi dito. "
        "Sigam direto da última fala: "
    ),
    "ru": (
        "ПЛАВНОЕ ПРОДОЛЖЕНИЕ ГЛАВЫ: Вы уже в середине этой главы — НИКОГДА не начинайте заново и не повторяйтесь. "
        "Продолжайте прямо с последних слов: "
    ),
}

_DEEPEN_TOPIC_CUE: dict[str, str] = {
    "en": "Dig deeper into the current topic with a fresh concrete example, counterpoint, or real-world consequence before moving on.",
    "zh": "顺着刚才的话题继续深挖一个还没展开的新角度、具体现实案例或尖锐反问，保持自然密集互动。",
    "ja": "今の話題を新しい具体例や別の視点・鋭い質問でさらに深掘りして会話を広げてください。",
    "ko": "방금 주제로 아직 다루지 않은 새로운 구체적 사례나 반론, 날카로운 질문으로 대화를 더 깊게 이어가세요.",
    "es": "Profundicen en el tema actual con un ejemplo concreto nuevo, un contrapunto o una consecuencia práctica.",
    "fr": "Approfondissez le sujet actuel avec un nouvel exemple concret, un contre-argument ou une conséquence pratique.",
    "de": "Vertieft das aktuelle Thema mit einem neuen konkreten Beispiel, einem Gegenargument oder einer praktischen Folge.",
    "pt": "Aprofundem o tema atual com um novo exemplo concreto, um contraponto ou uma consequência prática.",
    "ru": "Разберите текущую тему глубже с новым конкретным примером, контраргументом или практическим следствием.",
}


def compile_scene_cards(
    project: dict[str, Any],
    scene_index: int,
    *,
    director_tweak: str | None = None,
    target_duration_s: int | None = None,
    language_override: str | None = None,
    beats_override: list[dict[str, Any]] | None = None,
    include_closing: bool = True,
    asymmetric_beats: bool = True,
    backchannel_level_a: str = "",
    backchannel_level_b: str = "",
    embed_prev_summary: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Compile the exact pair of Haru cards (`card_a`, `card_b`, `lang`) for `project['scenes'][scene_index]`."""
    scenes = project.get("scenes") or []
    if scene_index < 0 or scene_index >= len(scenes):
        raise H3Error("Scene index out of range.")
    scene = scenes[scene_index]
    host_a_cfg = project["speakers"]["host_a"]
    host_b_cfg = project["speakers"]["host_b"]
    name_a = host_a_cfg.get("name") or "Alex"
    name_b = host_b_cfg.get("name") or "Maya"

    first_speaker = scene.get("first_speaker") or "host_a"
    cues = scene.get("haru_cues") or {}
    scene_for_lang = {**scene, "language": language_override} if language_override is not None else scene
    script_lang = resolve_scene_language(project, scene_for_lang)
    eff_tweak = str(director_tweak if director_tweak is not None else scene.get("director_tweak", "")).strip()
    eff_duration_s = int(target_duration_s if target_duration_s is not None else (scene.get("target_duration_s") or 60))

    prev_scene = scenes[scene_index - 1] if scene_index > 0 else None
    use_prev_summary = bool(scene.get("embed_prev_summary", False)) if embed_prev_summary is None else bool(embed_prev_summary)
    prev_title = str(prev_scene.get("title") or prev_scene.get("scene_id") or "") if (prev_scene and use_prev_summary) else ""
    prev_summary = _summarize_prev_chapter(prev_scene, name_a, name_b) if (prev_scene and use_prev_summary) else ""
    next_scene = scenes[scene_index + 1] if scene_index + 1 < len(scenes) else None
    next_title = str(next_scene.get("title") or next_scene.get("scene_id") or "") if next_scene else ""
    beats = list(beats_override) if beats_override is not None else list(scene.get("display_script") or [])
    relationship = str(scene.get("relationship") or project.get("relationship") or "").strip()
    shared_bg = str(cues.get("background") or "").strip()

    common_kwargs = {
        "director_tweak": eff_tweak,
        "language": script_lang,
        "relationship": relationship,
        "beats": beats,
        "chapter_index": scene_index,
        "chapter_count": len(scenes),
        "chapter_title": str(scene.get("title") or scene.get("scene_id") or ""),
        "prev_chapter_title": prev_title,
        "prev_chapter_summary": prev_summary,
        "next_chapter_title": next_title,
        "target_duration_s": eff_duration_s,
        "include_closing": include_closing,
        "asymmetric_beats": asymmetric_beats,
    }
    card_a = compile_render_card(
        host_a_cfg,
        partner_name=name_b,
        situation=_merge_background_and_situation(shared_bg, str(cues.get("situation_a") or "")),
        is_first_speaker=(first_speaker == "host_a"),
        self_role="host_a",
        backchannel_level_override=backchannel_level_a,
        **common_kwargs,
    )
    card_b = compile_render_card(
        host_b_cfg,
        partner_name=name_a,
        situation=_merge_background_and_situation(shared_bg, str(cues.get("situation_b") or "")),
        is_first_speaker=(first_speaker == "host_b"),
        self_role="host_b",
        backchannel_level_override=backchannel_level_b,
        **common_kwargs,
    )
    return card_a, card_b, script_lang


def compile_continuation_cards(
    project: dict[str, Any],
    scene_index: int,
    *,
    recent_transcript: dict[str, str],
    remaining_beats: list[dict[str, Any]],
    target_duration_s: int,
    is_final_leg: bool,
    next_speaker: str = "host_a",
    director_tweak: str | None = None,
    language_override: str | None = None,
    backchannel_level_a: str = "",
    backchannel_level_b: str = "",
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Compile seamless mid-chapter continuation cards without re-injecting chapter cold-open cues."""
    scenes = project.get("scenes") or []
    if scene_index < 0 or scene_index >= len(scenes):
        raise H3Error("Scene index out of range.")
    scene = scenes[scene_index]
    host_a_cfg = project["speakers"]["host_a"]
    host_b_cfg = project["speakers"]["host_b"]
    name_a = host_a_cfg.get("name") or "Alex"
    name_b = host_b_cfg.get("name") or "Maya"

    cues = scene.get("haru_cues") or {}
    scene_for_lang = {**scene, "language": language_override} if language_override is not None else scene
    script_lang = resolve_scene_language(project, scene_for_lang)
    eff_tweak = str(director_tweak if director_tweak is not None else scene.get("director_tweak", "")).strip()
    relationship = str(scene.get("relationship") or project.get("relationship") or "").strip()
    shared_bg = str(cues.get("background") or "").strip()

    ta = str(recent_transcript.get("host_a") or "").strip()
    tb = str(recent_transcript.get("host_b") or "").strip()
    recent_bits: list[str] = []
    if ta:
        recent_bits.append(f"{name_a}: {_tail_clause(ta, 150)}")
    if tb:
        recent_bits.append(f"{name_b}: {_tail_clause(tb, 150)}")
    recent_summary = " / ".join(recent_bits)

    prefix = _MID_CHAPTER_CONTINUATION_PREFIX.get(script_lang, _MID_CHAPTER_CONTINUATION_PREFIX["en"])
    deepen = _DEEPEN_TOPIC_CUE.get(script_lang, _DEEPEN_TOPIC_CUE["en"])
    next_scene = scenes[scene_index + 1] if scene_index + 1 < len(scenes) else None
    next_title = str(next_scene.get("title") or next_scene.get("scene_id") or "") if next_scene else ""
    lead_role = "host_b" if next_speaker == "host_b" else "host_a"

    def _sit_for(base_sit: str) -> str:
        parts: list[str] = []
        if recent_summary:
            parts.append(prefix + recent_summary)
        # Prefer pure shared background facts on continuation so opening stage directions in
        # legacy situation_a/situation_b don't tempt Haru to restart the chapter.
        bg_or_sit = shared_bg if shared_bg else base_sit.strip()
        if bg_or_sit:
            parts.append(bg_or_sit)
        if not remaining_beats:
            parts.append(deepen)
        return "\n".join(parts).strip()

    common_kwargs = {
        "director_tweak": eff_tweak,
        "language": script_lang,
        "relationship": relationship,
        "beats": list(remaining_beats),
        "chapter_index": scene_index,
        "chapter_count": len(scenes),
        "chapter_title": str(scene.get("title") or scene.get("scene_id") or ""),
        "next_chapter_title": next_title,
        "target_duration_s": max(20, int(target_duration_s)),
        "include_turn_opener": True,
        "include_closing": is_final_leg,
        "is_continuation": True,
    }
    card_a = compile_render_card(
        host_a_cfg,
        partner_name=name_b,
        situation=_sit_for(str(cues.get("situation_a") or "")),
        is_first_speaker=(lead_role == "host_a"),
        self_role="host_a",
        backchannel_level_override=backchannel_level_a,
        **common_kwargs,
    )
    card_b = compile_render_card(
        host_b_cfg,
        partner_name=name_a,
        situation=_sit_for(str(cues.get("situation_b") or "")),
        is_first_speaker=(lead_role == "host_b"),
        self_role="host_b",
        backchannel_level_override=backchannel_level_b,
        **common_kwargs,
    )
    return card_a, card_b, script_lang
