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
        "language_rule": "Language rule: Speak strictly in natural English throughout the entire conversation. Do not switch to another language.",
        "key_points_prefix": "Key points you want to bring up naturally: ",
        "open_first": "Turn opening: You speak first immediately to kick off this chapter.",
        "open_second": "Turn opening: Let {partner} speak first, listen closely, react naturally, then jump in.",
        "chapter_opening": "Chapter 1/{total} (Opening · {title}): Welcome listeners briefly and hook them into the core premise.",
        "chapter_middle": "Chapter {num}/{total} (Continuing mid-episode · {title}): Pick up right after {prev}—do NOT re-introduce the podcast or repeat welcome greetings.",
        "chapter_closing": "Chapter {num}/{total} (Final chapter · {title}): Continue smoothly from {prev}, land the main takeaway, and close with a warm sign-off.",
        "prev_context_prefix": "Previous chapter just ended on: ",
        "beats_header": "Ordered beats to perform in sequence (hit each beat in order; do not ramble off-topic or repeat earlier points):",
        "self_tag": "YOU",
        "final_beat_tag": "FINAL BEAT · WRAP UP",
        "pacing_rule": "Pacing & focus: Cover all beats naturally within ~{dur}s using the concrete facts above, react directly to {partner}, keep turns crisp (1–3 sentences) without repeating earlier points, and land cleanly on the final beat.",
        "closing_bridge": "Chapter wrap-up: Once you land the final beat, close this chapter cleanly with a complete declarative takeaway or brief segue toward \"{next}\"—do NOT ask a new open question or launch a tangent—then pause quietly to end the chapter.",
        "closing_final": "Episode wrap-up: Once you land the final beat, deliver a complete warm sign-off thanking listeners—do NOT start a new topic or ask an open question—then pause quietly to end the episode.",
        "wrap_up_recent_prefix": "You are ALREADY at the end of this chapter—do NOT restart or repeat what was just said. Just moments ago you were saying: ",
        "wrap_up_lead_bridge": "Speak first right now in 1–2 crisp sentences to wrap up this chapter's takeaway and bridge naturally toward \"{next}\"—do NOT ask an open question—then pause quietly so the chapter ends cleanly.",
        "wrap_up_follow_bridge": "Let {partner} deliver the quick 1–2 sentence closing takeaway and bridge toward \"{next}\", respond with at most one brief agreeing wrap-up line (never a new question or tangent), then fall silent.",
        "wrap_up_lead_final": "Speak first right now in 1–2 crisp sentences to wrap up the episode and deliver a warm sign-off thanking listeners—do NOT open a new topic—then pause quietly to end the show.",
        "wrap_up_follow_final": "Let {partner} lead the quick closing wrap-up, chime in with one warm brief goodbye to listeners (never a new topic or question), then fall silent to end the show.",
        "director_prefix": "Director override: ",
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
        "language_rule": "语言要求：全程只使用自然流畅的中文对话，不要夹杂或切换到英文或其他语言。",
        "key_points_prefix": "你这一段重点想聊的内容：",
        "open_first": "开场顺序：由你率先开口，直接切入这一章的核心话题。",
        "open_second": "开场顺序：先让{partner}开口，认真倾听并自然附和回应后再展开你的观点。",
        "chapter_opening": "第 1/{total} 章（开场 · {title}）：自然问候听众并迅速抛出本期核心看点。",
        "chapter_middle": "第 {num}/{total} 章（中段衔接 · {title}）：紧接上一章（{prev}）自然推进，绝对不要重新欢迎听众或重复自我介绍。",
        "chapter_closing": "第 {num}/{total} 章（收尾 · {title}）：承接上一章（{prev}），收束核心结论并自然温暖地向听众道别。",
        "prev_context_prefix": "上一章刚聊到的结尾：",
        "beats_header": "请按以下顺序自然推进对话节拍（紧扣每个节拍展开，不要跑题闲聊或原地重复）：",
        "self_tag": "你",
        "final_beat_tag": "最终节拍·自然收尾",
        "pacing_rule": "节奏与聚焦：在约 {dur} 秒内用上述具体事实依次完成这些节拍，每次发言简短自然（1–3 句）绝不原地重复，紧扣{partner}的话实时互动，并平稳落在最后一个节拍上。",
        "closing_bridge": "本章收尾：落在最后一个节拍后，用一句完整自然的总结或简短过渡引出下一章「{next}」——不要再抛新的开放问题或展开新支线——说完后自然停顿留白结束本章。",
        "closing_final": "本期收尾：落在最后一个节拍后，用完整温暖的告别语感谢听众收听——不要再起新话题或抛新问题——说完后自然停顿留白结束本期节目。",
        "wrap_up_recent_prefix": "你们已经聊到本章最后阶段，绝对不要重新开场或重复刚才的话。刚才刚聊到：",
        "wrap_up_lead_bridge": "现在立刻由你开口，用简短自然的 1–2 句话收束本章要点并顺势引出下一章「{next}」——不要抛新问题——说完自然停顿结束本章。",
        "wrap_up_follow_bridge": "先让{partner}用 1–2 句话收束本章并引出下一章「{next}」，你只需简短附和收尾一句（不要再开新话题或追问），随后自然停顿留白。",
        "wrap_up_lead_final": "现在立刻由你开口，用简短温暖的 1–2 句话总结本期要点并向听众道别——不要展开新话题——说完自然停顿结束本期节目。",
        "wrap_up_follow_final": "先让{partner}收尾道别，你只需简短温暖地补一句再见与感谢（不要再开新话题），随后自然停顿留白结束节目。",
        "director_prefix": "导演重点要求：",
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
        "language_rule": "言語ルール：会話全体を通して自然な日本語のみで話してください。他の言語に切り替えないでください。",
        "key_points_prefix": "自然に話したいポイント：",
        "open_first": "話し始め：あなたから先に話し始めてこのチャプターを切り出してください。",
        "open_second": "話し始め：まず{partner}の話を聞き、自然に反応してから返してください。",
        "chapter_opening": "第1/{total}章（オープニング・{title}）：リスナーに挨拶し、テーマへ引き込みます。",
        "chapter_middle": "第{num}/{total}章（中盤・{title}）：前のチャプター（{prev}）からそのまま続けてください。番組紹介や挨拶をやり直さないでください。",
        "chapter_closing": "第{num}/{total}章（エンディング・{title}）：{prev}を受けて要点をまとめ、温かく締めくくってください。",
        "prev_context_prefix": "直前のチャプターの終わり：",
        "beats_header": "以下のビート順に会話を進めてください（脱線や同じ話の繰り返しを避けて）：",
        "self_tag": "あなた",
        "final_beat_tag": "最終ビート・締め",
        "pacing_rule": "ペース配分：約{dur}秒で具体的な事実を交えつつ全ビートを自然に進め、{partner}の発言に反応して最後にきれいに着地してください。",
        "closing_bridge": "チャプターの締め：最終ビートを終えたら、要点を一言でまとめるか次のチャプター「{next}」へ自然につなぎ、新しい質問や脱線はせず静かに間を取って終えてください。",
        "closing_final": "番組の締め：最終ビートを終えたら、リスナーへ温かく締めの挨拶を伝えて新しい話題には入らず、静かに間を取って終えてください。",
        "wrap_up_recent_prefix": "すでにこのチャプターの終盤です。最初からやり直したり直前の内容を繰り返したりせず、直前の流れを受けて締めてください：",
        "wrap_up_lead_bridge": "今すぐ1〜2文で手短にこのチャプターのまとめを述べ、次の「{next}」へ自然につないで静かに終えてください。",
        "wrap_up_follow_bridge": "まず{partner}が手短に締めるのを聞き、短い相づち一言だけで受けて新しい質問はせず静かに終えてください。",
        "wrap_up_lead_final": "今すぐ1〜2文で手短に番組をまとめ、リスナーへ温かく締めの挨拶をして静かに終えてください。",
        "wrap_up_follow_final": "まず{partner}の締めの挨拶を聞き、温かいお別れの一言だけを返して静かに終えてください。",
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
        "language_rule": "언어 규칙: 대화 전체를 자연스러운 한국어로만 진행하세요. 다른 언어로 전환하지 마세요.",
        "key_points_prefix": "자연스럽게 이야기하고 싶은 핵심 내용: ",
        "open_first": "시작 순서: 당신이 먼저 말문을 열어 이 챕터를 시작하세요.",
        "open_second": "시작 순서: {partner}가 먼저 말하도록 듣고 자연스럽게 반응한 뒤 이어가세요.",
        "chapter_opening": "챕터 1/{total} (오프닝 · {title}): 청취자에게 인사하고 핵심 주제로 자연스럽게 들어가세요.",
        "chapter_middle": "챕터 {num}/{total} (중간 전개 · {title}): 이전 챕터({prev})에서 바로 이어가세요. 인사나 프로그램 소개를 다시 하지 마세요.",
        "chapter_closing": "챕터 {num}/{total} (마무리 · {title}): {prev}에 이어 핵심을 정리하고 따뜻하게 마무리 인사하세요.",
        "prev_context_prefix": "직전 챕터 마무리: ",
        "beats_header": "다음 비트 순서대로 대화를 자연스럽게 전개하세요 (주제 이탈 및 반복 금지):",
        "self_tag": "당신",
        "final_beat_tag": "마지막 비트 · 마무리",
        "pacing_rule": "호흡과 집중: 약 {dur}초 안에 위 사실들을 활용해 모든 비트를 자연스럽게 소화하고 마지막 비트에서 깔끔하게 마무리하세요.",
        "closing_bridge": "챕터 마무리: 마지막 비트를 마친 뒤 핵심을 깔끔히 정리하거나 다음 챕터「{next}」로 자연스럽게 이어주고, 새 질문이나 딴길로 새지 말고 조용히 멈춰 챕터를 끝내세요.",
        "closing_final": "방송 마무리: 마지막 비트를 마친 뒤 청취자에게 따뜻한 끝인사를 전하고 새 주제를 꺼내지 말고 조용히 멈춰 방송을 마치세요.",
        "wrap_up_recent_prefix": "이미 이 챕터의 마무리 단계입니다. 처음부터 다시 시작하거나 방금 말을 반복하지 마세요. 방금 나눈 내용: ",
        "wrap_up_lead_bridge": "지금 바로 1–2문장으로 이 챕터의 핵심을 정리하고 다음 챕터「{next}」로 자연스럽게 넘긴 뒤 조용히 멈추세요.",
        "wrap_up_follow_bridge": "{partner}가 짧게 마무리하도록 듣고 간단한 공감 한마디만 덧붙인 뒤 새 질문 없이 조용히 멈추세요.",
        "wrap_up_lead_final": "지금 바로 1–2문장으로 방송을 정리하고 청취자에게 따뜻하게 끝인사한 뒤 조용히 멈추세요.",
        "wrap_up_follow_final": "{partner}의 끝인사를 듣고 따뜻한 작별 한마디만 덧붙인 뒤 조용히 멈추세요.",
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
        "language_rule": "Regla de idioma: Habla únicamente en español natural durante toda la conversación. No cambies de idioma.",
        "key_points_prefix": "Puntos clave que quieres comentar con naturalidad: ",
        "open_first": "Orden de turno: Habla tú primero de inmediato para abrir este capítulo.",
        "open_second": "Orden de turno: Deja que {partner} hable primero, escucha con atención, reacciona con naturalidad y luego interviene.",
        "chapter_opening": "Capítulo 1/{total} (Apertura · {title}): Saluda brevemente a los oyentes y engánchalos con el tema central.",
        "chapter_middle": "Capítulo {num}/{total} (Desarrollo · {title}): Continúa justo después de {prev}; NO vuelvas a presentar el pódcast ni repitas saludos de bienvenida.",
        "chapter_closing": "Capítulo {num}/{total} (Cierre · {title}): Continúa con fluidez desde {prev}, remata la conclusión principal y despídete con calidez.",
        "prev_context_prefix": "El capítulo anterior terminó en: ",
        "beats_header": "Puntos ordenados para desarrollar en secuencia (sigue el orden; evita divagar o repetir ideas):",
        "self_tag": "TÚ",
        "final_beat_tag": "PUNTO FINAL · CIERRE",
        "pacing_rule": "Ritmo y enfoque: Cubre todos los puntos con naturalidad en unos {dur}s usando los datos concretos de arriba, mantén turnos ágiles (1–3 frases) sin repetirte y aterriza limpiamente en el último punto.",
        "closing_bridge": "Cierre del capítulo: Al llegar al último punto, cierra con una conclusión clara o un breve puente hacia \"{next}\"—no lances preguntas abiertas ni desvíos nuevos—y haz una pausa silenciosa.",
        "closing_final": "Cierre del episodio: Al llegar al último punto, despídete con calidez agradeciendo a los oyentes—sin abrir temas nuevos—y haz una pausa silenciosa para terminar.",
        "wrap_up_recent_prefix": "Ya están al final de este capítulo; NO reinicien ni repitan lo dicho. Hace un instante decían: ",
        "wrap_up_lead_bridge": "Habla primero ahora en 1–2 frases breves para cerrar la idea principal y dar paso a \"{next}\", sin preguntas abiertas, y luego guarda silencio.",
        "wrap_up_follow_bridge": "Deja que {partner} haga el breve cierre hacia \"{next}\", responde con una frase corta de acuerdo (sin nuevas preguntas) y luego guarda silencio.",
        "wrap_up_lead_final": "Habla primero ahora en 1–2 frases breves para cerrar el episodio y despedirte con calidez de los oyentes, luego guarda silencio.",
        "wrap_up_follow_final": "Deja que {partner} inicie la despedida, suma un breve adiós cálido a los oyentes y luego guarda silencio.",
        "director_prefix": "Indicación del director: ",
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
        "language_rule": "Règle de langue : Parlez uniquement en français naturel tout au long de la conversation. Ne changez pas de langue.",
        "key_points_prefix": "Points clés à aborder naturellement : ",
        "open_first": "Prise de parole : Parlez en premier immédiatement pour lancer ce chapitre.",
        "open_second": "Prise de parole : Laissez {partner} commencer, écoutez attentivement, réagissez naturellement puis rebondissez.",
        "chapter_opening": "Chapitre 1/{total} (Ouverture · {title}) : Accueillez brièvement les auditeurs et lancez l'accroche principale.",
        "chapter_middle": "Chapitre {num}/{total} (Suite de l'épisode · {title}) : Enchaînez directement après {prev} — ne réintroduisez PAS le podcast et ne redites pas bonjour.",
        "chapter_closing": "Chapitre {num}/{total} (Chapitre final · {title}) : Poursuivez naturellement depuis {prev}, posez la conclusion clé et terminez par un au revoir chaleureux.",
        "prev_context_prefix": "Le chapitre précédent vient de se terminer sur : ",
        "beats_header": "Temps forts ordonnés à dérouler dans l'ordre (suivez chaque point sans digresser ni vous répéter) :",
        "self_tag": "VOUS",
        "final_beat_tag": "DERNIER POINT · CONCLUSION",
        "pacing_rule": "Rythme et précision : Couvrez naturellement tous les points en ~{dur}s avec les faits concrets ci-dessus, gardez des tours vifs (1–3 phrases) sans répétition et concluez nettement sur le dernier point.",
        "closing_bridge": "Conclusion du chapitre : Une fois le dernier point posé, concluez nettement par une synthèse ou une brève transition vers « {next} » — sans relancer de question ouverte — puis marquez un silence.",
        "closing_final": "Conclusion de l'épisode : Une fois le dernier point posé, remerciez chaleureusement les auditeurs et dites au revoir sans ouvrir de nouveau sujet, puis marquez un silence.",
        "wrap_up_recent_prefix": "Vous êtes déjà à la fin de ce chapitre ; ne recommencez PAS et ne répétez pas ce qui vient d'être dit. À l'instant vous disiez : ",
        "wrap_up_lead_bridge": "Prenez la parole en 1–2 phrases nettes pour conclure ce chapitre et introduire « {next} », sans question ouverte, puis faites silence.",
        "wrap_up_follow_bridge": "Laissez {partner} conclure brièvement vers « {next} », acquiescez en une très courte phrase (sans nouvelle question), puis faites silence.",
        "wrap_up_lead_final": "Prenez la parole en 1–2 phrases nettes pour conclure l'épisode et remercier chaleureusement les auditeurs, puis faites silence.",
        "wrap_up_follow_final": "Laissez {partner} lancer l'au revoir, ajoutez un bref au revoir chaleureux aux auditeurs, puis faites silence.",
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
        "language_rule": "Sprachregel: Sprich während des gesamten Gesprächs ausschließlich natürliches Deutsch. Wechsle nicht die Sprache.",
        "key_points_prefix": "Punkte, die du natürlich einbringen möchtest: ",
        "open_first": "Gesprächsbeginn: Du beginnst sofort und eröffnest dieses Kapitel.",
        "open_second": "Gesprächsbeginn: Lass {partner} zuerst sprechen, hör aufmerksam zu, reagiere natürlich und steige dann ein.",
        "chapter_opening": "Kapitel 1/{total} (Einstieg · {title}): Begrüße die Zuhörer kurz und steige direkt in das Kernthema ein.",
        "chapter_middle": "Kapitel {num}/{total} (Fortsetzung · {title}): Knüpfe nahtlos an {prev} an — stelle den Podcast NICHT erneut vor und wiederhole keine Begrüßung.",
        "chapter_closing": "Kapitel {num}/{total} (Abschluss · {title}): Knüpfe locker an {prev} an, bringe das Fazit auf den Punkt und verabschiede dich herzlich.",
        "prev_context_prefix": "Das vorherige Kapitel endete mit: ",
        "beats_header": "Geordnete Gesprächspunkte in fester Reihenfolge (gehe jeden Punkt durch, ohne abzuschweifen oder dich zu wiederholen):",
        "self_tag": "DU",
        "final_beat_tag": "LETZTER PUNKT · ABSCHLUSS",
        "pacing_rule": "Tempo & Fokus: Behandle alle Punkte natürlich in etwa {dur}s mit den konkreten Fakten oben, halte deine Beiträge knackig (1–3 Sätze) ohne Wiederholungen und lande sauber auf dem letzten Punkt.",
        "closing_bridge": "Kapitelabschluss: Nach dem letzten Punkt schließe das Thema mit einem klaren Fazit oder einer kurzen Überleitung zu „{next}“ ab—stelle keine neue offene Frage—und mach danach eine ruhige Pause.",
        "closing_final": "Episodenabschluss: Nach dem letzten Punkt verabschiede dich herzlich bei den Zuhörern—ohne ein neues Thema zu öffnen—und mach danach eine ruhige Pause.",
        "wrap_up_recent_prefix": "Ihr seid bereits am Ende dieses Kapitels—fangt NICHT neu an und wiederholt nichts. Gerade eben sagtet ihr: ",
        "wrap_up_lead_bridge": "Sprich jetzt zuerst in 1–2 knackigen Sätzen, um das Kapitel sauber abzurunden und zu „{next}“ überzuleiten, ohne offene Frage, und werde dann still.",
        "wrap_up_follow_bridge": "Lass {partner} kurz abrunden und zu „{next}“ überleiten, ergänze höchstens eine knappe Zustimmung ohne neue Frage und werde dann still.",
        "wrap_up_lead_final": "Sprich jetzt zuerst in 1–2 knackigen Sätzen für ein kurzes Fazit und eine herzliche Verabschiedung, und werde dann still.",
        "wrap_up_follow_final": "Lass {partner} die Verabschiedung einleiten, ergänze ein kurzes herzliches Tschüss und werde dann still.",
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
        "language_rule": "Regra de idioma: Fale exclusivamente em português natural durante toda a conversa. Não mude de idioma.",
        "key_points_prefix": "Pontos principais que você quer trazer naturalmente: ",
        "open_first": "Ordem de fala: Você começa falando imediatamente para abrir este capítulo.",
        "open_second": "Ordem de fala: Deixe {partner} começar, ouça com atenção, reaja naturalmente e entre na conversa.",
        "chapter_opening": "Capítulo 1/{total} (Abertura · {title}): Dê boas-vindas breves aos ouvintes e puxe o gancho principal.",
        "chapter_middle": "Capítulo {num}/{total} (Continuação · {title}): Continue direto de {prev} — NÃO reapresente o podcast nem repita saudações.",
        "chapter_closing": "Capítulo {num}/{total} (Encerramento · {title}): Continue com fluidez a partir de {prev}, entregue a conclusão principal e faça uma despedida calorosa.",
        "prev_context_prefix": "O capítulo anterior acabou de terminar em: ",
        "beats_header": "Tópicos em ordem para desenvolver em sequência (siga a ordem sem divagar ou repetir ideias):",
        "self_tag": "VOCÊ",
        "final_beat_tag": "ÚLTIMO TÓPICO · FECHAMENTO",
        "pacing_rule": "Ritmo e foco: Cubra todos os tópicos naturalmente em cerca de {dur}s com os fatos concretos acima, faça falas ágeis (1–3 frases) sem repetições e finalize com precisão no último tópico.",
        "closing_bridge": "Fechamento do capítulo: Ao concluir o último tópico, feche o ponto com uma conclusão clara ou ponte breve para \"{next}\"—sem abrir nova pergunta ou assunto—e faça uma pausa silenciosa.",
        "closing_final": "Encerramento do episódio: Ao concluir o último tópico, agradeça aos ouvintes com uma despedida calorosa—sem abrir novo assunto—e faça uma pausa silenciosa.",
        "wrap_up_recent_prefix": "Vocês já estão no final deste capítulo; NÃO recomece nem repita o que acabou de ser dito. Agora há pouco diziam: ",
        "wrap_up_lead_bridge": "Fale primeiro agora em 1–2 frases curtas para fechar o capítulo e fazer a ponte para \"{next}\", sem pergunta aberta, e depois silencie.",
        "wrap_up_follow_bridge": "Deixe {partner} fechar rapidamente para \"{next}\", responda com uma breve concordância (sem novas perguntas) e depois silencie.",
        "wrap_up_lead_final": "Fale primeiro agora em 1–2 frases curtas para encerrar o episódio e se despedir com carinho dos ouvintes, e depois silencie.",
        "wrap_up_follow_final": "Deixe {partner} iniciar a despedida, acrescente um breve tchau caloroso aos ouvintes e depois silencie.",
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
        "language_rule": "Языковое правило: Говорите исключительно на естественном русском языке на протяжении всей беседы. Не переключайтесь на другие языки.",
        "key_points_prefix": "Ключевые мысли, которые стоит естественно обсудить: ",
        "open_first": "Очерёдность: Начните говорить первым сразу, чтобы открыть эту главу.",
        "open_second": "Очерёдность: Дайте {partner} начать первым, внимательно выслушайте, живо отреагируйте и включитесь в диалог.",
        "chapter_opening": "Глава 1/{total} (Открытие · {title}): Коротко поприветствуйте слушателей и сразу зацепите главной темой.",
        "chapter_middle": "Глава {num}/{total} (Продолжение · {title}): Продолжайте прямо после {prev} — НЕ представляйте подкаст заново и не повторяйте приветствие.",
        "chapter_closing": "Глава {num}/{total} (Финал · {title}): Плавно продолжите после {prev}, подведите главный итог и тепло попрощайтесь со слушателями.",
        "prev_context_prefix": "Предыдущая глава только что закончилась на: ",
        "beats_header": "Последовательность смысловых шагов (идите по порядку, не уходите от темы и не повторяйтесь):",
        "self_tag": "ВЫ",
        "final_beat_tag": "ФИНАЛЬНЫЙ ШАГ · ИТОГ",
        "pacing_rule": "Темп и фокус: Естественно пройдите все шаги примерно за {dur}с, опираясь на факты выше, держите реплики короткими (1–3 фразы) без повторов и чётко завершите на последнем шаге.",
        "closing_bridge": "Завершение главы: Дойдя до последнего шага, подведите чёткий итог или сделайте короткий мостик к следующей главе «{next}» — не задавайте новых открытых вопросов — и сделайте спокойную паузу.",
        "closing_final": "Финал выпуска: Дойдя до последнего шага, тепло поблагодарите слушателей и попрощайтесь — не начинайте новых тем — и сделайте спокойную паузу.",
        "wrap_up_recent_prefix": "Вы уже в самом конце этой главы — НЕ начинайте заново и не повторяйте сказанное. Только что звучало: ",
        "wrap_up_lead_bridge": "Скажите сейчас 1–2 короткие фразы, чтобы подвести итог главы и плавно перейти к «{next}», без новых вопросов, затем замолчите.",
        "wrap_up_follow_bridge": "Дайте {partner} коротко подвести итог к «{next}», добавьте максимум одну короткую реплику согласия (без новых вопросов) и замолчите.",
        "wrap_up_lead_final": "Скажите сейчас 1–2 короткие фразы, чтобы подвести итог выпуска и тепло попрощаться со слушателями, затем замолчите.",
        "wrap_up_follow_final": "Дайте {partner} начать прощание, добавьте короткое тёплое «до встречи» и замолчите.",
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
_AUTO_PLACEHOLDER_RE = re.compile(r"^Reference voice sample for .+ \(24 kHz mono\)\.$")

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
    """Detect primary Haru language code (`en`, `zh`, `ja`, `ko`, `ru`, ...) from spoken/script text."""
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


def chain_reference_samples(
    preset_wav: str | Path,
    prev_samples: np.ndarray | None,
    *,
    anchor_seconds: float = ANCHOR_SECONDS,
    tail_seconds: float = PREV_TAIL_SECONDS,
) -> np.ndarray:
    """Build `[<=anchor_seconds Shared Preset Anchor] + [<=tail_seconds voiced tail]` with pause-aligned fades and RMS matching."""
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
            if len(trimmed_prev) > tail_len:
                raw_start = len(trimmed_prev) - tail_len
                # Nudge start forward up to 0.5 s to land on a quiet breath/pause onset.
                onset = _find_pause_cut(
                    trimmed_prev,
                    raw_start,
                    min(len(trimmed_prev), raw_start + int(0.5 * SAMPLE_RATE_NATIVE)),
                    rate=SAMPLE_RATE_NATIVE,
                )
                tail = trimmed_prev[onset:]
            else:
                tail = trimmed_prev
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
    eff_count = (
        max(1, min(4, int(candidate_count)))
        if candidate_count is not None
        else (podcast_decision.VOICE_CANDIDATE_COUNT if use_decision else 1)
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
        best = valid[0]
        if len(valid) > 1 and use_decision:
            report(f"Scoring {len(valid)} voice candidates for {name} with Gemini Decision…")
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


def _infer_backchannel_level(backchannels: list[str]) -> str:
    n = len(backchannels or [])
    if n == 0:
        return "low"
    if n >= 4:
        return "high"
    return "mid"


def _tmpl_str(tmpl: dict[str, Any], key: str) -> str:
    return str(tmpl.get(key) or HARU_CARD_TEMPLATES["en"].get(key) or "")


def _format_ordered_beats(
    beats: list[dict[str, Any]],
    *,
    self_role: str,
    self_tag: str,
    partner_name: str,
    final_beat_tag: str = "",
) -> list[str]:
    """Format full two-speaker beat sequence so both Haru sessions follow the same arc on cue."""
    valid_beats: list[tuple[str, str, str]] = []
    for beat in beats:
        if not isinstance(beat, dict):
            continue
        txt = " ".join(str(beat.get("text") or "").split()).strip()
        if not txt:
            continue
        spk = str(beat.get("speaker") or "host_a").strip().lower()
        who = self_tag if spk == self_role else partner_name
        cue = " ".join(str(beat.get("cue") or beat.get("intent") or "").split()).strip()
        valid_beats.append((who, cue, txt))

    lines: list[str] = []
    total = len(valid_beats)
    for idx, (who, cue, txt) in enumerate(valid_beats, start=1):
        header = f"{who} · {cue}" if cue else who
        suffix = f" ({final_beat_tag})" if (idx == total and total >= 2 and final_beat_tag) else ""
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
) -> dict[str, Any]:
    """Build Haru's official trained character card matching `haru/assets/card_templates.json`.

    Compiles ordered two-speaker beats, chapter-position continuity, turn-opening ownership,
    shared facts, closing/bridge landing cues, and director tweaks directly into `[Situation]`
    so Haru performs the planned conversation arc and resolves each chapter cleanly.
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

    # Persona: natural description in the matching language (avoid mixing foreign-script default persona text).
    script_mismatch = (
        (lang == "zh" and not _CJK_RE.search(style))
        or (lang == "ja" and not (_KANA_RE.search(style) or _CJK_RE.search(style)))
        or (lang == "ko" and not _HANGUL_RE.search(style))
        or (lang == "ru" and not _CYRILLIC_RE.search(style))
    )
    if not style or script_mismatch:
        persona = tmpl["persona_fallback"].format(name=name)
    else:
        persona = style

    gender_key = _infer_haru_gender_key(host_cfg)
    gender_val = tmpl["gender"].get(gender_key, "")
    bc_key = _infer_backchannel_level(backchannels)
    bc_val = tmpl["backchannel"].get(bc_key, tmpl["backchannel"]["mid"])
    relationship = tmpl["relationship_default"].format(name=name, partner=partner_name)

    # Situation: language lock -> chapter continuity -> turn opener -> facts/brief -> ordered beat plan -> pacing & closing -> tweak.
    sit_parts: list[str] = [tmpl["language_rule"]]

    if chapter_index is not None and chapter_count is not None and chapter_count > 0:
        title_clean = str(chapter_title or f"Chapter {chapter_index + 1}").strip()
        prev_clean = str(prev_chapter_title or f"Chapter {chapter_index}").strip()
        if chapter_index == 0:
            sit_parts.append(_tmpl_str(tmpl, "chapter_opening").format(total=chapter_count, title=title_clean))
        elif chapter_index >= chapter_count - 1 and chapter_count > 1:
            sit_parts.append(
                _tmpl_str(tmpl, "chapter_closing").format(
                    num=chapter_index + 1, total=chapter_count, title=title_clean, prev=prev_clean
                )
            )
        else:
            sit_parts.append(
                _tmpl_str(tmpl, "chapter_middle").format(
                    num=chapter_index + 1, total=chapter_count, title=title_clean, prev=prev_clean
                )
            )
        if chapter_index > 0 and str(prev_chapter_summary or "").strip():
            sit_parts.append(_tmpl_str(tmpl, "prev_context_prefix") + str(prev_chapter_summary).strip()[:280])

    # Explicit opening-speaker cue (paired with Haru's `speak_first` / `eop_bias` session flag).
    if include_turn_opener:
        opener_tpl = _tmpl_str(tmpl, "open_first" if is_first_speaker else "open_second")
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
    )
    if formatted_beats:
        sit_parts.append(_tmpl_str(tmpl, "beats_header") + "\n" + "\n".join(formatted_beats))
        if target_duration_s:
            sit_parts.append(
                _tmpl_str(tmpl, "pacing_rule").format(dur=int(target_duration_s), partner=partner_name)
            )
    else:
        clean_lines = [ln.strip() for ln in (key_lines or []) if ln.strip()]
        if clean_lines:
            sit_parts.append(tmpl["key_points_prefix"] + " ".join(clean_lines))

    # Explicit chapter closing / bridge instruction on the closing leg, or keep-flowing guard on earlier legs.
    if chapter_index is not None and chapter_count is not None and chapter_count > 0:
        if include_closing:
            if chapter_index >= chapter_count - 1:
                closing_line = _tmpl_str(tmpl, "closing_final")
            else:
                next_clean = str(next_chapter_title or f"Chapter {chapter_index + 2}").strip()
                closing_line = _tmpl_str(tmpl, "closing_bridge").format(next=next_clean)
            if closing_line:
                sit_parts.append(closing_line)
        else:
            sit_parts.append(_KEEP_FLOWING_RULES.get(lang, _KEEP_FLOWING_RULES["en"]))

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
        ("relationship", relationship),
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
        "situation": situation_text,
        "instructions": instructions,
        "is_first_speaker": is_first_speaker,
        "backchannels": backchannels,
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
    prev_title = str(prev_scene.get("title") or prev_scene.get("scene_id") or "") if prev_scene else ""
    prev_summary = _summarize_prev_chapter(prev_scene, name_a, name_b) if prev_scene else ""
    next_scene = scenes[scene_index + 1] if scene_index + 1 < len(scenes) else None
    next_title = str(next_scene.get("title") or next_scene.get("scene_id") or "") if next_scene else ""
    beats = list(beats_override) if beats_override is not None else list(scene.get("display_script") or [])

    common_kwargs = {
        "director_tweak": eff_tweak,
        "language": script_lang,
        "beats": beats,
        "chapter_index": scene_index,
        "chapter_count": len(scenes),
        "chapter_title": str(scene.get("title") or scene.get("scene_id") or ""),
        "prev_chapter_title": prev_title,
        "prev_chapter_summary": prev_summary,
        "next_chapter_title": next_title,
        "target_duration_s": eff_duration_s,
        "include_closing": include_closing,
    }
    card_a = compile_render_card(
        host_a_cfg,
        partner_name=name_b,
        situation=str(cues.get("situation_a") or ""),
        is_first_speaker=(first_speaker == "host_a"),
        self_role="host_a",
        **common_kwargs,
    )
    card_b = compile_render_card(
        host_b_cfg,
        partner_name=name_a,
        situation=str(cues.get("situation_b") or ""),
        is_first_speaker=(first_speaker == "host_b"),
        self_role="host_b",
        **common_kwargs,
    )
    return card_a, card_b, script_lang


def compile_wrap_up_cards(
    project: dict[str, Any],
    scene_index: int,
    *,
    recent_transcript: dict[str, str],
    closing_speaker: str = "host_a",
    language_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Compile concise closing-turn Haru cards used to cleanly wrap a chapter that hit its cap mid-discussion."""
    scenes = project.get("scenes") or []
    if scene_index < 0 or scene_index >= len(scenes):
        raise H3Error("Scene index out of range.")
    scene = scenes[scene_index]
    host_a_cfg = project["speakers"]["host_a"]
    host_b_cfg = project["speakers"]["host_b"]
    name_a = host_a_cfg.get("name") or "Alex"
    name_b = host_b_cfg.get("name") or "Maya"

    scene_for_lang = {**scene, "language": language_override} if language_override is not None else scene
    script_lang = resolve_scene_language(project, scene_for_lang)
    tmpl = HARU_CARD_TEMPLATES.get(script_lang, HARU_CARD_TEMPLATES["en"])

    is_final = scene_index >= len(scenes) - 1
    next_scene = scenes[scene_index + 1] if not is_final else None
    next_title = str(next_scene.get("title") or next_scene.get("scene_id") or f"Chapter {scene_index + 2}") if next_scene else ""

    ta = str(recent_transcript.get("host_a") or "").strip()
    tb = str(recent_transcript.get("host_b") or "").strip()
    recent_bits: list[str] = []
    if ta:
        recent_bits.append(f"{name_a}: {_tail_clause(ta, 140)}")
    if tb:
        recent_bits.append(f"{name_b}: {_tail_clause(tb, 140)}")
    recent_summary = " / ".join(recent_bits)

    beats = [b for b in (scene.get("display_script") or []) if isinstance(b, dict) and str(b.get("text") or "").strip()]
    final_beat_txt = str(beats[-1].get("text") or "").strip() if beats else ""

    lead_role = "host_b" if closing_speaker == "host_b" else "host_a"

    def _build_sit(is_lead: bool, partner: str) -> str:
        parts: list[str] = []
        if recent_summary:
            parts.append(_tmpl_str(tmpl, "wrap_up_recent_prefix") + recent_summary)
        if final_beat_txt:
            parts.append(_tmpl_str(tmpl, "key_points_prefix") + final_beat_txt)
        if is_final:
            tpl = _tmpl_str(tmpl, "wrap_up_lead_final" if is_lead else "wrap_up_follow_final")
            parts.append(tpl.format(partner=partner))
        else:
            tpl = _tmpl_str(tmpl, "wrap_up_lead_bridge" if is_lead else "wrap_up_follow_bridge")
            parts.append(tpl.format(partner=partner, next=next_title))
        return "\n".join(parts).strip()

    card_a = compile_render_card(
        host_a_cfg,
        partner_name=name_b,
        situation=_build_sit(lead_role == "host_a", name_b),
        is_first_speaker=(lead_role == "host_a"),
        language=script_lang,
        self_role="host_a",
        include_turn_opener=False,
    )
    card_b = compile_render_card(
        host_b_cfg,
        partner_name=name_a,
        situation=_build_sit(lead_role == "host_b", name_a),
        is_first_speaker=(lead_role == "host_b"),
        language=script_lang,
        self_role="host_b",
        include_turn_opener=False,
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
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Compile seamless mid-chapter continuation cards for multi-leg long chapters (e.g. 120–300 s)."""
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
        if base_sit.strip():
            parts.append(base_sit.strip())
        if not remaining_beats:
            parts.append(deepen)
        return "\n".join(parts).strip()

    common_kwargs = {
        "director_tweak": eff_tweak,
        "language": script_lang,
        "beats": list(remaining_beats),
        "chapter_index": scene_index,
        "chapter_count": len(scenes),
        "chapter_title": str(scene.get("title") or scene.get("scene_id") or ""),
        "next_chapter_title": next_title,
        "target_duration_s": max(20, int(target_duration_s)),
        "include_turn_opener": True,
        "include_closing": is_final_leg,
    }
    card_a = compile_render_card(
        host_a_cfg,
        partner_name=name_b,
        situation=_sit_for(str(cues.get("situation_a") or "")),
        is_first_speaker=(lead_role == "host_a"),
        self_role="host_a",
        **common_kwargs,
    )
    card_b = compile_render_card(
        host_b_cfg,
        partner_name=name_a,
        situation=_sit_for(str(cues.get("situation_b") or "")),
        is_first_speaker=(lead_role == "host_b"),
        self_role="host_b",
        **common_kwargs,
    )
    return card_a, card_b, script_lang
