"""Real-time two-speaker Haru Conversation Simulator with live runtime persona/topic hot-pivoting."""

from __future__ import annotations

import contextvars

import base64
from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
import queue
import random
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Sequence
import uuid

import numpy as np

from h3_app.audio import pcm
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.podcast.live_mic import LiveMicBuffer
from h3_app.virtual_hosts import store as podcast_avatars

from . import amphion_serving, haru_serving
from .live_scenarios import DEFAULT_LIVE_SCENARIOS, LiveScenarioStore, normalize_live_scenario
from .schema import (
    ANCHOR_SECONDS,
    DEFAULT_GUIDANCE_SCALE,
    FADE_MS,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    PARALLEL_SERVING_BACKENDS,
    PODCAST_LANGUAGE_CODES,
    PREV_TAIL_SECONDS,
    PodcastStore,
    SAMPLE_RATE_NATIVE,
    TIMED_BEAT_BACKENDS,
    archive_current_scene_take,
    reset_take_analysis,
    clamp,
    is_cloud_serving_backend,
    next_scene_id,
    normalize_language_code,
    normalize_scene,
    parse_beat_at_s,
    resolve_project_file,
)
from .speakers import (
    chain_reference_samples,
    compile_render_card,
    detect_language_code,
    equal_power_gains,
    resolve_preset_audio,
    resolve_preset_transcript,
    resolve_project_language,
    rms,
)

LIVE_CROSSFADE_MS = 30
LIVE_ANCHOR_SECONDS = 12.0  # shorter anchor on live hot-pivots cuts audio prefill latency nearly 2×
LIVE_MAX_DURATION_S = 7200  # 2-hour safety cap (KV cache rolls over seamlessly before max_model_len)
LIVE_RING_FRAMES = 120  # ~16.0 s rolling audio ring so both hosts keep their 3.5 s voiced tail while listening
LIVE_TRANSCRIPT_HISTORY = 12  # recent utterance fragments injected on hot-pivot & rollover
LIVE_FRAME_PERIOD_S = FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)  # 0.13333 s (7.5 Hz)
LIVE_MP3_BITRATE_KBPS = 96
LIVE_PIVOT_PAUSE_TICKS = 2  # ~267 ms consecutive mutual silence before firing an "On Next Pause" pivot
LIVE_PIVOT_MAX_WAIT_TICKS = 38  # ~5.0 s max wait so hosts finish their sentence instead of getting chopped mid-word
# Proactively roll over KV sessions before stock max_model_len (32,768 tokens ≈ 72 min at 7.5 Hz).
# Reactive recovery in run() also handles smaller custom/legacy max_model_len servers seamlessly.
LIVE_ROLLOVER_SOFT_TICKS = 22500  # ~50.0 min: roll over on the next natural pause
LIVE_ROLLOVER_HARD_TICKS = 24750  # ~55.0 min: force seamless rollover with ~8,000 tokens headroom
LIVE_AMPHION_BEAT_INTERVAL_S = 22.0  # default auto-timed beat cadence in Live Studio for AmphionLive


def live_rollover_ticks_for_context(max_model_len: int | None) -> tuple[int, int]:
    """Scale proactive Live Studio KV rollover thresholds to the active Haru ``max_model_len``."""
    ctx = int(max_model_len or 32768)
    if ctx == 32768:
        return (LIVE_ROLLOVER_SOFT_TICKS, LIVE_ROLLOVER_HARD_TICKS)
    # Reserve enough tokens for system prompt + 12 s reference audio anchor + safety margin.
    headroom = min(8018, max(2048, int(round(ctx * 0.245))))
    hard = max(900, ctx - headroom)
    soft_margin = min(2250, max(450, int(round(hard * 0.10))))
    soft = max(600, hard - soft_margin)
    return (soft, hard)
LIVE_TEMPERATURE = 0.80  # richer live spontaneity (haru_vllm fixes repetition_penalty=1.0 internally)
LIVE_ANTI_LOOP_TEMPERATURE = 0.86
LIVE_TOP_K = 40
LIVE_TOP_P = 0.92
LIVE_ANTI_LOOP_COOLDOWN_TICKS = 340  # ~45 s minimum spacing between automatic fresh-angle nudges
LIVE_MONOLOGUE_WINDOW_TICKS = 340  # ~45 s window before checking for true one-sided monologue
LIVE_MONOLOGUE_DOMINANT_TICKS = 225  # ~30 s of speech by one host while the other stays quiet
LIVE_MONOLOGUE_QUIET_MAX_TICKS = 10  # <= ~1.3 s of activity from the quiet host
LIVE_FLUSH_QUIET_TICKS = 3  # ~400 ms pause before flushing an unfinished clause without sentence punctuation

_NORM_UTT_RE = re.compile(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_SENTENCE_END_RE = re.compile(r"[.!?。！？…]['\"”’」』)）]*\s*$")

_LIVE_CONTINUATION_RULES: dict[str, str] = {
    "en": "MID-CONVERSATION CONTINUATION ({elapsed} on air): You are already mid-conversation—pick up seamlessly from the latest exchange below without restarting or re-introducing the show.",
    "zh": "直播中段无缝衔接（已直播 {elapsed}）：你们已经在对谈中段，请紧接下面的最新对话自然往下聊，无需重新开场或问候听众。",
    "ja": "会話継続（経過 {elapsed}）：すでにライブ会話の途中です。直前の発言からそのまま自然に続けてください（挨拶や番組紹介は不要です）。",
    "ko": "대화 이어가기 ({elapsed} 경과): 이미 생방송 대화 중간입니다. 직전 발언에서 자연스럽게 바로 이어가세요.",
    "es": "Continuidad en vivo ({elapsed} transcurridos): Ya están en medio de la charla—continúen con fluidez desde la última frase sin reiniciar.",
    "fr": "Continuité en direct ({elapsed} écoulées) : Vous êtes déjà au milieu de l'échange — enchaînez directement après la dernière réplique sans recommencer.",
    "de": "Live-Fortsetzung ({elapsed} vergangen): Ihr seid mitten im Gespräch—knüpft direkt am letzten Satz an, ohne neu zu beginnen.",
    "pt": "Continuidade ao vivo ({elapsed} decorridos): Vocês já estão no meio da conversa—sigam direto da última fala sem recomeçar.",
    "ru": "Продолжение эфира (прошло {elapsed}): Вы уже в середине живого разговора — продолжайте прямо с последней реплики, не начиная заново.",
}

_LIVE_PIVOT_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "covered": "Already covered earlier (move past these): {joined}.",
        "topic": "Topic: {topic}",
        "topic_ongoing": "Ongoing topic: {topic}",
        "topic_segue": 'Live topic shift ("{prev}" → "{topic}"): bounce off the last remark and smoothly steer into "{topic}".',
        "bg": "Background: {bg}",
        "bg_updated": "Updated background & facts: {bg}",
        "twist": "New development right now: {twist}",
        "persona_shift": "Updated live stance starting right now (embody naturally): {persona}",
        "lead_beats": "Next line: jump straight off the last remark in 1–3 sentences to launch Beat 1, then leave space for {partner}.",
        "lead_segue": 'Next line: bounce off the last remark and segue smoothly into "{topic}" in 1–3 sentences, then toss it to {partner}.',
        "lead_continue": "Next line: respond straight off the last remark incorporating the latest update in 1–3 crisp sentences, then let {partner} reply.",
        "follow_continue": "Next turn: pause a beat so {partner} bridges off the last remark, then react directly to {partner}.",
        "anti_lead": "Jump in right now with 1–3 crisp sentences to shift momentum, then leave space for {partner}.",
        "anti_follow": "Let {partner} jump in first, then reply concisely to keep lively back-and-forth.",
    },
    "zh": {
        "covered": "前面已经聊过的内容（直接往下推进）：{joined}。",
        "topic": "当前主题：{topic}",
        "topic_ongoing": "正在进行的主题：{topic}",
        "topic_segue": "实时换题（从「{prev}」过渡到「{topic}」）：顺着刚才那句话自然接梗，丝滑把话题引向「{topic}」。",
        "bg": "背景信息：{bg}",
        "bg_updated": "最新更新的背景信息与事实：{bg}",
        "twist": "刚刚发生的新变化/导演提示：{twist}",
        "persona_shift": "你此刻实时更新的人物状态/立场（自然体现）：{persona}",
        "lead_beats": "下一句：直接承接刚才的话用 1–3 句自然开启第 1 个引导节拍，把话头留给{partner}。",
        "lead_segue": "下一句：顺着刚才的尾音用 1–3 句自然把话题引向「{topic}」，然后抛给{partner}。",
        "lead_continue": "下一句：直接顺着刚才最后一句往下聊并带出最新更新（1–3 句），留给{partner}回应。",
        "follow_continue": "接下来：先让{partner}承接刚才那句话并引出最新变化，你听完立刻自然接梗互动。",
        "anti_lead": "现在由你立刻用 1–3 句简短回应打破刚才的节奏，把球抛给{partner}。",
        "anti_follow": "先让{partner}先开口回应，听完后立刻简短接梗，保持一来一回的节奏。",
    },
    "ja": {
        "covered": "すでに話した内容（次に進めてください）：{joined}。",
        "topic": "テーマ：{topic}",
        "topic_ongoing": "進行中のテーマ：{topic}",
        "topic_segue": "ライブ話題転換（「{prev}」→「{topic}」）：直前の発言を受けて自然に「{topic}」へ繋げてください。",
        "bg": "背景情報：{bg}",
        "bg_updated": "更新された背景情報と事実：{bg}",
        "twist": "いま起きた新展開・ディレクター指示：{twist}",
        "persona_shift": "いま更新されたあなたのスタンス（自然に反映）：{persona}",
        "lead_beats": "次のひとこと：直前の発言から1〜3文で自然にビート1へ入り、{partner}にパスしてください。",
        "lead_segue": "次のひとこと：直前の発言を受けて1〜3文で自然に「{topic}」へ話題を移し、{partner}に振ってください。",
        "lead_continue": "次のひとこと：直前の発言からそのまま最新の内容を1〜3文で織り交ぜ、{partner}に返してもらってください。",
        "follow_continue": "次のターン：まず{partner}が直前の発言から繋ぐのを聞き、すぐ自然に反応してください。",
        "anti_lead": "ここで1〜3文のテンポよい返答で流れを変え、{partner}へパスしてください。",
        "anti_follow": "まず{partner}に口火を切ってもらい、すぐ短く返して掛け合いを弾ませてください。",
    },
    "ko": {
        "covered": "이미 다룬 내용(다음으로 넘어가세요): {joined}.",
        "topic": "주제: {topic}",
        "topic_ongoing": "진행 중인 주제: {topic}",
        "topic_segue": '실시간 주제 전환("{prev}" → "{topic}"): 직전 발언을 받아 자연스럽게 "{topic}"으로 넘어가세요.',
        "bg": "배경 정보: {bg}",
        "bg_updated": "새로 업데이트된 배경 및 사실: {bg}",
        "twist": "방금 생긴 새 전개/디렉터 힌트: {twist}",
        "persona_shift": "지금 업데이트된 당신의 태도(자연스럽게 반영): {persona}",
        "lead_beats": "다음 한마디: 직전 발언에서 1–3문장으로 자연스럽게 1번 비트를 열고 {partner}에게 넘기세요.",
        "lead_segue": '다음 한마디: 직전 발언을 받아 1–3문장으로 "{topic}"으로 매끄럽게 전환한 뒤 {partner}에게 넘기세요.',
        "lead_continue": "다음 한마디: 직전 발언에서 이어서 새 업데이트를 1–3문장으로 자연스럽게 풀어내고 {partner}의 반응을 받으세요.",
        "follow_continue": "다음 턴: {partner}가 직전 발언을 이어가도록 잠깐 듣고 바로 자연스럽게 반응하세요.",
        "anti_lead": "지금 1–3문장으로 경쾌하게 흐름을 바꾼 뒤 {partner}에게 넘기세요.",
        "anti_follow": "{partner}가 먼저 흐름을 열면 짧고 자연스럽게 맞받아치세요.",
    },
    "es": {
        "covered": "Ya comentado antes (sigan adelante): {joined}.",
        "topic": "Tema: {topic}",
        "topic_ongoing": "Tema en curso: {topic}",
        "topic_segue": 'Cambio de tema en vivo ("{prev}" → "{topic}"): enlaza desde la última frase y lleva la charla hacia "{topic}".',
        "bg": "Contexto: {bg}",
        "bg_updated": "Contexto y datos actualizados: {bg}",
        "twist": "Nuevo giro ahora mismo: {twist}",
        "persona_shift": "Tu actitud actualizada desde ahora (incorpórala con naturalidad): {persona}",
        "lead_beats": "Siguiente intervención: responde directo a la última frase en 1–3 frases para abrir el punto 1 y da paso a {partner}.",
        "lead_segue": 'Siguiente intervención: enlaza con la última frase y gira hacia "{topic}" en 1–3 frases, luego pasa a {partner}.',
        "lead_continue": "Siguiente intervención: sigue directo desde la última frase integrando la novedad en 1–3 frases y deja responder a {partner}.",
        "follow_continue": "Siguiente turno: deja que {partner} enlace desde la última frase y reacciona al instante.",
        "anti_lead": "Interviene ahora en 1–3 frases ágiles para cambiar el ritmo y da espacio a {partner}.",
        "anti_follow": "Deja que {partner} tome la iniciativa y responde con agilidad.",
    },
    "fr": {
        "covered": "Déjà abordé plus tôt (avancez) : {joined}.",
        "topic": "Sujet : {topic}",
        "topic_ongoing": "Sujet en cours : {topic}",
        "topic_segue": "Transition en direct (« {prev} » → « {topic} ») : rebondissez sur la dernière réplique pour amener « {topic} ».",
        "bg": "Contexte : {bg}",
        "bg_updated": "Contexte et faits mis à jour : {bg}",
        "twist": "Nouveau rebondissement : {twist}",
        "persona_shift": "Votre posture mise à jour dès maintenant (incarnez-la naturellement) : {persona}",
        "lead_beats": "Prochaine réplique : rebondissez sur la dernière phrase en 1–3 phrases pour lancer le point 1, puis laissez {partner} répondre.",
        "lead_segue": "Prochaine réplique : enchaînez depuis la dernière phrase vers « {topic} » en 1–3 phrases, puis passez la parole à {partner}.",
        "lead_continue": "Prochaine réplique : poursuivez directement en intégrant la nouveauté en 1–3 phrases, puis laissez {partner} réagir.",
        "follow_continue": "Prochain tour : laissez {partner} faire le lien depuis la dernière phrase, puis réagissez aussitôt.",
        "anti_lead": "Prenez la parole en 1–3 phrases vives pour relancer l'échange, puis laissez place à {partner}.",
        "anti_follow": "Laissez {partner} relancer puis répondez brièvement avec naturel.",
    },
    "de": {
        "covered": "Bereits besprochen (weitergehen): {joined}.",
        "topic": "Thema: {topic}",
        "topic_ongoing": "Laufendes Thema: {topic}",
        "topic_segue": "Live-Themenwechsel („{prev}“ → „{topic}“): knüpfe am letzten Satz an und leite locker zu „{topic}“ über.",
        "bg": "Hintergrund: {bg}",
        "bg_updated": "Aktualisierter Hintergrund & Fakten: {bg}",
        "twist": "Neue Wendung gerade jetzt: {twist}",
        "persona_shift": "Deine aktualisierte Haltung ab sofort (natürlich verkörpern): {persona}",
        "lead_beats": "Nächster Beitrag: knüpfe in 1–3 Sätzen direkt an den letzten Satz an, starte Punkt 1 und gib an {partner} weiter.",
        "lead_segue": "Nächster Beitrag: greife den letzten Satz auf, leite in 1–3 Sätzen zu „{topic}“ über und gib an {partner} weiter.",
        "lead_continue": "Nächster Beitrag: mache direkt nach dem letzten Satz mit dem neuen Impuls in 1–3 Sätzen weiter und lass {partner} antworten.",
        "follow_continue": "Nächster Zug: lass {partner} kurz anknüpfen und reagiere dann direkt darauf.",
        "anti_lead": "Steig jetzt mit 1–3 knackigen Sätzen ein, um Schwung zu bringen, und gib an {partner} weiter.",
        "anti_follow": "Lass {partner} kurz vorlegen und antworte dann schlagfertig.",
    },
    "pt": {
        "covered": "Já comentado antes (sigam em frente): {joined}.",
        "topic": "Tema: {topic}",
        "topic_ongoing": "Tema em andamento: {topic}",
        "topic_segue": 'Mudança de tema ao vivo ("{prev}" → "{topic}"): conecte com a última fala e leve a conversa para "{topic}".',
        "bg": "Contexto: {bg}",
        "bg_updated": "Contexto e fatos atualizados: {bg}",
        "twist": "Nova virada agora: {twist}",
        "persona_shift": "Sua postura atualizada a partir de agora (incorpore naturalmente): {persona}",
        "lead_beats": "Próxima fala: responda direto à última frase em 1–3 frases para abrir o ponto 1 e dê espaço a {partner}.",
        "lead_segue": 'Próxima fala: pegue o gancho da última frase e conduza para "{topic}" em 1–3 frases, passando a bola para {partner}.',
        "lead_continue": "Próxima fala: siga direto da última frase trazendo a novidade em 1–3 frases e deixe {partner} responder.",
        "follow_continue": "Próximo turno: deixe {partner} fazer a ponte a partir da última fala e reaja na sequência.",
        "anti_lead": "Entre agora com 1–3 frases ágeis para renovar o ritmo e dê espaço a {partner}.",
        "anti_follow": "Deixe {partner} puxar primeiro e responda de forma ágil.",
    },
    "ru": {
        "covered": "Уже обсудили ранее (двигайтесь дальше): {joined}.",
        "topic": "Тема: {topic}",
        "topic_ongoing": "Текущая тема: {topic}",
        "topic_segue": "Смена темы в эфире («{prev}» → «{topic}»): оттолкнитесь от последней реплики и плавно перейдите к «{topic}».",
        "bg": "Контекст: {bg}",
        "bg_updated": "Обновлённый контекст и факты: {bg}",
        "twist": "Новый поворот прямо сейчас: {twist}",
        "persona_shift": "Ваш обновлённый настрой с этого момента (проявите естественно): {persona}",
        "lead_beats": "Следующая реплика: оттолкнитесь от последней фразы в 1–3 предложениях, открыв шаг 1, и передайте слово {partner}.",
        "lead_segue": "Следующая реплика: подхватите последнюю фразу, плавно перейдите к «{topic}» за 1–3 предложения и передайте {partner}.",
        "lead_continue": "Следующая реплика: продолжите прямо от последней фразы, вплетая обновление в 1–3 фразах, и дайте ответить {partner}.",
        "follow_continue": "Следующий ход: дайте {partner} подхватить разговор, затем сразу живо отреагируйте.",
        "anti_lead": "Включитесь сейчас 1–3 короткими фразами, чтобы сменить ритм, и оставьте место для {partner}.",
        "anti_follow": "Дайте {partner} начать первым, затем коротко и живо откликнитесь.",
    },
}


def _live_str(lang: str, key: str) -> str:
    tbl = _LIVE_PIVOT_STRINGS.get(lang) or _LIVE_PIVOT_STRINGS["en"]
    return tbl.get(key) or _LIVE_PIVOT_STRINGS["en"][key]

_LIVE_SELF_TAGS: dict[str, str] = {
    "en": "YOU",
    "zh": "你",
    "ja": "あなた",
    "ko": "당신",
    "es": "TÚ",
    "fr": "VOUS",
    "de": "DU",
    "pt": "VOCÊ",
    "ru": "ВЫ",
}

_LIVE_BEATS_HEADERS: dict[str, str] = {
    "en": (
        "Guided live beats to perform next in order (bridge straight from the latest exchange into Beat 1, "
        "react naturally to each beat, then keep the live conversation flowing—do NOT sign off unless a beat asks to wrap up):"
    ),
    "zh": (
        "接下来按顺序演出的实时引导节拍（请直接顺着刚才最后一句切入第 1 个节拍，依次自然互动推进，"
        "演完后继续顺畅聊下去——除非节拍明确要求收尾，否则不要结束节目）："
    ),
    "ja": (
        "次に順番に演じるライブ進行ビート（直前の発言からそのまま1つ目へ繋げ、順番に自然に反応し、"
        "その後も番組を終わらせず会話を続けてください）："
    ),
    "ko": (
        "다음에 순서대로 진행할 라이브 가이드 비트 (방금 대화에서 바로 1번 비트로 자연스럽게 이어가고, "
        "순서대로 반응한 뒤 마무리 지시가 없다면 방송을 끝내지 말고 대화를 계속 이어가세요):"
    ),
    "es": (
        "Guía de puntos en vivo a desarrollar en orden (enlaza directo desde la última frase al punto 1, "
        "reacciona con naturalidad y sigue la charla sin cerrar el programa salvo que un punto lo pida):"
    ),
    "fr": (
        "Temps forts en direct à enchaîner dans l'ordre (enchaînez directement depuis la dernière réplique vers le point 1, "
        "réagissez naturellement puis poursuivez l'échange sans clore l'émission sauf consigne explicite) :"
    ),
    "de": (
        "Geführte Live-Beats in Reihenfolge (knüpfe direkt an den letzten Satz an, spiele jeden Beat natürlich durch "
        "und führe das Gespräch danach locker weiter, ohne die Sendung zu beenden):"
    ),
    "pt": (
        "Tópicos guiados ao vivo em ordem (conecte direto da última fala ao ponto 1, reaja naturalmente "
        "e continue a conversa sem encerrar o programa, a menos que um tópico peça encerramento):"
    ),
    "ru": (
        "Живые опорные шаги по порядку (переходите к шагу 1 прямо от последней реплики, естественно отыграйте каждый шаг "
        "и продолжайте беседу, не прощаясь со слушателями, если шаг не просит завершить эфир):"
    ),
}

def normalize_live_beats(raw: Any) -> list[dict[str, Any]]:
    """Normalize ordered live speaker beats (`speaker`, optional `cue`, `text`, optional `at_s`)."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        spk_raw = str(item.get("speaker") or "host_a").strip().lower()
        spk = "host_b" if spk_raw in {"host_b", "b", "speaker_b"} else "host_a"
        cue = " ".join(str(item.get("cue") or item.get("intent") or "").split()).strip()[:160]
        text = " ".join(str(item.get("text") or "").split()).strip()[:500]
        if not text and not cue:
            continue
        entry: dict[str, Any] = {"speaker": spk, "cue": cue, "text": text or cue}
        at_s = parse_beat_at_s(item.get("at_s"))
        if at_s is not None:
            entry["at_s"] = at_s
        out.append(entry)
        if len(out) >= 16:
            break
    return out


def _format_live_beats(
    beats: Sequence[dict[str, str]],
    *,
    self_role: str,
    lang: str,
    partner_name: str,
    asymmetric: bool = True,
) -> str:
    if not beats:
        return ""
    self_tag = _LIVE_SELF_TAGS.get(lang, "YOU")
    lines: list[str] = []
    for idx, beat in enumerate(beats, start=1):
        txt = str(beat.get("text") or "").strip()
        cue = str(beat.get("cue") or "").strip()
        if not txt and not cue:
            continue
        spk = str(beat.get("speaker") or "host_a").strip().lower()
        is_self = spk == self_role
        who = self_tag if is_self else partner_name
        header = f"{who} · {cue}" if cue else who
        if asymmetric and (not is_self) and cue:
            lines.append(f"{idx}. [{header}]")
        else:
            lines.append(f"{idx}. [{header}] {txt or cue}")
    if not lines:
        return ""
    header = _LIVE_BEATS_HEADERS.get(lang, _LIVE_BEATS_HEADERS["en"])
    return header + "\n" + "\n".join(lines)

_LIVE_ANTI_LOOP_RULES: dict[str, str] = {
    "en": (
        "Conversation pacing rule: Keep turns snappy (1–3 sentences at a time) so both hosts trade the mic naturally—never monologue "
        "and never repeat points, examples, or polite agreement phrases either of you already said. "
        "Every turn must add a fresh angle, concrete example, follow-up question, or playful challenge."
    ),
    "zh": (
        "对话推进要求：每次发言保持简短自然（1–3 句），轮流接话，绝不要一个人长篇独白，也不要重复刚刚说过的观点、例子或附和套话；"
        "每次开口都要推进话题，带来新角度、具体案例、反问或轻松的吐槽。"
    ),
    "ja": (
        "会話ルール：すでに出た意見や相づちのフレーズを繰り返さず、毎回新しい視点・具体例・質問・ツッコミで会話を前に進めてください。"
    ),
    "ko": (
        "대화 규칙: 이미 말한 의견이나 맞장구를 반복하지 말고, 매 턴마다 새로운 관점, 구체적인 사례, 질문 또는 유쾌한 반론으로 대화를 발전시키세요."
    ),
    "es": (
        "Regla de ritmo: Avanza siempre la conversación—no repitas ideas ni frases de acuerdo. Aporta en cada turno un ángulo nuevo, ejemplo concreto o pregunta."
    ),
    "fr": (
        "Règle de rythme : Faites avancer l'échange sans répéter les mêmes idées ou formules d'accord. Apportez chaque fois un angle neuf, un exemple concret ou une relance."
    ),
    "de": (
        "Gesprächsregel: Wiederhole keine bereits genannten Punkte oder Floskeln. Bring in jedem Beitrag einen neuen Blickwinkel, ein konkretes Beispiel oder eine Rückfrage ein."
    ),
    "pt": (
        "Regra de ritmo: Faça a conversa avançar sem repetir argumentos ou concordâncias. Traga em cada fala um novo ângulo, exemplo concreto ou provocação bem-humorada."
    ),
    "ru": (
        "Правило беседы: Двигайте разговор вперёд — не повторяйте уже сказанные мысли и шаблонные согласия. В каждой реплике добавляйте новый ракурс, конкретный пример или вопрос."
    ),
}

_LIVE_ANTI_LOOP_NUDGES: dict[str, tuple[str, ...]] = {
    "en": (
        "Break out of agreement: play devil's advocate against the last point and bring up a concrete counterexample neither of you has mentioned yet.",
        "Shift gears to a fresh angle: ask a surprising 'what if' question or share a vivid real-world story that takes this topic somewhere new.",
        "Stop summarizing the same takeaway—zoom into a specific practical dilemma or funny edge case and debate what would actually happen.",
        "Move the conversation forward to the next chapter of this topic: what unexpected consequence happens five years from now?",
    ),
    "zh": (
        "立刻打破原地打转：反驳刚才的共识，举一个你们还没提过的具体反例或现实案例，把讨论带向新方向。",
        "切换一个全新的角度：抛一个出人意料的假设性问题，或者讲一个生动具体的生活/行业故事，不要再复述刚才的结论。",
        "别再互相附和总结了——聚焦到一个具体棘手的现实矛盾或搞笑的极端情况，直接展开交锋。",
        "把话题往前推进一大步：聊聊这件事五年后最意想不到的连锁反应，提出一个让搭档意外的新观点。",
    ),
    "ja": (
        "同じ話の繰り返しを打破してください：今の意見にあえて反論し、まだ出ていない具体的な実例で新しい展開を作りましょう。",
        "視点を大きく切り替えてください：意外な「もしも」の質問や具体的な体験談を出して、話題を前に進めてください。",
    ),
    "ko": (
        "반복을 깨세요: 방금 합의한 내용에 유쾌하게 반론을 제기하고, 아직 나오지 않은 구체적인 사례로 새 국면을 열어 보세요.",
        "새로운 각도로 전환하세요: 예상치 못한 가정이나 생생한 실제 사례를 던져 대화를 다음 단계로 이끌어 보세요.",
    ),
    "es": (
        "Rompe la repetición: haz de abogado del diablo frente al último punto y aporta un contraejemplo concreto que aún no hayan mencionado.",
        "Cambia de enfoque: lanza una pregunta inesperada de 'qué pasaría si' o una historia real concreta que lleve el tema más lejos.",
    ),
    "fr": (
        "Brisez la répétition : jouez l'avocat du diable sur le dernier point et apportez un contre-exemple concret encore inédit.",
        "Changez d'angle : posez une question inattendue ou partagez une anecdote réelle qui relance vraiment la discussion.",
    ),
    "de": (
        "Brich aus der Wiederholung aus: spiel den Advocatus Diaboli zum letzten Punkt und bring ein konkretes Gegenbeispiel ein.",
        "Wechsle die Perspektive: stell eine überraschende Was-wäre-wenn-Frage oder erzähl ein lebendiges Praxisbeispiel.",
    ),
    "pt": (
        "Quebre a repetição: faça o papel de advogado do diabo contra o último ponto e traga um contraexemplo concreto ainda inédito.",
        "Mude de ângulo: faça uma pergunta inesperada ou conte uma história real concreta que leve a conversa para frente.",
    ),
    "ru": (
        "Сломайте повтор: выступите оппонентом к последней мысли и приведите конкретный контрпример, которого ещё не было.",
        "Смените ракурс: задайте неожиданный вопрос «а что если» или расскажите живой реальный случай, чтобы продвинуть беседу.",
    ),
}


def _normalize_utterance(text: str) -> str:
    return _NORM_UTT_RE.sub("", str(text or "").casefold())


def _char_ngrams(norm: str, n: int = 4) -> set[str]:
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def _is_substantive_utterance(norm: str) -> bool:
    """Ignore brief backchannels/agreements so normal live reactions never trigger false-positive loops."""
    cjk_n = len(_CJK_CHAR_RE.findall(norm))
    if cjk_n >= 10:
        return True
    return len(norm) >= 18


def detect_repetition_loop(utterances: Sequence[tuple[str, str]]) -> str | None:
    """Detect genuine repetitive self-loops or cross-host echo spirals across recent live utterances.

    Returns a short snippet of the repeated phrase when a clear loop is detected, else ``None``.
    """
    substantive: list[tuple[str, str, str]] = []
    for who, raw in utterances:
        norm = _normalize_utterance(raw)
        if _is_substantive_utterance(norm):
            substantive.append((who, raw.strip(), norm))
    if len(substantive) < 3:
        return None

    window = substantive[-7:]
    latest_who, latest_raw, latest_norm = window[-1]
    latest_grams = _char_ngrams(latest_norm, 4)

    similar_hits = 0
    for prev_who, _prev_raw, prev_norm in window[:-1]:
        ratio = SequenceMatcher(None, latest_norm, prev_norm, autojunk=False).ratio()
        prev_grams = _char_ngrams(prev_norm, 4)
        # Use symmetric Dice similarity so a short fragment inside a long monologue never false-positives.
        dice = (
            (2.0 * len(latest_grams & prev_grams)) / float(len(latest_grams) + len(prev_grams))
            if latest_grams and prev_grams
            else 0.0
        )
        same_speaker = prev_who == latest_who
        # Direct strong repeat (same host repeating themselves or very close cross-host echo).
        if (same_speaker and (ratio >= 0.70 or dice >= 0.70)) or ratio >= 0.78 or dice >= 0.78:
            return latest_raw[:120]
        if ratio >= 0.56 or dice >= 0.56:
            similar_hits += 1

    # Repeated paraphrasing loop across 3+ recent turns.
    if similar_hits >= 3:
        return latest_raw[:120]

    # Polite stagnation check: last 4 substantive turns all heavily overlapping with each other.
    if len(window) >= 4:
        tail4 = window[-4:]
        pair_sims: list[float] = []
        for i in range(len(tail4)):
            for j in range(i + 1, len(tail4)):
                pair_sims.append(SequenceMatcher(None, tail4[i][2], tail4[j][2], autojunk=False).ratio())
        if pair_sims and (sum(pair_sims) / len(pair_sims)) >= 0.58:
            return latest_raw[:120]
    return None


_LANGUAGE_SWITCH_CUES: dict[str, str] = {
    "en": "Starting right now, switch completely to natural English to continue the conversation. Do not speak the previous language.",
    "zh": "从现在开始，请立刻完全切换为自然流畅的中文继续刚才的对话，不要再使用之前的语言。",
    "ja": "今すぐ自然な日本語に完全に切り替えて、先ほどの会話を続けてください。前の言語は使わないでください。",
    "ko": "지금부터 자연스러운 한국어로 완전히 전환해서 방금 대화를 이어가세요. 이전 언어는 사용하지 마세요.",
    "es": "A partir de este momento, cambia completamente al español natural para continuar la conversación.",
    "fr": "À partir de maintenant, passez entièrement au français naturel pour poursuivre la conversation.",
    "de": "Wechsle ab sofort vollständig in natürliches Deutsch, um das Gespräch fortzusetzen.",
    "pt": "A partir de agora, mude completamente para o português natural para continuar a conversa.",
    "ru": "Прямо сейчас полностью перейдите на естественный русский язык, чтобы продолжить разговор.",
}


def float_to_pcm16_b64(frame: np.ndarray) -> str:
    clipped = np.clip(np.asarray(frame, dtype=np.float32).reshape(-1), -1.0, 1.0)
    raw = (clipped * 32767.0).astype("<i2").tobytes()
    return base64.b64encode(raw).decode("ascii")


class LiveMp3Encoder:
    """Persistent low-latency FFmpeg (`libmp3lame`) pipe encoding stereo 24 kHz PCM16 into continuous MP3 frames."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE_NATIVE,
        bitrate_kbps: int = LIVE_MP3_BITRATE_KBPS,
        on_chunk: Callable[[bytes], None],
    ) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise FileNotFoundError("ffmpeg executable not found on PATH.")
        self.sample_rate = int(sample_rate)
        self.bitrate_kbps = max(48, min(192, int(bitrate_kbps)))
        self._on_chunk = on_chunk
        self._closed = False
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-probesize",
                "32",
                "-analyzeduration",
                "0",
                "-fflags",
                "+nobuffer",
                "-f",
                "s16le",
                "-ar",
                str(self.sample_rate),
                "-ac",
                "2",
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-b:a",
                f"{self.bitrate_kbps}k",
                "-reservoir",
                "0",
                "-write_xing",
                "0",
                "-id3v2_version",
                "0",
                "-flush_packets",
                "1",
                "-avioflags",
                "direct",
                "-f",
                "mp3",
                "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._reader = threading.Thread(target=self._read_loop, name="podcast-live-mp3", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            return
        try:
            while True:
                data = stdout.read(2048)
                if not data:
                    break
                self._on_chunk(data)
        except Exception:
            pass
        finally:
            try:
                stdout.close()
            except Exception:
                pass

    def write_stereo_float(self, left: np.ndarray, right: np.ndarray) -> None:
        with self._lock:
            if self._closed or self._proc.stdin is None:
                return
            l_arr = np.asarray(left, dtype=np.float32).reshape(-1)
            r_arr = np.asarray(right, dtype=np.float32).reshape(-1)
            n = max(len(l_arr), len(r_arr))
            if n == 0:
                return
            if len(l_arr) < n:
                l_arr = np.pad(l_arr, (0, n - len(l_arr)))
            if len(r_arr) < n:
                r_arr = np.pad(r_arr, (0, n - len(r_arr)))
            stereo = np.empty((n, 2), dtype=np.float32)
            stereo[:, 0] = np.clip(l_arr, -1.0, 1.0)
            stereo[:, 1] = np.clip(r_arr, -1.0, 1.0)
            pcm16 = (stereo * 32767.0).astype("<i2").tobytes()
            try:
                self._proc.stdin.write(pcm16)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._closed = True

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            stdin = self._proc.stdin
        if stdin is not None:
            try:
                stdin.close()
            except Exception:
                pass
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
        self._reader.join(timeout=2.0)


def build_live_ref_b64(
    preset_wav: Path,
    tail_frames: list[np.ndarray],
    *,
    anchor_seconds: float = ANCHOR_SECONDS,
    tail_seconds: float = PREV_TAIL_SECONDS,
) -> str:
    """Build `[<=20 s Shared Preset Anchor] + [<=3.5 s live voiced tail]` as in-memory base64 PCM16 WAV."""
    recent = np.concatenate(tail_frames) if tail_frames else None
    chained = chain_reference_samples(
        preset_wav,
        recent,
        anchor_seconds=anchor_seconds,
        tail_seconds=tail_seconds,
    )
    return base64.b64encode(pcm.encode_wav(chained, SAMPLE_RATE_NATIVE)).decode("ascii")


@dataclass
class LiveDirection:
    topic: str = ""
    background: str = ""
    relationship: str = ""
    persona_a: str = ""
    persona_b: str = ""
    twist: str = ""
    language: str = ""  # "" / "auto" or explicit Haru language code ("en", "zh", ...)
    first_speaker: str = "host_a"  # "host_a" | "host_b"
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE
    beats: list[dict[str, Any]] = field(default_factory=list)
    explicit_first_speaker: bool = False
    beats_updated: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any], fallback: "LiveDirection | None" = None) -> "LiveDirection":
        base = fallback or cls()
        raw_first = str(data.get("first_speaker") or "").strip().lower()
        first = raw_first if raw_first in {"host_a", "host_b"} else base.first_speaker
        if "first_speaker_explicit" in data:
            explicit_first = bool(data.get("first_speaker_explicit"))
        elif fallback is not None and raw_first in {"host_a", "host_b"}:
            explicit_first = first != base.first_speaker
        else:
            explicit_first = False
        raw_cfg = data.get("guidance_scale")
        cfg = float(raw_cfg) if raw_cfg is not None else base.guidance_scale
        cfg = max(GUIDANCE_RANGE[0], min(GUIDANCE_RANGE[1], cfg))
        raw_lang = data.get("language") if "language" in data else base.language
        lang = normalize_language_code(raw_lang, allow_auto=False, allow_inherit=True)
        topic = str(data.get("topic") if "topic" in data else base.topic).strip()
        if "beats" in data:
            beats = normalize_live_beats(data.get("beats"))
        elif fallback is not None and topic == base.topic:
            beats = [dict(b) for b in base.beats]
        else:
            beats = []
        if "beats_updated" in data:
            beats_updated = bool(data.get("beats_updated"))
        elif fallback is not None:
            beats_updated = bool(beats) and (beats != base.beats or topic != base.topic)
        else:
            beats_updated = bool(beats)
        return cls(
            topic=topic,
            background=str(data.get("background") if "background" in data else base.background).strip(),
            relationship=str(data.get("relationship") if "relationship" in data else base.relationship).strip(),
            persona_a=str(data.get("persona_a") if "persona_a" in data else base.persona_a).strip(),
            persona_b=str(data.get("persona_b") if "persona_b" in data else base.persona_b).strip(),
            twist=str(data.get("twist") if "twist" in data else "").strip(),
            language=lang,
            first_speaker=first,
            guidance_scale=round(cfg, 2),
            beats=beats,
            explicit_first_speaker=explicit_first,
            beats_updated=beats_updated,
        )


@dataclass
class LiveTakeRecord:
    project_id: str
    title: str
    direction: LiveDirection
    frames_a: list[np.ndarray] = field(default_factory=list)
    frames_b: list[np.ndarray] = field(default_factory=list)
    transcript_log: list[dict[str, Any]] = field(default_factory=list)
    pivots: list[dict[str, Any]] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        return len(self.frames_a) * FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)


class LiveSimulatorRunner:
    """Runs two cross-wired `haru_vllm` sessions in real time with seamless runtime hot-pivoting."""

    def __init__(
        self,
        project: dict[str, Any],
        runtime: RuntimeConfig,
        initial: LiveDirection,
        *,
        on_event: Callable[[dict[str, Any]], None],
        on_audio_chunk: Callable[[bytes], None] | None = None,
        audio_mode: str = "mp3",
        bitrate_kbps: int = LIVE_MP3_BITRATE_KBPS,
        vol_a: float = 1.0,
        vol_b: float = 1.0,
        mute_a: bool = False,
        mute_b: bool = False,
        anti_loop: bool = True,
    ) -> None:
        self.project = project
        self.runtime = runtime
        self.direction = initial
        self.on_event = on_event
        self.on_audio_chunk = on_audio_chunk
        self.session_id = uuid.uuid4().hex[:12]
        self.requested_audio_mode = "pcm16" if str(audio_mode).lower() == "pcm16" else "mp3"
        self.bitrate_kbps = max(48, min(192, int(bitrate_kbps)))
        self.anti_loop = bool(anti_loop)
        self._anti_loop_idx = 0

        self.config = haru_serving.HaruServerConfig.from_project(project)
        self.host_a_cfg = dict(project["speakers"]["host_a"])
        self.host_b_cfg = dict(project["speakers"]["host_b"])
        if is_cloud_serving_backend(self.config.backend):
            self.preset_a_path: Path | None = None
            self.preset_b_path: Path | None = None
        else:
            self.preset_a_path = resolve_preset_audio(self.host_a_cfg.get("preset_id") or "", runtime)
            self.preset_b_path = resolve_preset_audio(self.host_b_cfg.get("preset_id") or "", runtime)

        self.pan_a = float(self.host_a_cfg.get("pan", -0.2))
        self.pan_b = float(self.host_b_cfg.get("pan", 0.2))
        self._mix_lock = threading.Lock()
        self.vol_a = max(0.0, min(2.0, float(vol_a)))
        self.vol_b = max(0.0, min(2.0, float(vol_b)))
        self.mute_a = bool(mute_a)
        self.mute_b = bool(mute_b)

        self._sub_lock = threading.Lock()
        self._mp3_subs: set[queue.Queue[bytes | None]] = set()
        self._mp3_eof = False

        self.stop_event = threading.Event()
        self.pivot_queue: queue.Queue[tuple[LiveDirection, bool]] = queue.Queue()
        self.nudge_queue: queue.Queue[str] = queue.Queue()
        self.beat_trigger_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.ring_a: deque[np.ndarray] = deque(maxlen=LIVE_RING_FRAMES)
        self.ring_b: deque[np.ndarray] = deque(maxlen=LIVE_RING_FRAMES)
        self.recent_utterances: deque[tuple[str, str]] = deque(maxlen=LIVE_TRANSCRIPT_HISTORY)
        # Persistent episode memory across swaps/anti-loop so Haru NEVER forgets what was already discussed.
        self.conversation_memory: deque[tuple[str, str]] = deque(maxlen=24)
        self._buf_a = ""
        self._buf_b = ""
        self._quiet_a = 0
        self._quiet_b = 0
        self._active_lang = ""
        self._elapsed_s = 0.0

        self.record = LiveTakeRecord(
            project_id=project["project_id"],
            title=initial.topic or project.get("title") or "Live Conversation",
            direction=initial,
        )
        self._lock = threading.Lock()
        self._pair: Any = None
        self._pace_realtime = True

    def update_mix(
        self,
        *,
        vol_a: float | None = None,
        vol_b: float | None = None,
        mute_a: bool | None = None,
        mute_b: bool | None = None,
    ) -> None:
        with self._mix_lock:
            if vol_a is not None:
                self.vol_a = max(0.0, min(2.0, float(vol_a)))
            if vol_b is not None:
                self.vol_b = max(0.0, min(2.0, float(vol_b)))
            if mute_a is not None:
                self.mute_a = bool(mute_a)
            if mute_b is not None:
                self.mute_b = bool(mute_b)

    def _mix_stereo(self, out_a: np.ndarray, out_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with self._mix_lock:
            ga = 0.0 if self.mute_a else self.vol_a
            gb = 0.0 if self.mute_b else self.vol_b
        la, ra = equal_power_gains(self.pan_a)
        lb, rb = equal_power_gains(self.pan_b)
        n = max(len(out_a), len(out_b))
        a = out_a if len(out_a) == n else np.pad(out_a, (0, n - len(out_a)))
        b = out_b if len(out_b) == n else np.pad(out_b, (0, n - len(out_b)))
        left = np.clip(a * (ga * la) + b * (gb * lb), -1.0, 1.0)
        right = np.clip(a * (ga * ra) + b * (gb * rb), -1.0, 1.0)
        return left, right

    def subscribe_mp3(self) -> queue.Queue[bytes | None]:
        q: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        with self._sub_lock:
            if self._mp3_eof:
                q.put_nowait(None)
            else:
                self._mp3_subs.add(q)
        return q

    def unsubscribe_mp3(self, q: queue.Queue[bytes | None]) -> None:
        with self._sub_lock:
            self._mp3_subs.discard(q)

    def _broadcast_mp3(self, chunk: bytes | None) -> None:
        if chunk is not None and self.on_audio_chunk is not None:
            try:
                self.on_audio_chunk(chunk)
            except Exception:
                pass
        with self._sub_lock:
            if chunk is None:
                self._mp3_eof = True
            subs = list(self._mp3_subs)
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(chunk)
            except queue.Full:
                pass

    def request_pivot(self, patch: dict[str, Any], *, immediate: bool = False) -> None:
        with self._lock:
            next_dir = LiveDirection.from_dict(patch, fallback=self.direction)
        self.pivot_queue.put((next_dir, bool(immediate)))

    def request_fresh_angle(self, custom_nudge: str = "") -> None:
        """Manually queue a seamless fresh-angle / mic-handoff nudge without restarting the show."""
        self.nudge_queue.put(str(custom_nudge or "").strip()[:300])

    def request_beat_trigger(self, beat: dict[str, Any]) -> None:
        """Queue an on-demand mid-call beat injection (`amphion_live` `input.text`, zero WebSocket teardown)."""
        if not isinstance(beat, dict):
            return
        text = str(beat.get("text") or "").strip()[:600]
        cue = str(beat.get("cue") or "").strip()[:240]
        if not text and not cue:
            return
        speaker = "host_b" if str(beat.get("speaker") or "") == "host_b" else "host_a"
        raw_idx = beat.get("index")
        idx = int(raw_idx) if isinstance(raw_idx, int) else None
        self.beat_trigger_queue.put({"speaker": speaker, "text": text, "cue": cue, "index": idx})

    def set_anti_loop(self, enabled: bool) -> None:
        with self._lock:
            self.anti_loop = bool(enabled)

    def stop(self) -> None:
        self.stop_event.set()

    def _flush_speaker(self, role: str) -> bool:
        if role == "host_a":
            text = self._buf_a.strip()
            self._quiet_a = 0
            if not text:
                return False
            name_a = self.host_a_cfg.get("name") or "Alex"
            clipped = text[-200:]
            self.recent_utterances.append((name_a, clipped))
            self.conversation_memory.append((name_a, clipped))
            self._buf_a = ""
            return True
        text = self._buf_b.strip()
        self._quiet_b = 0
        if not text:
            return False
        name_b = self.host_b_cfg.get("name") or "Maya"
        clipped = text[-200:]
        self.recent_utterances.append((name_b, clipped))
        self.conversation_memory.append((name_b, clipped))
        self._buf_b = ""
        return True

    def _flush_utterances(self) -> None:
        self._flush_speaker("host_a")
        self._flush_speaker("host_b")

    def _covered_memory_block(self, lang: str, *, exclude_phrase: str = "") -> str:
        """Summarize earlier non-looped turns so Haru knows what was already discussed and never restarts."""
        self._flush_utterances()
        if not self.conversation_memory:
            return ""
        excl_norm = _normalize_utterance(exclude_phrase)
        picked: list[str] = []
        for who, txt in list(self.conversation_memory)[-10:]:
            norm = _normalize_utterance(txt)
            if excl_norm and norm and SequenceMatcher(None, norm, excl_norm, autojunk=False).ratio() >= 0.65:
                continue
            picked.append(f"{who}: {txt[:120]}")
        if not picked:
            return ""
        joined = " / ".join(picked[-5:])
        return _live_str(lang, "covered").format(joined=joined)

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        secs = max(0, int(round(seconds)))
        mins, rem = divmod(secs, 60)
        return f"{mins}:{rem:02d}"

    def _recent_exchanges(self, limit: int = 6) -> list[tuple[str, str]]:
        self._flush_utterances()
        items = list(self.recent_utterances)[-limit:]
        if len(items) < 2 and self.conversation_memory:
            items = list(self.conversation_memory)[-limit:]
        return items

    def _recent_context_block(self, lang: str) -> tuple[str, tuple[str, str] | None]:
        items = self._recent_exchanges(limit=6)
        if not items:
            return "", None
        latest = items[-1]
        joined = "\n".join(f"{who}: {txt}" for who, txt in items)
        headers = {
            "en": "Just moments ago in this conversation:",
            "zh": "刚才这一刻之前的实时对话：",
            "ja": "直前までの会話：",
            "ko": "방금 직전까지의 대화:",
            "es": "Intercambio justo antes de este momento:",
            "fr": "Échange juste avant cet instant :",
            "de": "Gespräch unmittelbar vor diesem Moment:",
            "pt": "Conversa logo antes deste momento:",
            "ru": "Диалог прямо перед этим моментом:",
        }
        return f"{headers.get(lang, headers['en'])}\n{joined}", latest

    def _resolve_direction_language(self, direction: LiveDirection) -> str:
        if direction.language in PODCAST_LANGUAGE_CODES:
            return direction.language
        beat_probe = "\n".join(f"{b.get('cue', '')} {b.get('text', '')}" for b in direction.beats)
        probe = (
            f"{direction.topic}\n{direction.background}\n{direction.twist}\n"
            f"{direction.persona_a}\n{direction.persona_b}\n{beat_probe}"
        )
        proj_explicit = normalize_language_code(self.project.get("language"), allow_auto=True)
        if proj_explicit in PODCAST_LANGUAGE_CODES:
            return proj_explicit
        return detect_language_code(probe) if probe.strip() else resolve_project_language(self.project)

    @staticmethod
    def _language_switch_cue(lang: str) -> str:
        return _LANGUAGE_SWITCH_CUES.get(lang, _LANGUAGE_SWITCH_CUES["en"])

    def _next_anti_loop_nudge(self, lang: str) -> str:
        pool = _LIVE_ANTI_LOOP_NUDGES.get(lang) or _LIVE_ANTI_LOOP_NUDGES["en"]
        nudge = pool[self._anti_loop_idx % len(pool)]
        self._anti_loop_idx += 1
        return nudge

    @staticmethod
    def _describe_pivot_changes(
        prev_direction: LiveDirection | None,
        direction: LiveDirection,
        *,
        lang_changed: bool = False,
    ) -> list[str]:
        if prev_direction is None:
            return []
        changes: list[str] = []
        if lang_changed:
            changes.append("language")
        if direction.topic and direction.topic != prev_direction.topic:
            changes.append("topic")
        if direction.background != prev_direction.background and direction.background:
            changes.append("background")
        if direction.persona_a != prev_direction.persona_a and direction.persona_a:
            changes.append("persona_a")
        if direction.persona_b != prev_direction.persona_b and direction.persona_b:
            changes.append("persona_b")
        if direction.beats and (direction.beats_updated or direction.beats != prev_direction.beats):
            changes.append("beats")
        if direction.twist and direction.twist != prev_direction.twist:
            changes.append("twist")
        return changes

    def _compile_pair_cards(
        self,
        direction: LiveDirection,
        *,
        include_recent: bool,
        lang_changed: bool = False,
        anti_loop_nudge: str = "",
        avoid_phrase: str = "",
        anti_loop_reason: str = "",
        prev_direction: LiveDirection | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], str]:
        lang = self._resolve_direction_language(direction)

        cfg_a = {**self.host_a_cfg}
        cfg_b = {**self.host_b_cfg}
        if direction.persona_a:
            cfg_a["speaking_style"] = direction.persona_a
        if direction.persona_b:
            cfg_b["speaking_style"] = direction.persona_b

        name_a = cfg_a.get("name") or "Alex"
        name_b = cfg_b.get("name") or "Maya"
        relationship = str(direction.relationship or self.project.get("relationship") or "").strip()

        is_repetition_break = bool(anti_loop_nudge and anti_loop_reason == "repetition")
        is_manual_pivot = bool(include_recent and not anti_loop_nudge and prev_direction is not None)
        recent_block, _latest_utt = (
            self._recent_context_block(lang) if (include_recent and not is_repetition_break) else ("", None)
        )
        covered_block = (
            self._covered_memory_block(lang, exclude_phrase=avoid_phrase)
            if (include_recent and is_repetition_break)
            else ""
        )

        topic_changed = bool(
            is_manual_pivot
            and prev_direction is not None
            and direction.topic
            and prev_direction.topic
            and direction.topic != prev_direction.topic
        )
        bg_changed = bool(
            is_manual_pivot
            and prev_direction is not None
            and direction.background
            and direction.background != prev_direction.background
        )
        persona_a_changed = bool(
            is_manual_pivot
            and prev_direction is not None
            and direction.persona_a
            and direction.persona_a != prev_direction.persona_a
        )
        persona_b_changed = bool(
            is_manual_pivot
            and prev_direction is not None
            and direction.persona_b
            and direction.persona_b != prev_direction.persona_b
        )
        active_beats = direction.beats if (not is_manual_pivot or direction.beats_updated) else []

        sit_parts: list[str] = []
        if include_recent:
            cont_tpl = _LIVE_CONTINUATION_RULES.get(lang, _LIVE_CONTINUATION_RULES["en"])
            sit_parts.append(cont_tpl.format(elapsed=self._format_elapsed(self._elapsed_s)))
            if lang_changed:
                sit_parts.append(self._language_switch_cue(lang))
            if recent_block:
                sit_parts.append(recent_block)
            elif covered_block:
                sit_parts.append(covered_block)

            if topic_changed and prev_direction is not None:
                sit_parts.append(_live_str(lang, "topic_segue").format(prev=prev_direction.topic, topic=direction.topic))
            elif direction.topic:
                sit_parts.append(_live_str(lang, "topic_ongoing").format(topic=direction.topic))

            if direction.background:
                key = "bg_updated" if bg_changed else "bg"
                sit_parts.append(_live_str(lang, key).format(bg=direction.background))
        else:
            sit_parts.append(_LIVE_ANTI_LOOP_RULES.get(lang, _LIVE_ANTI_LOOP_RULES["en"]))
            if direction.topic:
                sit_parts.append(_live_str(lang, "topic").format(topic=direction.topic))
            if direction.background:
                sit_parts.append(_live_str(lang, "bg").format(bg=direction.background))

        if anti_loop_nudge:
            sit_parts.append(anti_loop_nudge)
        if direction.twist:
            sit_parts.append(_live_str(lang, "twist").format(twist=direction.twist))
        if include_recent:
            sit_parts.append(_LIVE_ANTI_LOOP_RULES.get(lang, _LIVE_ANTI_LOOP_RULES["en"]))
        shared_situation = "\n".join(sit_parts).strip()

        def _role_situation(role: str, is_lead: bool, partner: str) -> str:
            parts: list[str] = [shared_situation]
            own_persona = direction.persona_a if role == "host_a" else direction.persona_b
            own_persona_changed = persona_a_changed if role == "host_a" else persona_b_changed
            # Note live persona shifts concisely inside [Situation] (in addition to [Your Persona]).
            if own_persona and own_persona_changed:
                parts.append(_live_str(lang, "persona_shift").format(persona=own_persona))

            beats_block = _format_live_beats(
                active_beats,
                self_role=role,
                lang=lang,
                partner_name=partner,
            )
            if beats_block:
                parts.append(beats_block)

            if anti_loop_nudge:
                cue_key = "anti_lead" if is_lead else "anti_follow"
                parts.append(_live_str(lang, cue_key).format(partner=partner))
            elif include_recent:
                if is_lead:
                    if active_beats:
                        cue = _live_str(lang, "lead_beats").format(partner=partner)
                    elif topic_changed:
                        cue = _live_str(lang, "lead_segue").format(topic=direction.topic, partner=partner)
                    else:
                        cue = _live_str(lang, "lead_continue").format(partner=partner)
                else:
                    cue = _live_str(lang, "follow_continue").format(partner=partner)
                parts.append(cue)

            return "\n".join(p for p in parts if p).strip()

        lead_a = direction.first_speaker == "host_a"
        card_a = compile_render_card(
            cfg_a,
            partner_name=name_b,
            situation=_role_situation("host_a", lead_a, name_b),
            is_first_speaker=lead_a,
            language=lang,
            relationship=relationship,
            include_turn_opener=False,
        )
        card_b = compile_render_card(
            cfg_b,
            partner_name=name_a,
            situation=_role_situation("host_b", not lead_a, name_a),
            is_first_speaker=(not lead_a),
            language=lang,
            relationship=relationship,
            include_turn_opener=False,
        )
        return card_a, card_b, lang

    def _close_pair(self) -> None:
        if self._pair is not None:
            self._pair.close()
            self._pair = None

    def _open_pair(
        self,
        direction: LiveDirection,
        *,
        is_pivot: bool,
        anti_loop_nudge: str = "",
        avoid_phrase: str = "",
        anti_loop_reason: str = "",
        prev_direction: LiveDirection | None = None,
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        """Open (or hot-swap) two cross-wired `haru_vllm` sessions and return frame 0 audio + text."""
        next_lang = self._resolve_direction_language(direction)
        lang_changed = bool(is_pivot and self._active_lang and next_lang != self._active_lang)
        use_amphion_timed = bool(
            self.config.backend in TIMED_BEAT_BACKENDS
            and not is_pivot
            and direction.beats
        )
        compile_dir = (
            LiveDirection(
                topic=direction.topic,
                background=direction.background,
                relationship=direction.relationship,
                persona_a=direction.persona_a,
                persona_b=direction.persona_b,
                twist=direction.twist,
                language=direction.language,
                first_speaker=direction.first_speaker,
                guidance_scale=direction.guidance_scale,
                beats=[],
                beats_updated=False,
            )
            if use_amphion_timed
            else direction
        )
        card_a, card_b, resolved_lang = self._compile_pair_cards(
            compile_dir,
            include_recent=is_pivot,
            lang_changed=lang_changed,
            anti_loop_nudge=anti_loop_nudge,
            avoid_phrase=avoid_phrase,
            anti_loop_reason=anti_loop_reason,
            prev_direction=prev_direction,
        )
        tx_a_ref = resolve_preset_transcript(
            self.host_a_cfg.get("preset_id") or "", self.runtime, fallback=str(self.host_a_cfg.get("preview_text") or "")
        )
        tx_b_ref = resolve_preset_transcript(
            self.host_b_cfg.get("preset_id") or "", self.runtime, fallback=str(self.host_b_cfg.get("preview_text") or "")
        )
        if tx_a_ref:
            card_a["reference_transcript"] = tx_a_ref
        if tx_b_ref:
            card_b["reference_transcript"] = tx_b_ref
        if str(self.host_a_cfg.get("preset_id") or "").lower().startswith("gemini:"):
            card_a["gemini_voice"] = str(self.host_a_cfg.get("preset_id") or "")
        if str(self.host_b_cfg.get("preset_id") or "").lower().startswith("gemini:"):
            card_b["gemini_voice"] = str(self.host_b_cfg.get("preset_id") or "")
        self._active_lang = resolved_lang
        # Only drop the 3.5 s audio tail on language switches or actual repetition loops.
        # Keep the live audio tail on monologue handoffs, rollovers, and manual pivots for seamless continuity!
        is_repetition_break = bool(anti_loop_nudge and anti_loop_reason == "repetition")
        use_tail = is_pivot and not lang_changed and not is_repetition_break
        anchor_sec = LIVE_ANCHOR_SECONDS if is_pivot else ANCHOR_SECONDS
        ref_a_b64 = (
            build_live_ref_b64(
                self.preset_a_path,
                list(self.ring_a) if use_tail else [],
                anchor_seconds=anchor_sec,
            )
            if self.preset_a_path is not None
            else ""
        )
        ref_b_b64 = (
            build_live_ref_b64(
                self.preset_b_path,
                list(self.ring_b) if use_tail else [],
                anchor_seconds=anchor_sec,
            )
            if self.preset_b_path is not None
            else ""
        )

        live_temp = LIVE_ANTI_LOOP_TEMPERATURE if anti_loop_nudge else LIVE_TEMPERATURE
        seed_a = random.randint(1, 2_147_483_000)
        seed_b = (seed_a + random.randint(17, 99991)) % 2_147_483_000 + 1
        eop_a: float | None = None
        eop_b: float | None = None
        if anti_loop_nudge and anti_loop_reason == "monologue":
            if direction.first_speaker == "host_a":
                eop_a, eop_b = 0.16, -0.05
            else:
                eop_a, eop_b = -0.05, 0.16

        open_kwargs: dict[str, Any] = dict(
            card_a=card_a,
            card_b=card_b,
            ref_a_b64=ref_a_b64,
            ref_b_b64=ref_b_b64,
            guidance_scale=compile_dir.guidance_scale,
            speak_first_a=(compile_dir.first_speaker == "host_a"),
            temperature=live_temp,
            top_k=LIVE_TOP_K,
            top_p=LIVE_TOP_P,
            seed_a=seed_a,
            seed_b=seed_b,
            eop_bias_a=eop_a,
            eop_bias_b=eop_b,
            timeout=90.0,
            label_prefix="live",
        )
        if self.config.backend in TIMED_BEAT_BACKENDS:
            open_kwargs["pace_realtime"] = bool(self._pace_realtime)
            if not self._pace_realtime:
                open_kwargs["step_pace_s"] = 0.0
            if use_amphion_timed and amphion_serving.amphion_beat0_uses_kickoff(direction.beats):
                b0 = direction.beats[0]
                b0_is_a = str(b0.get("speaker") or "host_a") != "host_b"
                open_kwargs["speak_first_a"] = b0_is_a
                name_a = str(self.host_a_cfg.get("name") or "Host A").strip()
                name_b = str(self.host_b_cfg.get("name") or "Host B").strip()
                kick = amphion_serving.format_amphion_beat_injection(
                    b0,
                    speaker_name=name_a if b0_is_a else name_b,
                    partner_name=name_b if b0_is_a else name_a,
                    language=resolved_lang,
                )
                if kick:
                    open_kwargs["kickoff_text_override"] = kick

        # When a multi-session backend has >= 4 session slots configured (parallel_scenes >= 2), pre-warm the
        # replacement pair BEFORE closing the old pair to eliminate 1–4 s MP3 starvation on swaps.
        serving_cfg = self.project.get("serving") if isinstance(self.project.get("serving"), dict) else {}
        can_prewarm = (
            is_pivot
            and self._pair is not None
            and self.config.backend in PARALLEL_SERVING_BACKENDS
            and int(serving_cfg.get("parallel_scenes") or 1) >= 2
        )
        if can_prewarm:
            old_pair = self._pair
            try:
                pair, tick0 = haru_serving.open_duplex_pair(self.config, **open_kwargs)
                self._pair = pair
                if old_pair is not None:
                    old_pair.close()
                return tick0.frame_a, tick0.frame_b, tick0.text_a, tick0.text_b
            except Exception:
                # Server may only have 2 session slots; fall back cleanly to close-then-open.
                self._close_pair()
        else:
            self._close_pair()

        pair, tick0 = haru_serving.open_duplex_pair(self.config, **open_kwargs)
        self._pair = pair
        return tick0.frame_a, tick0.frame_b, tick0.text_a, tick0.text_b

    @staticmethod
    def _apply_crossfade(prev_frame: np.ndarray | None, next_frame: np.ndarray) -> np.ndarray:
        if prev_frame is None or len(prev_frame) == 0:
            return next_frame
        n = min(len(prev_frame), len(next_frame), int(round(LIVE_CROSSFADE_MS * SAMPLE_RATE_NATIVE / 1000.0)))
        if n <= 1:
            return next_frame
        out = next_frame.copy()
        fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
        out[:n] = prev_frame[-n:] * (1.0 - fade) + next_frame[:n] * fade
        return out

    def _ingest_utterance_deltas(self, txt_a: str, txt_b: str, rms_a: float, rms_b: float) -> bool:
        """Append incoming transcript deltas and flush on completed sentences or sustained pauses."""
        flushed = False
        for role, buf_attr, quiet_attr, txt, level in (
            ("host_a", "_buf_a", "_quiet_a", txt_a, rms_a),
            ("host_b", "_buf_b", "_quiet_b", txt_b, rms_b),
        ):
            if txt:
                updated = getattr(self, buf_attr) + txt
                setattr(self, buf_attr, updated)
                setattr(self, quiet_attr, 0)
                if len(updated) >= 180:
                    flushed = self._flush_speaker(role) or flushed
            elif level < haru_serving.PAD_RMS_THRESHOLD and getattr(self, buf_attr).strip():
                quiet_run = int(getattr(self, quiet_attr)) + 1
                setattr(self, quiet_attr, quiet_run)
                cur_text = getattr(self, buf_attr).strip()
                # Flush right away on a completed sentence boundary, else wait for a genuine pause (~400 ms)
                # so mid-sentence breaths never chop a single turn into tiny fragments.
                if _SENTENCE_END_RE.search(cur_text) or quiet_run >= LIVE_FLUSH_QUIET_TICKS:
                    flushed = self._flush_speaker(role) or flushed
            else:
                setattr(self, quiet_attr, 0)
        return flushed

    def run(
        self,
        *,
        pace_realtime: bool = True,
        max_ticks: int | None = None,
        rollover_soft_ticks: int | None = None,
        rollover_hard_ticks: int | None = None,
        anti_loop_cooldown_ticks: int = LIVE_ANTI_LOOP_COOLDOWN_TICKS,
        monologue_window_ticks: int = LIVE_MONOLOGUE_WINDOW_TICKS,
        monologue_dominant_ticks: int = LIVE_MONOLOGUE_DOMINANT_TICKS,
        monologue_quiet_max_ticks: int = LIVE_MONOLOGUE_QUIET_MAX_TICKS,
        pivot_max_wait_ticks: int = LIVE_PIVOT_MAX_WAIT_TICKS,
    ) -> LiveTakeRecord:
        """Main synchronous 7.5 Hz live loop (intended to run in a worker thread)."""
        self._pace_realtime = bool(pace_realtime)
        default_soft, default_hard = live_rollover_ticks_for_context(self.config.max_model_len)
        cap_ticks = int(LIVE_MAX_DURATION_S / LIVE_FRAME_PERIOD_S)
        if max_ticks is not None:
            cap_ticks = min(cap_ticks, max_ticks)
        soft_rollover = max(2, int(default_soft if rollover_soft_ticks is None else rollover_soft_ticks))
        hard_rollover = max(soft_rollover, int(default_hard if rollover_hard_ticks is None else rollover_hard_ticks))
        anti_loop_cooldown = max(1, int(anti_loop_cooldown_ticks))
        pivot_max_wait = max(1, int(pivot_max_wait_ticks))
        encoder: LiveMp3Encoder | None = None
        actual_format = "pcm16"
        if self.requested_audio_mode == "mp3":
            try:
                encoder = LiveMp3Encoder(
                    sample_rate=SAMPLE_RATE_NATIVE,
                    bitrate_kbps=self.bitrate_kbps,
                    on_chunk=self._broadcast_mp3,
                )
                actual_format = "mp3"
            except Exception as exc:
                print(f"[podcast:live] FFmpeg MP3 encoder unavailable, falling back to PCM16: {exc}", flush=True)
                encoder = None
                actual_format = "pcm16"

        def _record_and_emit(tick_idx: int, fa: np.ndarray, fb: np.ndarray, ta: str, tb: str) -> tuple[float, float, float]:
            ra = rms(fa)
            rb = rms(fb)
            env_a, vis_a = podcast_avatars.extract_live_lip_subframes(fa, text_hint=ta)
            env_b, vis_b = podcast_avatars.extract_live_lip_subframes(fb, text_hint=tb)
            elapsed = round((tick_idx + 1) * LIVE_FRAME_PERIOD_S, 2)
            self.ring_a.append(fa)
            self.ring_b.append(fb)
            self.record.frames_a.append(fa)
            self.record.frames_b.append(fb)
            if ta or tb:
                self.record.transcript_log.append({
                    "tick": tick_idx,
                    "elapsed_s": elapsed,
                    "text_a": ta,
                    "text_b": tb,
                })
            ev: dict[str, Any] = {
                "type": "frame",
                "tick": tick_idx,
                "elapsed_s": elapsed,
                "text_a": ta,
                "text_b": tb,
                "rms_a": round(ra, 4),
                "rms_b": round(rb, 4),
                "env_a": env_a,
                "env_b": env_b,
                "vis_a": vis_a,
                "vis_b": vis_b,
            }
            if encoder is not None:
                left, right = self._mix_stereo(fa, fb)
                encoder.write_stereo_float(left, right)
            else:
                ev["audio_a"] = float_to_pcm16_b64(fa)
                ev["audio_b"] = float_to_pcm16_b64(fb)
            self.on_event(ev)
            return elapsed, ra, rb

        try:
            engine_lbl = (
                "AmphionLive"
                if self.config.backend == "amphion_live"
                else (
                    "Fish Realtime1-Mini"
                    if self.config.backend == "fish_realtime1_mini"
                    else ("MiniCPM-o 5.5" if self.config.backend == "minicpm_o" else "Haru")
                )
            )
            self.on_event({"type": "status", "status": f"Connecting live dual {engine_lbl} sessions…"})
            last_a, last_b, txt_a, txt_b = self._open_pair(self.direction, is_pivot=False)
            self.on_event({
                "type": "ready",
                "session_id": self.session_id,
                "host_a": self.host_a_cfg.get("name") or "Alex",
                "host_b": self.host_b_cfg.get("name") or "Maya",
                "sample_rate": SAMPLE_RATE_NATIVE,
                "frame_samples": FRAME_SAMPLES,
                "audio_format": actual_format,
                "bitrate_kbps": self.bitrate_kbps if actual_format == "mp3" else 0,
                "stream_url": (
                    f"/podcast/api/live/stream.mp3?id={self.project['project_id']}&sid={self.session_id}"
                    if actual_format == "mp3"
                    else ""
                ),
            })

            pending_pivot: tuple[LiveDirection, bool, int] | None = None
            pending_anti_loop: tuple[str, int, str, str] | None = None  # (loop_sample, tick, reason, custom_nudge)
            loop_check_inflight = False
            loop_check_result: queue.Queue[tuple[bool | None, str, int]] = queue.Queue()
            tick = 0
            session_ticks = 0
            last_swap_tick = 0
            anti_loop_streak = 0
            active_first_speaker = self.direction.first_speaker
            last_active_speaker = self.direction.first_speaker
            quiet_streak = 0
            session_voiced_a = 0
            session_voiced_b = 0
            consecutive_ctx_rollovers = 0
            next_wall = time.monotonic()

            def _effective_cooldown() -> int:
                # Progressive backoff in real-time sessions prevents rapid back-to-back auto-restarts.
                if anti_loop_cooldown < 60 or anti_loop_streak <= 0:
                    return anti_loop_cooldown
                mult = min(2.5, 1.0 + 0.7 * anti_loop_streak)
                return int(round(anti_loop_cooldown * mult))

            def _do_swap(
                cand_dir: LiveDirection,
                *,
                cur_elapsed: float,
                is_auto_rollover: bool = False,
                anti_loop_nudge: str = "",
                avoid_phrase: str = "",
                anti_loop_reason: str = "repetition",
            ) -> None:
                nonlocal last_a, last_b, tick, session_ticks, last_swap_tick, next_wall
                nonlocal active_first_speaker, last_active_speaker, quiet_streak
                nonlocal session_voiced_a, session_voiced_b, anti_loop_streak
                self._elapsed_s = cur_elapsed
                prev_dir: LiveDirection | None = None
                changes: list[str] = []
                swap_dir = cand_dir
                if is_auto_rollover:
                    # Never replay old guided beats on a long-session KV rollover.
                    swap_dir = LiveDirection(
                        topic=cand_dir.topic,
                        background=cand_dir.background,
                        relationship=cand_dir.relationship,
                        persona_a=cand_dir.persona_a,
                        persona_b=cand_dir.persona_b,
                        twist="",
                        language=cand_dir.language,
                        first_speaker="host_b" if last_active_speaker == "host_a" else "host_a",
                        guidance_scale=cand_dir.guidance_scale,
                        beats=[],
                        beats_updated=False,
                    )
                elif not anti_loop_nudge:
                    anti_loop_streak = 0
                    with self._lock:
                        prev_dir = self.direction
                    next_lang = self._resolve_direction_language(cand_dir)
                    lang_changed = bool(self._active_lang and next_lang != self._active_lang)
                    fresh_beats = bool(cand_dir.beats) and (
                        cand_dir.beats_updated
                        or prev_dir is None
                        or cand_dir.beats != prev_dir.beats
                        or cand_dir.topic != prev_dir.topic
                    )
                    fresh_twist = (
                        cand_dir.twist
                        if (cand_dir.twist and (prev_dir is None or cand_dir.twist != prev_dir.twist))
                        else ""
                    )
                    eff_cand = LiveDirection(
                        topic=cand_dir.topic,
                        background=cand_dir.background,
                        relationship=cand_dir.relationship,
                        persona_a=cand_dir.persona_a,
                        persona_b=cand_dir.persona_b,
                        twist=fresh_twist,
                        language=cand_dir.language,
                        first_speaker=cand_dir.first_speaker,
                        guidance_scale=cand_dir.guidance_scale,
                        beats=[dict(b) for b in cand_dir.beats],
                        explicit_first_speaker=cand_dir.explicit_first_speaker,
                        beats_updated=fresh_beats,
                    )
                    changes = self._describe_pivot_changes(prev_dir, eff_cand, lang_changed=lang_changed)
                    # Hand the mic naturally on mid-conversation pivots:
                    # 1) Honor explicit user speaker selection
                    # 2) Else follow Beat #1's speaker ONLY when fresh/updated beats are queued
                    # 3) Else alternate to the host who was NOT just speaking so they reply instead of restarting
                    if eff_cand.explicit_first_speaker:
                        eff_first = eff_cand.first_speaker
                    elif fresh_beats:
                        eff_first = eff_cand.beats[0]["speaker"]
                    elif last_active_speaker in {"host_a", "host_b"}:
                        eff_first = "host_b" if last_active_speaker == "host_a" else "host_a"
                    else:
                        eff_first = eff_cand.first_speaker
                    swap_dir = LiveDirection(
                        topic=eff_cand.topic,
                        background=eff_cand.background,
                        relationship=eff_cand.relationship,
                        persona_a=eff_cand.persona_a,
                        persona_b=eff_cand.persona_b,
                        twist=fresh_twist,
                        language=eff_cand.language,
                        first_speaker=eff_first,
                        guidance_scale=eff_cand.guidance_scale,
                        beats=[dict(b) for b in eff_cand.beats],
                        explicit_first_speaker=False,
                        beats_updated=fresh_beats,
                    )
                    # Persist direction with one-shot beats_updated=False so unrelated future pivots
                    # (e.g. twist chip or persona tweak) don't replay Beat 1.
                    stored_dir = LiveDirection(
                        topic=swap_dir.topic,
                        background=swap_dir.background,
                        relationship=swap_dir.relationship,
                        persona_a=swap_dir.persona_a,
                        persona_b=swap_dir.persona_b,
                        twist=fresh_twist,
                        language=swap_dir.language,
                        first_speaker=swap_dir.first_speaker,
                        guidance_scale=swap_dir.guidance_scale,
                        beats=[dict(b) for b in swap_dir.beats],
                        explicit_first_speaker=False,
                        beats_updated=False,
                    )
                    with self._lock:
                        self.direction = stored_dir
                        self.record.direction = stored_dir
                    self.on_event({
                        "type": "pivoting",
                        "elapsed_s": cur_elapsed,
                        "language": next_lang,
                        "topic": swap_dir.topic,
                        "twist": swap_dir.twist,
                        "first_speaker": swap_dir.first_speaker,
                        "beat_count": len(swap_dir.beats) if fresh_beats else 0,
                        "changes": changes,
                    })
                new_a, new_b, p_txt_a, p_txt_b = self._open_pair(
                    swap_dir,
                    is_pivot=True,
                    anti_loop_nudge=anti_loop_nudge,
                    avoid_phrase=avoid_phrase,
                    anti_loop_reason=anti_loop_reason,
                    prev_direction=prev_dir,
                )
                active_first_speaker = swap_dir.first_speaker
                new_a = self._apply_crossfade(last_a, new_a)
                new_b = self._apply_crossfade(last_b, new_b)
                if anti_loop_nudge:
                    if anti_loop_reason in {"repetition", "monologue"}:
                        anti_loop_streak = min(4, anti_loop_streak + 1)
                    else:
                        anti_loop_streak = 0
                    # Clear only the short loop-detection window (conversation_memory stays intact!).
                    self.recent_utterances.clear()
                    self._buf_a = ""
                    self._buf_b = ""
                    self._quiet_a = 0
                    self._quiet_b = 0
                    print(
                        f"[podcast:live] Anti-loop ({anti_loop_reason}) pivot to {swap_dir.first_speaker} "
                        f"at {cur_elapsed:.1f}s (sample: {avoid_phrase!r})",
                        flush=True,
                    )
                    self.on_event({
                        "type": "anti_loop",
                        "tick": tick,
                        "elapsed_s": cur_elapsed,
                        "language": self._active_lang,
                        "reason": anti_loop_reason,
                        "next_speaker": swap_dir.first_speaker,
                        "nudge": anti_loop_nudge,
                        "loop_sample": avoid_phrase,
                    })
                elif is_auto_rollover:
                    print(
                        f"[podcast:live] Rolled over live KV sessions seamlessly at {cur_elapsed:.1f}s (tick {tick})",
                        flush=True,
                    )
                    self.on_event({
                        "type": "rollover",
                        "tick": tick,
                        "elapsed_s": cur_elapsed,
                        "language": self._active_lang,
                    })
                else:
                    pivot_meta = {
                        "tick": tick,
                        "elapsed_s": cur_elapsed,
                        "language": self._active_lang,
                        "topic": swap_dir.topic,
                        "background": swap_dir.background,
                        "twist": swap_dir.twist,
                        "first_speaker": swap_dir.first_speaker,
                        "beat_count": len(swap_dir.beats) if swap_dir.beats_updated else 0,
                        "changes": changes,
                    }
                    self.record.pivots.append(pivot_meta)
                    self.on_event({"type": "pivoted", **pivot_meta})

                _swap_elapsed, swap_rms_a, swap_rms_b = _record_and_emit(tick, new_a, new_b, p_txt_a, p_txt_b)
                self._ingest_utterance_deltas(p_txt_a, p_txt_b, swap_rms_a, swap_rms_b)
                last_a, last_b = new_a, new_b
                tick += 1
                session_ticks = 1
                voiced_new_a = bool(p_txt_a.strip() or rms(new_a) >= haru_serving.PAD_RMS_THRESHOLD)
                voiced_new_b = bool(p_txt_b.strip() or rms(new_b) >= haru_serving.PAD_RMS_THRESHOLD)
                session_voiced_a = 1 if voiced_new_a else 0
                session_voiced_b = 1 if voiced_new_b else 0
                if voiced_new_a and not voiced_new_b:
                    last_active_speaker = "host_a"
                elif voiced_new_b and not voiced_new_a:
                    last_active_speaker = "host_b"
                else:
                    last_active_speaker = swap_dir.first_speaker
                quiet_streak = 0
                last_swap_tick = tick
                next_wall = time.monotonic()

            is_amphion_live = self.config.backend in TIMED_BEAT_BACKENDS
            timed_live_schedule: list[tuple[float, int, dict[str, Any]]] = (
                amphion_serving.schedule_amphion_live_beats(
                    self.direction.beats,
                    default_interval_s=LIVE_AMPHION_BEAT_INTERVAL_S,
                    start_offset_s=0.0,
                )
                if (is_amphion_live and self.direction.beats)
                else []
            )
            timed_live_pos = 0
            timed_live_triggered: set[int] = (
                {0}
                if (is_amphion_live and amphion_serving.amphion_beat0_uses_kickoff(self.direction.beats))
                else set()
            )
            name_a = str(self.host_a_cfg.get("name") or "Host A").strip()
            name_b = str(self.host_b_cfg.get("name") or "Host B").strip()

            def _inject_amphion_live_beat(beat_item: dict[str, Any], *, beat_idx: int | None, cur_elapsed: float, auto: bool) -> bool:
                if self._pair is None or not callable(getattr(self._pair, "inject_text", None)):
                    return False
                spk = "host_b" if str(beat_item.get("speaker") or "") == "host_b" else "host_a"
                cue_txt = amphion_serving.format_amphion_beat_injection(
                    beat_item,
                    speaker_name=name_b if spk == "host_b" else name_a,
                    partner_name=name_a if spk == "host_b" else name_b,
                    language=self._active_lang or "en",
                )
                if not cue_txt:
                    return False
                self._pair.inject_text(spk, cue_txt, respond=True)
                self.on_event({
                    "type": "beat_triggered",
                    "index": beat_idx,
                    "speaker": spk,
                    "speaker_name": name_b if spk == "host_b" else name_a,
                    "cue": str(beat_item.get("cue") or "").strip(),
                    "text": str(beat_item.get("text") or "").strip(),
                    "auto": bool(auto),
                    "elapsed_s": cur_elapsed,
                })
                return True

            while not self.stop_event.is_set() and tick < cap_ticks:
                session_signaled_done = False
                server_continued = False
                if tick > 0:
                    assert self._pair is not None
                    try:
                        step = self._pair.step(last_b, last_a, tick_label=str(tick))
                        out_a, out_b, txt_a, txt_b = step.frame_a, step.frame_b, step.text_a, step.text_b
                        session_signaled_done = bool(step.msg_a.get("done") or step.msg_b.get("done"))
                        server_continued = bool(step.msg_a.get("continued") or step.msg_b.get("continued"))
                        consecutive_ctx_rollovers = 0
                    except H3Error as exc:
                        err_low = str(exc).lower()
                        recoverable = (
                            "context_length_exceeded" in err_low
                            or "max_model_len" in err_low
                            or "session closed early" in err_low
                            or "websocket closed unexpectedly" in err_low
                        )
                        if recoverable and consecutive_ctx_rollovers < 2:
                            consecutive_ctx_rollovers += 1
                            with self._lock:
                                cur_dir = self.direction
                            _do_swap(
                                cur_dir,
                                cur_elapsed=round(tick * LIVE_FRAME_PERIOD_S, 2),
                                is_auto_rollover=True,
                            )
                            continue
                        raise
                else:
                    out_a, out_b = last_a, last_b

                elapsed_s, rms_a, rms_b = _record_and_emit(tick, out_a, out_b, txt_a, txt_b)
                self._elapsed_s = elapsed_s
                voiced_a = bool(txt_a.strip() or rms_a >= haru_serving.PAD_RMS_THRESHOLD)
                voiced_b = bool(txt_b.strip() or rms_b >= haru_serving.PAD_RMS_THRESHOLD)
                if voiced_a:
                    session_voiced_a += 1
                if voiced_b:
                    session_voiced_b += 1
                if voiced_a and not voiced_b:
                    last_active_speaker = "host_a"
                elif voiced_b and not voiced_a:
                    last_active_speaker = "host_b"
                elif voiced_a and voiced_b:
                    last_active_speaker = "host_a" if rms_a >= rms_b else "host_b"

                both_quiet = (
                    not txt_a.strip()
                    and not txt_b.strip()
                    and rms_a < haru_serving.PAD_RMS_THRESHOLD
                    and rms_b < haru_serving.PAD_RMS_THRESHOLD
                )
                sentence_boundary = bool(
                    both_quiet
                    and (
                        (self._buf_a.strip() and _SENTENCE_END_RE.search(self._buf_a.strip()))
                        or (self._buf_b.strip() and _SENTENCE_END_RE.search(self._buf_b.strip()))
                    )
                )
                if both_quiet:
                    quiet_streak += 1
                else:
                    quiet_streak = 0
                flushed_utterance = self._ingest_utterance_deltas(txt_a, txt_b, rms_a, rms_b)

                last_a, last_b = out_a, out_b
                tick += 1
                session_ticks += 1

                if anti_loop_streak > 0 and (tick - last_swap_tick) >= max(900, anti_loop_cooldown * 2):
                    anti_loop_streak = 0

                if server_continued:
                    self.on_event({"type": "rollover", "elapsed_s": elapsed_s, "native_continuation": True})

                # AmphionLive on-demand beat trigger (`▶` button in Live Studio, zero WebSocket teardown).
                while not self.beat_trigger_queue.empty():
                    try:
                        req_beat = self.beat_trigger_queue.get_nowait()
                    except queue.Empty:
                        break
                    req_idx = req_beat.get("index")
                    if is_amphion_live and _inject_amphion_live_beat(
                        req_beat,
                        beat_idx=req_idx,
                        cur_elapsed=elapsed_s,
                        auto=False,
                    ):
                        if isinstance(req_idx, int):
                            timed_live_triggered.add(req_idx)

                # AmphionLive auto-timed beat trigger schedule in Live Studio.
                if is_amphion_live and timed_live_schedule:
                    while (
                        timed_live_pos < len(timed_live_schedule)
                        and timed_live_schedule[timed_live_pos][1] in timed_live_triggered
                    ):
                        timed_live_pos += 1
                    if timed_live_pos < len(timed_live_schedule):
                        sched_s, sched_idx, sched_beat = timed_live_schedule[timed_live_pos]
                        if elapsed_s >= sched_s:
                            _inject_amphion_live_beat(
                                sched_beat,
                                beat_idx=sched_idx,
                                cur_elapsed=elapsed_s,
                                auto=True,
                            )
                            timed_live_triggered.add(sched_idx)
                            timed_live_pos += 1

                if session_signaled_done and tick < cap_ticks:
                    with self._lock:
                        cur_dir = self.direction
                    _do_swap(cur_dir, cur_elapsed=elapsed_s, is_auto_rollover=True)
                    continue

                # Drain any queued runtime direction update (keep latest if user clicked multiple times).
                while not self.pivot_queue.empty():
                    try:
                        cand_dir, imm = self.pivot_queue.get_nowait()
                        pending_pivot = (cand_dir, imm, tick)
                        pending_anti_loop = None
                    except queue.Empty:
                        break

                # Drain manual fresh-angle / mic-handoff nudge requests.
                while not self.nudge_queue.empty():
                    try:
                        manual_nudge = self.nudge_queue.get_nowait()
                        pending_anti_loop = ("", tick, "manual_nudge", manual_nudge)
                    except queue.Empty:
                        break

                # Drain any async Gemini Decision repetition-loop confirmation.
                while not loop_check_result.empty():
                    try:
                        item_res = loop_check_result.get_nowait()
                        if len(item_res) == 4:
                            confirmed, sample_str, req_tick, reason_tag = item_res
                        else:
                            confirmed, sample_str, req_tick = item_res
                            reason_tag = "repetition"
                        loop_check_inflight = False
                        if confirmed is True and pending_pivot is None and pending_anti_loop is None:
                            pending_anti_loop = (sample_str, req_tick, reason_tag, "")
                    except queue.Empty:
                        break

                natural_pause = bool(
                    both_quiet and (quiet_streak >= LIVE_PIVOT_PAUSE_TICKS or sentence_boundary)
                )

                # Detect repetition spirals or one-sided monologues when auto anti-loop is enabled.
                with self._lock:
                    anti_loop_on = self.anti_loop
                if (
                    anti_loop_on
                    and pending_pivot is None
                    and pending_anti_loop is None
                    and not loop_check_inflight
                    and (tick - last_swap_tick) >= _effective_cooldown()
                ):
                    if flushed_utterance:
                        loop_sample = detect_repetition_loop(list(self.recent_utterances))
                        if loop_sample:
                            from . import decision as podcast_decision

                            if pace_realtime and podcast_decision.available():
                                # Verify asynchronously with Gemini Decision so normal conversation never false-restarts.
                                loop_check_inflight = True
                                snap_utts = list(self.recent_utterances)
                                topic_snap = self.direction.topic
                                req_t = tick

                                def _verify_loop(utts=snap_utts, top=topic_snap, samp=loop_sample, rt=req_t) -> None:
                                    health = podcast_decision.evaluate_live_health(utts, topic=top)
                                    if isinstance(health, dict):
                                        verdict = bool(health.get("is_loop") or health.get("off_topic"))
                                        reason_tag = "off_topic" if (health.get("off_topic") and not health.get("is_loop")) else "repetition"
                                    else:
                                        verdict = None
                                        reason_tag = "repetition"
                                    loop_check_result.put((verdict, samp, rt, reason_tag))

                                threading.Thread(target=contextvars.copy_context().run, args=(_verify_loop,), name="podcast-live-dec", daemon=True).start()
                            else:
                                pending_anti_loop = (loop_sample, tick, "repetition", "")
                    if (
                        pending_anti_loop is None
                        and not loop_check_inflight
                        and session_ticks >= max(1, int(monologue_window_ticks))
                        and (
                            (session_voiced_a >= monologue_dominant_ticks and session_voiced_b <= monologue_quiet_max_ticks)
                            or (session_voiced_b >= monologue_dominant_ticks and session_voiced_a <= monologue_quiet_max_ticks)
                        )
                    ):
                        pending_anti_loop = ("", tick, "monologue", "")

                if pending_pivot is not None:
                    cand_dir, imm, requested_at = pending_pivot
                    # Wait for a genuine sentence/breath pause so hosts finish their current thought
                    # instead of getting chopped mid-sentence, falling back after `pivot_max_wait` ticks.
                    if imm or natural_pause or (tick - requested_at) >= pivot_max_wait:
                        pending_pivot = None
                        pending_anti_loop = None
                        with self._lock:
                            prev_dir = self.direction
                        lang_or_persona_changed = (
                            self._resolve_direction_language(cand_dir) != self._active_lang
                            or cand_dir.persona_a.strip() != prev_dir.persona_a.strip()
                            or cand_dir.persona_b.strip() != prev_dir.persona_b.strip()
                        )
                        if (
                            is_amphion_live
                            and not lang_or_persona_changed
                            and self._pair is not None
                            and callable(getattr(self._pair, "inject_text", None))
                        ):
                            # Zero-teardown mid-call pivot over AmphionLive's native `input.text`!
                            with self._lock:
                                self.direction = cand_dir
                            target_role = cand_dir.first_speaker if cand_dir.first_speaker in {"host_a", "host_b"} else "host_a"
                            parts: list[str] = []
                            if cand_dir.twist.strip():
                                parts.append(cand_dir.twist.strip())
                            if cand_dir.topic.strip() and cand_dir.topic.strip() != prev_dir.topic.strip():
                                parts.append(cand_dir.topic.strip())
                            if cand_dir.background.strip() and cand_dir.background.strip() != prev_dir.background.strip():
                                parts.append(cand_dir.background.strip())
                            if cand_dir.beats_updated and cand_dir.beats:
                                timed_live_schedule = amphion_serving.schedule_amphion_live_beats(
                                    cand_dir.beats,
                                    default_interval_s=LIVE_AMPHION_BEAT_INTERVAL_S,
                                    start_offset_s=elapsed_s,
                                )
                                timed_live_pos = 0
                                if amphion_serving.amphion_beat0_uses_kickoff(cand_dir.beats):
                                    timed_live_triggered = {0}
                                    b0 = cand_dir.beats[0]
                                    target_role = "host_b" if str(b0.get("speaker") or "") == "host_b" else "host_a"
                                    pivot_cue = amphion_serving.format_amphion_beat_injection(
                                        b0,
                                        speaker_name=name_b if target_role == "host_b" else name_a,
                                        partner_name=name_a if target_role == "host_b" else name_b,
                                        language=self._active_lang or "en",
                                    )
                                else:
                                    timed_live_triggered = set()
                                    pivot_text = " — ".join(parts)
                                    pivot_cue = (
                                        amphion_serving.format_amphion_beat_injection(
                                            {"text": pivot_text},
                                            speaker_name=name_b if target_role == "host_b" else name_a,
                                            partner_name=name_a if target_role == "host_b" else name_b,
                                            language=self._active_lang or "en",
                                        )
                                        if pivot_text
                                        else ""
                                    )
                            else:
                                pivot_text = " — ".join(parts) or cand_dir.topic.strip()
                                pivot_cue = amphion_serving.format_amphion_beat_injection(
                                    {"text": pivot_text},
                                    speaker_name=name_b if target_role == "host_b" else name_a,
                                    partner_name=name_a if target_role == "host_b" else name_b,
                                    language=self._active_lang or "en",
                                )
                            if pivot_cue:
                                self._pair.inject_text(target_role, pivot_cue, respond=True)
                            changes = self._describe_pivot_changes(prev_dir, cand_dir, lang_changed=False)
                            pivot_meta = {
                                "tick": tick,
                                "elapsed_s": elapsed_s,
                                "language": self._active_lang,
                                "topic": cand_dir.topic,
                                "background": cand_dir.background,
                                "twist": cand_dir.twist,
                                "first_speaker": target_role,
                                "beat_count": len(cand_dir.beats) if cand_dir.beats_updated else 0,
                                "changes": changes,
                                "inline_inject": True,
                            }
                            self.record.pivots.append(pivot_meta)
                            self.on_event({"type": "pivoted", **pivot_meta})
                            continue
                        _do_swap(cand_dir, cur_elapsed=elapsed_s, is_auto_rollover=False)
                        continue
                elif pending_anti_loop is not None and tick < cap_ticks:
                    loop_sample, detected_at, reason, custom_nudge = pending_anti_loop
                    if both_quiet or (tick - detected_at) >= 8:
                        pending_anti_loop = None
                        with self._lock:
                            cur_dir = self.direction
                        # Hand the floor to the quieter host when one speaker dominated, otherwise
                        # alternate from the actual active lead speaker (never a stale initial value).
                        if session_voiced_a >= max(10, session_voiced_b * 2):
                            next_first = "host_b"
                        elif session_voiced_b >= max(10, session_voiced_a * 2):
                            next_first = "host_a"
                        else:
                            next_first = "host_b" if active_first_speaker == "host_a" else "host_a"
                        nudge = custom_nudge or self._next_anti_loop_nudge(self._resolve_direction_language(cur_dir))
                        if (
                            is_amphion_live
                            and self._pair is not None
                            and callable(getattr(self._pair, "inject_text", None))
                        ):
                            # Zero-teardown mid-call fresh-angle nudge over AmphionLive's native `input.text`!
                            cue_txt = amphion_serving.format_amphion_beat_injection(
                                {"text": nudge},
                                speaker_name=name_b if next_first == "host_b" else name_a,
                                partner_name=name_a if next_first == "host_b" else name_b,
                                language=self._active_lang or "en",
                            )
                            if cue_txt:
                                self._pair.inject_text(next_first, cue_txt, respond=True)
                            active_first_speaker = next_first
                            last_swap_tick = tick
                            self.on_event({
                                "type": "anti_loop",
                                "elapsed_s": elapsed_s,
                                "next_speaker": next_first,
                                "reason": reason or "manual_nudge",
                                "inline_inject": True,
                            })
                            continue
                        nudged_dir = LiveDirection(
                            topic=cur_dir.topic,
                            background=cur_dir.background,
                            relationship=cur_dir.relationship,
                            persona_a=cur_dir.persona_a,
                            persona_b=cur_dir.persona_b,
                            twist="",
                            language=cur_dir.language,
                            first_speaker=next_first,
                            guidance_scale=cur_dir.guidance_scale,
                            beats=[],
                            beats_updated=False,
                        )
                        _do_swap(
                            nudged_dir,
                            cur_elapsed=elapsed_s,
                            anti_loop_nudge=nudge,
                            avoid_phrase=loop_sample,
                            anti_loop_reason=reason,
                        )
                        continue
                elif (not is_amphion_live) and tick < cap_ticks and (
                    session_ticks >= hard_rollover or (session_ticks >= soft_rollover and both_quiet)
                ):
                    with self._lock:
                        cur_dir = self.direction
                    _do_swap(cur_dir, cur_elapsed=elapsed_s, is_auto_rollover=True)
                    continue

                if pace_realtime:
                    next_wall += LIVE_FRAME_PERIOD_S
                    delay = next_wall - time.monotonic()
                    if delay > 0:
                        self.stop_event.wait(delay)
                    elif delay < -1.0:
                        next_wall = time.monotonic()

            return self.record
        finally:
            self._close_pair()
            if encoder is not None:
                encoder.close()
            self._broadcast_mp3(None)


class LiveInteractiveHostRunner:
    """Runs one AI podcast host (`host_a` or `host_b`) live against the human user playing the other host.

    Records isolated 24 kHz dual stems (`frames_a`, `frames_b`) so the session can be saved directly
    into the podcast project via `save_live_take_to_project`, drives both 2D Virtual Host avatars at
    30 Hz, and supports runtime beats (`amphion_live` / `fish_realtime1_mini`), live pivots, nudges,
    typed chat, and barge-in.
    """

    def __init__(
        self,
        project: dict[str, Any],
        runtime: RuntimeConfig,
        initial: LiveDirection,
        *,
        human_role: str = "host_a",
        vad_mode: str = "auto",
        on_event: Callable[[dict[str, Any]], None],
        on_audio_chunk: Callable[[bytes], None] | None = None,
        audio_mode: str = "pcm16",
        bitrate_kbps: int = LIVE_MP3_BITRATE_KBPS,
        vol_a: float = 1.0,
        vol_b: float = 1.0,
        mute_a: bool = False,
        mute_b: bool = False,
        anti_loop: bool = True,
    ) -> None:
        del on_audio_chunk, audio_mode, bitrate_kbps  # Interactive talk always uses low-latency PCM16
        from h3_app.virtual_hosts import live as vh_live

        self.session_id = f"live_{uuid.uuid4().hex[:10]}"
        self.project = project
        self.runtime = runtime
        self.direction = initial
        self.human_role = "host_b" if str(human_role or "").strip().lower() == "host_b" else "host_a"
        self.ai_role = "host_a" if self.human_role == "host_b" else "host_b"
        self.vad_mode = "ptt" if str(vad_mode or "").strip().lower() == "ptt" else "auto"
        self.on_event = on_event
        self.anti_loop = bool(anti_loop)

        self.config = haru_serving.HaruServerConfig.from_project(project)
        self.host_a_cfg = dict(project["speakers"]["host_a"])
        self.host_b_cfg = dict(project["speakers"]["host_b"])
        self.human_cfg = self.host_a_cfg if self.human_role == "host_a" else self.host_b_cfg
        self.ai_cfg = self.host_b_cfg if self.human_role == "host_a" else self.host_a_cfg

        ai_preset_id = str(self.ai_cfg.get("preset_id") or "").strip()
        self.ai_preset_wav: Path | None = None
        self.ai_preset_transcript = ""
        if ai_preset_id and not is_cloud_serving_backend(self.config.backend):
            self.ai_preset_wav = resolve_preset_audio(ai_preset_id, runtime)
            self.ai_preset_transcript = resolve_preset_transcript(ai_preset_id, runtime)
        elif not ai_preset_id and vh_live.backend_requires_voice_preset(self.config.backend):
            ai_lbl = "Host A" if self.ai_role == "host_a" else "Host B"
            raise H3Error(
                f"{ai_lbl} ({self.ai_cfg.get('name') or ai_lbl}) needs a bound Voice Preset in Step 2 "
                f"for {vh_live.backend_display_name(self.config.backend)}."
            )

        self._mix_lock = threading.Lock()
        self.vol_a = float(vol_a)
        self.vol_b = float(vol_b)
        self.mute_a = bool(mute_a)
        self.mute_b = bool(mute_b)

        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._mic = LiveMicBuffer()

        self._text_queue: queue.Queue[str] = queue.Queue()
        self._beat_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._pivot_queue: queue.Queue[LiveDirection] = queue.Queue()
        self._nudge_queue: queue.Queue[str] = queue.Queue()

        self._ai_ring: deque[np.ndarray] = deque(maxlen=LIVE_RING_FRAMES)
        self._recent_exchanges: deque[tuple[str, str]] = deque(maxlen=16)
        self._ai_text_buf = ""
        self._ai_quiet_ticks = 0
        self._elapsed_s = 0.0
        self._anti_loop_idx = 0
        self._session: Any = None

        self.record = LiveTakeRecord(
            project_id=project["project_id"],
            title=initial.topic or project.get("title") or "Live Interactive Podcast",
            direction=initial,
        )

    @property
    def supports_runtime_beats(self) -> bool:
        return self.config.backend in TIMED_BEAT_BACKENDS

    def update_mix(
        self,
        *,
        vol_a: float | None = None,
        vol_b: float | None = None,
        mute_a: bool | None = None,
        mute_b: bool | None = None,
    ) -> None:
        with self._mix_lock:
            if vol_a is not None:
                self.vol_a = max(0.0, min(2.0, float(vol_a)))
            if vol_b is not None:
                self.vol_b = max(0.0, min(2.0, float(vol_b)))
            if mute_a is not None:
                self.mute_a = bool(mute_a)
            if mute_b is not None:
                self.mute_b = bool(mute_b)

    def subscribe_mp3(self) -> queue.Queue[bytes | None]:
        q: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
        q.put_nowait(None)
        return q

    def unsubscribe_mp3(self, q: queue.Queue[bytes | None]) -> None:
        del q

    def set_anti_loop(self, enabled: bool) -> None:
        with self._lock:
            self.anti_loop = bool(enabled)

    def stop(self) -> None:
        self.stop_event.set()

    def push_user_pcm16(self, raw_bytes: bytes) -> None:
        self._mic.push(raw_bytes)

    def send_user_text(self, text: str) -> None:
        clean = str(text or "").strip()[:1000]
        if clean:
            self._text_queue.put(clean)

    def signal_user_turn_end(self) -> None:
        self._mic.end_turn()

    def request_pivot(self, patch: dict[str, Any], *, immediate: bool = False) -> None:
        del immediate
        with self._lock:
            next_dir = LiveDirection.from_dict(patch, fallback=self.direction)
        self._pivot_queue.put(next_dir)

    def request_fresh_angle(self, custom_nudge: str = "") -> None:
        self._nudge_queue.put(str(custom_nudge or "").strip()[:300])

    def request_beat_trigger(self, beat: dict[str, Any]) -> None:
        if not isinstance(beat, dict):
            return
        text = str(beat.get("text") or "").strip()[:600]
        cue = str(beat.get("cue") or "").strip()[:240]
        if not text and not cue:
            return
        raw_idx = beat.get("index")
        idx = int(raw_idx) if isinstance(raw_idx, int) else None
        self._beat_queue.put({"speaker": self.ai_role, "text": text or cue, "cue": cue, "index": idx})

    def _resolve_lang(self, direction: LiveDirection) -> str:
        if direction.language in PODCAST_LANGUAGE_CODES:
            return direction.language
        proj_lang = normalize_language_code(self.project.get("language"), allow_auto=True)
        if proj_lang in PODCAST_LANGUAGE_CODES:
            return proj_lang
        probe = f"{direction.topic}\n{direction.background}\n{direction.persona_a}\n{direction.persona_b}"
        return detect_language_code(probe) if probe.strip() else resolve_project_language(self.project)

    def _to_host_direction(self, direction: LiveDirection, *, nudge_text: str = "") -> Any:
        from h3_app.virtual_hosts import live as vh_live

        lang = self._resolve_lang(direction)
        ai_persona = (
            direction.persona_b if self.ai_role == "host_b" else direction.persona_a
        ) or str(self.ai_cfg.get("speaking_style") or "")
        human_name = str(self.human_cfg.get("name") or ("Host A" if self.human_role == "host_a" else "Host B"))
        ai_name = str(self.ai_cfg.get("name") or ("Host B" if self.ai_role == "host_b" else "Host A"))

        ctx_parts: list[str] = []
        if direction.topic:
            ctx_parts.append(f"Podcast Topic: {direction.topic}")
        if direction.background:
            ctx_parts.append(f"Shared Background & Facts:\n{direction.background}")
        if direction.twist:
            ctx_parts.append(f"Live Producer Twist: {direction.twist}")
        if nudge_text:
            ctx_parts.append(f"Producer Nudge: {nudge_text}")
        if direction.beats and not self.supports_runtime_beats:
            beats_block = _format_live_beats(
                direction.beats,
                self_role=self.ai_role,
                lang=lang,
                partner_name=human_name,
            )
            if beats_block:
                ctx_parts.append(beats_block)

        return vh_live.HostLiveDirection(
            host_name=ai_name,
            host_gender=str(self.ai_cfg.get("gender") or ""),
            user_name=human_name,
            persona_name=ai_name,
            role_title="Podcast Co-Host",
            persona=ai_persona,
            context="\n\n".join(p for p in ctx_parts if p),
            user_relationship=str(direction.relationship or self.project.get("relationship") or ""),
            greeting=f"Kick off the podcast discussion on '{direction.topic}' directly to {human_name}." if direction.topic else "",
            language=lang,
            backchannel_level=str(self.ai_cfg.get("backchannel_level") or "mid"),
            guidance_scale=direction.guidance_scale,
            greet_on_start=(direction.first_speaker == self.ai_role),
            beats=[
                {k: v for k, v in b.items() if k in {"cue", "text", "at_s"}}
                for b in (direction.beats or [])
                if b.get("speaker") == self.ai_role
            ],
        )

    def _build_ai_ref_b64(self, *, use_tail: bool = False) -> str:
        if self.ai_preset_wav is None:
            return ""
        tail = list(self._ai_ring) if use_tail else []
        return build_live_ref_b64(
            self.ai_preset_wav,
            tail,
            anchor_seconds=LIVE_ANCHOR_SECONDS,
            tail_seconds=PREV_TAIL_SECONDS,
        )

    def _flush_ai_text(self) -> None:
        txt = self._ai_text_buf.strip()
        self._ai_text_buf = ""
        self._ai_quiet_ticks = 0
        if txt:
            self._recent_exchanges.append((str(self.ai_cfg.get("name") or self.ai_role), txt[-240:]))

    def _open_ai_session(
        self,
        direction: LiveDirection,
        *,
        is_pivot: bool = False,
        user_text_prompt: str = "",
        nudge_text: str = "",
    ) -> tuple[Any, Any]:
        from h3_app.virtual_hosts import live as vh_live

        hdir = self._to_host_direction(direction, nudge_text=nudge_text)
        ref_b64 = self._build_ai_ref_b64(use_tail=is_pivot)
        if self.config.backend == "amphion_live":
            return vh_live.AmphionSingleSession.open(
                self.config,
                direction=hdir,
                ref_b64=ref_b64,
                greet=bool(hdir.greet_on_start if not is_pivot else bool(nudge_text or direction.twist)),
            )
        if self.config.backend == "fish_realtime1_mini":
            return vh_live.FishRealtimeSingleSession.open(
                self.config,
                direction=hdir,
                ref_b64=ref_b64,
                ref_transcript=self.ai_preset_transcript,
                greet=bool(hdir.greet_on_start if not is_pivot else bool(nudge_text or direction.twist)),
                vad_mode=self.vad_mode,
            )
        if self.config.backend == "minicpm_o":
            return vh_live.MiniCPMSingleSession.open(
                self.config,
                direction=hdir,
                ref_b64=ref_b64,
                greet=bool(hdir.greet_on_start if not is_pivot else bool(nudge_text or direction.twist)),
            )
        if is_cloud_serving_backend(self.config.backend):
            return vh_live.GeminiLiveSingleSession.open(
                self.config,
                direction=hdir,
                voice_key=str(self.ai_cfg.get("preset_id") or ""),
                greet=bool(hdir.greet_on_start if not is_pivot else bool(nudge_text or direction.twist)),
                see_enabled=False,
            )
        return vh_live.HaruSingleSession.open(
            self.config,
            direction=hdir,
            ref_b64=ref_b64,
            recent_exchanges=list(self._recent_exchanges) if is_pivot else (),
            user_text_prompt=user_text_prompt,
            speak_first=bool(user_text_prompt or nudge_text or direction.twist or (hdir.greet_on_start if not is_pivot else False)),
        )

    def run(
        self,
        *,
        pace_realtime: bool = True,
        max_ticks: int | None = None,
        **_unused: Any,
    ) -> LiveTakeRecord:
        from h3_app.virtual_hosts import live as vh_live

        cap_ticks = int(LIVE_MAX_DURATION_S / LIVE_FRAME_PERIOD_S)
        if max_ticks is not None:
            cap_ticks = min(cap_ticks, max(1, int(max_ticks)))
        soft_rollover, hard_rollover = live_rollover_ticks_for_context(self.config.max_model_len)
        engine_lbl = vh_live.backend_display_name(self.config.backend)
        ai_name = str(self.ai_cfg.get("name") or ("Host B" if self.ai_role == "host_b" else "Host A"))
        human_name = str(self.human_cfg.get("name") or ("Host A" if self.human_role == "host_a" else "Host B"))

        timed_schedule: list[tuple[float, int, dict[str, Any]]] = (
            vh_live.VirtualHostLiveRunner._build_timed_beats_schedule(
                [b for b in self.direction.beats if b.get("speaker") == self.ai_role],
                base_offset_s=0.0,
            )
            if self.supports_runtime_beats
            else []
        )
        timed_cursor = 0
        pending_human_text: list[str] = []
        silence_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)

        def _record_and_emit(tick_idx: int, tick_out: Any, user_frame: np.ndarray) -> tuple[float, float, float]:
            ai_frame = tick_out.frame
            ai_text = str(tick_out.text or "")
            asr_user_txt = str((getattr(tick_out, "meta", None) or {}).get("user_text") or "").strip()
            if asr_user_txt:
                pending_human_text.append(asr_user_txt)
            human_text = " ".join(pending_human_text).strip()
            pending_human_text.clear()

            if self.human_role == "host_a":
                fa, fb = user_frame, ai_frame
                ta, tb = human_text, ai_text
                play_a, play_b = silence_frame, ai_frame
            else:
                fa, fb = ai_frame, user_frame
                ta, tb = ai_text, human_text
                play_a, play_b = ai_frame, silence_frame

            ra = rms(fa)
            rb = rms(fb)
            env_a, vis_a = podcast_avatars.extract_live_lip_subframes(fa, text_hint=ta)
            env_b, vis_b = podcast_avatars.extract_live_lip_subframes(fb, text_hint=tb)
            elapsed = round((tick_idx + 1) * LIVE_FRAME_PERIOD_S, 2)
            self._elapsed_s = elapsed
            self._ai_ring.append(ai_frame)
            self.record.frames_a.append(fa)
            self.record.frames_b.append(fb)
            if ta or tb:
                self.record.transcript_log.append({
                    "tick": tick_idx,
                    "elapsed_s": elapsed,
                    "text_a": ta,
                    "text_b": tb,
                })
            if ai_text:
                self._ai_text_buf += ai_text
                self._ai_quiet_ticks = 0
            elif self._ai_text_buf:
                self._ai_quiet_ticks += 1
                if self._ai_quiet_ticks >= 4:
                    self._flush_ai_text()

            if tick_out.meta.get("barge_in"):
                self.on_event({"type": "barge_in", "elapsed_s": elapsed})

            self.on_event({
                "type": "frame",
                "tick": tick_idx,
                "elapsed_s": elapsed,
                "text_a": ta,
                "text_b": tb,
                "rms_a": round(ra, 4),
                "rms_b": round(rb, 4),
                "env_a": env_a,
                "env_b": env_b,
                "vis_a": vis_a,
                "vis_b": vis_b,
                "audio_a": float_to_pcm16_b64(play_a),
                "audio_b": float_to_pcm16_b64(play_b),
            })
            return elapsed, rms(ai_frame), rms(user_frame)

        try:
            self.on_event({
                "type": "status",
                "status": f"Connecting {engine_lbl} for {ai_name} (you play {human_name})…",
            })
            sess, tick0 = self._open_ai_session(self.direction, is_pivot=False)
            self._session = sess
            self.on_event({
                "type": "ready",
                "session_id": self.session_id,
                "host_a": self.host_a_cfg.get("name") or "Alex",
                "host_b": self.host_b_cfg.get("name") or "Maya",
                "human_role": self.human_role,
                "ai_role": self.ai_role,
                "supports_runtime_beats": self.supports_runtime_beats,
                "sample_rate": SAMPLE_RATE_NATIVE,
                "frame_samples": FRAME_SAMPLES,
                "audio_format": "pcm16",
                "bitrate_kbps": 0,
                "stream_url": "",
            })

            tick_idx = 0
            session_ticks = 0
            elapsed, _ai_rms, _user_rms = _record_and_emit(tick_idx, tick0, silence_frame)
            next_wall = time.monotonic()

            while not self.stop_event.is_set() and (tick_idx + 1) < cap_ticks:
                if pace_realtime:
                    next_wall = max(time.monotonic() - LIVE_FRAME_PERIOD_S, next_wall) + LIVE_FRAME_PERIOD_S
                    while not self.stop_event.is_set():
                        rem = next_wall - time.monotonic()
                        if rem <= 0:
                            break
                        time.sleep(min(0.02, rem))
                if self.stop_event.is_set():
                    break

                assert self._session is not None

                # Handle live pivots
                latest_pivot: LiveDirection | None = None
                while not self._pivot_queue.empty():
                    try:
                        latest_pivot = self._pivot_queue.get_nowait()
                    except queue.Empty:
                        break
                if latest_pivot is not None:
                    self._flush_ai_text()
                    with self._lock:
                        self.direction = latest_pivot
                    self.record.pivots.append({"elapsed_s": elapsed, "topic": latest_pivot.topic, "twist": latest_pivot.twist})
                    self.on_event({
                        "type": "pivoting",
                        "elapsed_s": elapsed,
                        "topic": latest_pivot.topic,
                        "twist": latest_pivot.twist,
                        "language": self._resolve_lang(latest_pivot),
                    })
                    if isinstance(self._session, vh_live.FishRealtimeSingleSession):
                        self._session.update_instructions(self._to_host_direction(latest_pivot))
                        if latest_pivot.twist:
                            self._session.inject_beat(
                                vh_live.format_single_host_beat(
                                    {"cue": "Producer twist", "text": latest_pivot.twist},
                                    host_name=ai_name,
                                    user_name=human_name,
                                    language=self._resolve_lang(latest_pivot),
                                ),
                                immediate=True,
                            )
                        inline_ok = True
                    else:
                        old_sess = self._session
                        self._session = None
                        old_sess.close()
                        new_sess, piv_tick = self._open_ai_session(latest_pivot, is_pivot=True)
                        self._session = new_sess
                        session_ticks = 0
                        inline_ok = False
                        tick_idx += 1
                        elapsed, _ai_rms, _user_rms = _record_and_emit(tick_idx, piv_tick, silence_frame)
                    if self.supports_runtime_beats:
                        timed_schedule = vh_live.VirtualHostLiveRunner._build_timed_beats_schedule(
                            [b for b in latest_pivot.beats if b.get("speaker") == self.ai_role],
                            base_offset_s=elapsed,
                        )
                        timed_cursor = 0
                    self.on_event({
                        "type": "pivoted",
                        "elapsed_s": elapsed,
                        "inline_inject": inline_ok,
                        "language": self._resolve_lang(latest_pivot),
                        "first_speaker": latest_pivot.first_speaker,
                    })
                    next_wall = time.monotonic()

                # Handle Fresh Angle nudges
                while not self._nudge_queue.empty():
                    try:
                        custom_nudge = self._nudge_queue.get_nowait()
                    except queue.Empty:
                        break
                    lang = self._resolve_lang(self.direction)
                    pool = _LIVE_ANTI_LOOP_NUDGES.get(lang) or _LIVE_ANTI_LOOP_NUDGES["en"]
                    nudge = custom_nudge or pool[self._anti_loop_idx % len(pool)]
                    self._anti_loop_idx += 1
                    if self.supports_runtime_beats:
                        self._session.inject_beat(
                            vh_live.format_single_host_beat(
                                {"cue": "Fresh angle", "text": nudge},
                                host_name=ai_name,
                                user_name=human_name,
                                language=lang,
                            ),
                            immediate=True,
                        )
                    else:
                        old_sess = self._session
                        self._session = None
                        old_sess.close()
                        new_sess, n_tick = self._open_ai_session(self.direction, is_pivot=True, nudge_text=nudge)
                        self._session = new_sess
                        session_ticks = 0
                        tick_idx += 1
                        elapsed, _ai_rms, _user_rms = _record_and_emit(tick_idx, n_tick, silence_frame)
                    self.on_event({
                        "type": "anti_loop",
                        "elapsed_s": elapsed,
                        "reason": "manual_nudge",
                        "next_speaker": self.ai_role,
                    })

                # Handle typed text messages from human co-host
                while not self._text_queue.empty():
                    try:
                        user_msg = self._text_queue.get_nowait()
                    except queue.Empty:
                        break
                    self._flush_ai_text()
                    self._recent_exchanges.append((human_name, user_msg[-240:]))
                    pending_human_text.append(user_msg)
                    if not self._session.send_user_text(user_msg):
                        old_sess = self._session
                        self._session = None
                        old_sess.close()
                        new_sess, reply_tick = self._open_ai_session(
                            self.direction,
                            is_pivot=True,
                            user_text_prompt=user_msg,
                        )
                        self._session = new_sess
                        session_ticks = 0
                        tick_idx += 1
                        elapsed, _ai_rms, _user_rms = _record_and_emit(tick_idx, reply_tick, silence_frame)
                        next_wall = time.monotonic()

                # Handle manual runtime beats
                while not self._beat_queue.empty():
                    try:
                        req_beat = self._beat_queue.get_nowait()
                    except queue.Empty:
                        break
                    if not self.supports_runtime_beats:
                        continue
                    formatted = vh_live.format_single_host_beat(
                        req_beat,
                        host_name=ai_name,
                        user_name=human_name,
                        language=self._resolve_lang(self.direction),
                    )
                    if formatted:
                        self._session.inject_beat(formatted, immediate=True)
                        self.on_event({
                            "type": "beat_triggered",
                            "index": req_beat.get("index"),
                            "speaker": self.ai_role,
                            "speaker_name": ai_name,
                            "cue": req_beat.get("cue") or "",
                            "text": req_beat.get("text") or "",
                            "auto": False,
                            "elapsed_s": elapsed,
                        })

                # Handle scheduled `@Xs` runtime beats
                if self.supports_runtime_beats and timed_cursor < len(timed_schedule):
                    trig_s, b_idx, b_data = timed_schedule[timed_cursor]
                    if elapsed >= trig_s and not self._session.is_in_reply():
                        formatted = vh_live.format_single_host_beat(
                            b_data,
                            host_name=ai_name,
                            user_name=human_name,
                            language=self._resolve_lang(self.direction),
                        )
                        timed_cursor += 1
                        if formatted:
                            self._session.inject_beat(formatted, immediate=True)
                            self.on_event({
                                "type": "beat_triggered",
                                "index": b_idx,
                                "speaker": self.ai_role,
                                "speaker_name": ai_name,
                                "cue": b_data.get("cue") or "",
                                "text": b_data.get("text") or "",
                                "auto": True,
                                "elapsed_s": elapsed,
                            })

                # Step 7.5 Hz frame
                user_frame, turn_ended = self._mic.pop_frame()
                if turn_ended:
                    self._session.signal_user_turn_end()
                tick_idx += 1
                session_ticks += 1
                tick_out = self._session.step(user_frame, tick_label=f"tick {tick_idx}")
                elapsed, ai_rms, user_rms = _record_and_emit(tick_idx, tick_out, user_frame)

                # Seamless KV rollover on Haru
                if (
                    isinstance(self._session, vh_live.HaruSingleSession)
                    and ((session_ticks >= soft_rollover and ai_rms < 0.012 and user_rms < vh_live.VH_VAD_SPEECH_RMS)
                         or session_ticks >= hard_rollover)
                ):
                    self._flush_ai_text()
                    old_sess = self._session
                    self._session = None
                    old_sess.close()
                    new_sess, roll_tick = self._open_ai_session(self.direction, is_pivot=True)
                    self._session = new_sess
                    session_ticks = 0
                    self.on_event({"type": "rollover", "elapsed_s": elapsed})
                    tick_idx += 1
                    elapsed, _ai_rms, _user_rms = _record_and_emit(tick_idx, roll_tick, silence_frame)
                    next_wall = time.monotonic()

            return self.record
        finally:
            self._flush_ai_text()
            sess = self._session
            self._session = None
            if sess is not None:
                sess.close()


def save_live_take_to_project(
    store: PodcastStore,
    project_id: str,
    record: LiveTakeRecord,
    *,
    chapter_title: str = "",
    target_scene_id: str = "",
) -> dict[str, Any]:
    """Persist a recorded Live Simulator conversation as a take on an existing chapter or as a new chapter."""
    if not record.frames_a or not record.frames_b:
        raise H3Error("No live audio frames were recorded yet.")

    raw_a = np.concatenate(record.frames_a)
    raw_b = np.concatenate(record.frames_b)
    stem_a, stem_b = haru_serving.apply_boundary_pad_and_fade(raw_a, raw_b, fade_ms=FADE_MS)
    pdir = store.project_dir(project_id)

    req_scene_id = str(target_scene_id or "").strip()
    saved_scene_id = ""
    saved_mode = "chapter"
    archived_take_id = ""

    def mutate(proj: dict[str, Any]) -> None:
        nonlocal saved_scene_id, saved_mode, archived_take_id
        scenes = proj.get("scenes") or []

        a_text = " ".join("".join(item.get("text_a") or "" for item in record.transcript_log).split()).strip()
        b_text = " ".join("".join(item.get("text_b") or "" for item in record.transcript_log).split()).strip()

        if req_scene_id:
            target = next((sc for sc in scenes if sc.get("scene_id") == req_scene_id), None)
            if target is None:
                raise H3Error(f"Scene '{req_scene_id}' not found in project.")
            archived = archive_current_scene_take(pdir, target)
            if isinstance(archived, dict):
                archived_take_id = str(archived.get("take_id") or "")
            pcm.write_wav(stem_a, SAMPLE_RATE_NATIVE, resolve_project_file(pdir, target["stems"]["host_a_wav"]))
            pcm.write_wav(stem_b, SAMPLE_RATE_NATIVE, resolve_project_file(pdir, target["stems"]["host_b_wav"]))
            target["duration_samples"] = int(len(stem_a))
            target["guidance_scale"] = round(float(record.direction.guidance_scale), 2)
            target["render_transcript"] = {
                "host_a": a_text[:4000],
                "host_b": b_text[:4000],
            }
            target["take_pinned"] = False
            reset_take_analysis(target)
            saved_scene_id = req_scene_id
            saved_mode = "take"
            return

        existing_ids = {sc["scene_id"] for sc in scenes}
        sid = next_scene_id(existing_ids, start=len(scenes) + 1)
        saved_scene_id = sid
        saved_mode = "chapter"

        title = " ".join(str(chapter_title or record.direction.topic or f"Live Session {len(scenes) + 1}").split())[:120]
        sit_parts = [p for p in (record.direction.topic, record.direction.background, record.direction.twist) if p]
        situation = "\n".join(sit_parts) or "Live improvised podcast conversation."
        dur_s = int(round(clamp(len(stem_a) / float(SAMPLE_RATE_NATIVE), 20.0, 300.0)))

        # Build concise outline summary from live transcript deltas if no guided beats were set.
        outline: list[dict[str, str]] = [dict(b) for b in (record.direction.beats or []) if b.get("text")]
        if not outline:
            if a_text:
                outline.append({"speaker": "host_a", "text": a_text[:300]})
            if b_text:
                outline.append({"speaker": "host_b", "text": b_text[:300]})

        scene = normalize_scene(
            {
                "scene_id": sid,
                "order": len(scenes),
                "title": title,
                "language": record.direction.language,
                "target_duration_s": dur_s,
                "duration_samples": int(len(stem_a)),
                "first_speaker": record.direction.first_speaker,
                "guidance_scale": record.direction.guidance_scale,
                "display_script": outline,
                "haru_cues": {
                    "background": record.direction.background,
                    "situation_a": situation,
                    "situation_b": situation,
                },
                "render_transcript": {
                    "host_a": a_text[:4000],
                    "host_b": b_text[:4000],
                },
            },
            len(scenes),
        )
        pcm.write_wav(stem_a, SAMPLE_RATE_NATIVE, resolve_project_file(pdir, scene["stems"]["host_a_wav"]))
        pcm.write_wav(stem_b, SAMPLE_RATE_NATIVE, resolve_project_file(pdir, scene["stems"]["host_b_wav"]))
        proj.setdefault("scenes", []).append(scene)

    updated = store.edit(project_id, mutate)
    return {
        "scene_id": saved_scene_id,
        "mode": saved_mode,
        "archived_take_id": archived_take_id,
        "duration_s": round(len(stem_a) / float(SAMPLE_RATE_NATIVE), 2),
        "project": updated,
    }


__all__ = [
    "DEFAULT_LIVE_SCENARIOS",
    "LIVE_ANTI_LOOP_COOLDOWN_TICKS",
    "LIVE_ANTI_LOOP_TEMPERATURE",
    "LIVE_CROSSFADE_MS",
    "LIVE_FRAME_PERIOD_S",
    "LIVE_MAX_DURATION_S",
    "LIVE_MP3_BITRATE_KBPS",
    "LIVE_PIVOT_MAX_WAIT_TICKS",
    "LIVE_PIVOT_PAUSE_TICKS",
    "LIVE_RING_FRAMES",
    "LIVE_ROLLOVER_HARD_TICKS",
    "LIVE_ROLLOVER_SOFT_TICKS",
    "LIVE_TEMPERATURE",
    "LIVE_TOP_K",
    "LIVE_TOP_P",
    "LIVE_TRANSCRIPT_HISTORY",
    "LiveDirection",
    "LiveInteractiveHostRunner",
    "LiveMp3Encoder",
    "LiveScenarioStore",
    "LiveSimulatorRunner",
    "LiveTakeRecord",
    "detect_repetition_loop",
    "live_rollover_ticks_for_context",
    "normalize_live_beats",
    "normalize_live_scenario",
    "save_live_take_to_project",
]
