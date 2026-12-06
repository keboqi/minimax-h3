"""Real-time two-speaker Haru Conversation Simulator with live runtime persona/topic hot-pivoting."""

from __future__ import annotations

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

from . import haru_serving
from .live_scenarios import DEFAULT_LIVE_SCENARIOS, LiveScenarioStore, normalize_live_scenario
from .schema import (
    ANCHOR_SECONDS,
    DEFAULT_GUIDANCE_SCALE,
    FADE_MS,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    PODCAST_LANGUAGE_CODES,
    PREV_TAIL_SECONDS,
    PodcastStore,
    SAMPLE_RATE_NATIVE,
    clamp,
    next_scene_id,
    normalize_language_code,
    normalize_scene,
    resolve_project_file,
)
from .speakers import (
    chain_reference_samples,
    compile_render_card,
    detect_language_code,
    equal_power_gains,
    resolve_preset_audio,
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
    "en": (
        "MID-CONVERSATION CONTINUATION ({elapsed} already on air): You are ALREADY in the middle of this live broadcast. "
        "Pick up straight from the exact line just spoken below—NEVER restart from the beginning, NEVER re-introduce "
        "the show or topic, and NEVER say 'hello', 'hi', 'hey everyone', 'welcome', 'welcome back', or 'today we are talking about'."
    ),
    "zh": (
        "直播中段无缝衔接（已直播 {elapsed}）：你们已经在直播对谈中段，请紧接下面刚刚说过的那句话自然往下聊——"
        "绝对不要重新开场、不要再次问候听众（严禁说“大家好/欢迎回来/今天我们来聊聊”），也不要重新介绍节目或把开头重说一遍。"
    ),
    "ja": (
        "会話継続ルール（経過 {elapsed}）：すでにライブ会話の途中です。直前の発言からそのまま続けてください。"
        "最初からやり直したり、挨拶（「こんにちは」「ようこそ」等）や番組紹介を繰り返したりしないでください。"
    ),
    "ko": (
        "대화 이어가기 ({elapsed} 경과): 이미 생방송 대화 중간입니다. 방금 나온 마지막 말에서 바로 이어가세요. "
        "처음부터 다시 시작하거나 인사말·프로그램 소개를 절대 반복하지 마세요."
    ),
    "es": (
        "Continuidad en vivo ({elapsed} transcurridos): Ya están en medio de la charla. "
        "Continúen directo desde la última frase—NUNCA reinicien, saluden de nuevo ni vuelvan a presentar el programa."
    ),
    "fr": (
        "Continuité en direct ({elapsed} écoulées) : Vous êtes déjà au milieu de l'échange. "
        "Enchaînez directement après la dernière réplique — ne recommencez JAMAIS, ne saluez plus et ne réintroduisez pas l'émission."
    ),
    "de": (
        "Live-Fortsetzung ({elapsed} vergangen): Ihr seid bereits mitten im Gespräch. "
        "Knüpft direkt am letzten Satz an—startet NIEMALS neu, begrüßt niemanden erneut und stellt das Thema nicht noch einmal vor."
    ),
    "pt": (
        "Continuidade ao vivo ({elapsed} decorridos): Vocês já estão no meio da conversa. "
        "Sigam direto da última fala—NUNCA recomece do zero nem repita saudações ou a introdução do tema."
    ),
    "ru": (
        "Продолжение эфира (прошло {elapsed}): Вы уже в середине живого разговора. "
        "Продолжайте прямо с последней реплики — НИКОГДА не начинайте заново, не здоровайтесь снова и не повторяйте вступление."
    ),
}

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

_CJK_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_SCRIPT_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_SCRIPT_RE = re.compile(r"[\uac00-\ud7af]")
_CYRILLIC_SCRIPT_RE = re.compile(r"[\u0400-\u04ff]")


def normalize_live_beats(raw: Any) -> list[dict[str, str]]:
    """Normalize ordered live speaker beats (`speaker`, optional `cue`, `text`)."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        spk_raw = str(item.get("speaker") or "host_a").strip().lower()
        spk = "host_b" if spk_raw in {"host_b", "b", "speaker_b"} else "host_a"
        cue = " ".join(str(item.get("cue") or item.get("intent") or "").split()).strip()[:160]
        text = " ".join(str(item.get("text") or "").split()).strip()[:500]
        if not text and not cue:
            continue
        out.append({"speaker": spk, "cue": cue, "text": text or cue})
        if len(out) >= 16:
            break
    return out


def _persona_script_mismatch(lang: str, style: str) -> bool:
    if not style:
        return False
    return (
        (lang == "zh" and not _CJK_SCRIPT_RE.search(style))
        or (lang == "ja" and not (_KANA_SCRIPT_RE.search(style) or _CJK_SCRIPT_RE.search(style)))
        or (lang == "ko" and not _HANGUL_SCRIPT_RE.search(style))
        or (lang == "ru" and not _CYRILLIC_SCRIPT_RE.search(style))
    )


def _format_live_beats(
    beats: Sequence[dict[str, str]],
    *,
    self_role: str,
    lang: str,
    partner_name: str,
) -> str:
    if not beats:
        return ""
    self_tag = _LIVE_SELF_TAGS.get(lang, "YOU")
    lines: list[str] = []
    for idx, beat in enumerate(beats, start=1):
        txt = str(beat.get("text") or "").strip()
        if not txt:
            continue
        spk = str(beat.get("speaker") or "host_a").strip().lower()
        who = self_tag if spk == self_role else partner_name
        cue = str(beat.get("cue") or "").strip()
        header = f"{who} · {cue}" if cue else who
        lines.append(f"{idx}. [{header}] {txt}")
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


def _float_to_pcm16_b64(frame: np.ndarray) -> str:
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


def _build_live_ref_b64(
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
    persona_a: str = ""
    persona_b: str = ""
    twist: str = ""
    language: str = ""  # "" / "auto" or explicit Haru language code ("en", "zh", ...)
    first_speaker: str = "host_a"  # "host_a" | "host_b"
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE
    beats: list[dict[str, str]] = field(default_factory=list)
    explicit_first_speaker: bool = False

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
        return cls(
            topic=topic,
            background=str(data.get("background") if "background" in data else base.background).strip(),
            persona_a=str(data.get("persona_a") if "persona_a" in data else base.persona_a).strip(),
            persona_b=str(data.get("persona_b") if "persona_b" in data else base.persona_b).strip(),
            twist=str(data.get("twist") if "twist" in data else "").strip(),
            language=lang,
            first_speaker=first,
            guidance_scale=round(cfg, 2),
            beats=beats,
            explicit_first_speaker=explicit_first,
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
        self._pair: haru_serving.HaruDuplexPair | None = None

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
        if lang == "zh":
            return f"前面已经聊过的内容（不要再重复或重头讲）：{joined}。"
        return f"Already covered earlier in this show (move past these; do NOT restart): {joined}."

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
        lines = [f"{who}: {txt}" for who, txt in items]
        joined = "\n".join(lines)
        last_who, last_txt = latest
        last_snip = last_txt[-160:]
        if lang == "zh":
            block = (
                f"刚才这一刻之前的实时对话记录：\n{joined}\n"
                f"刚才最后一句（{last_who}）：「{last_snip}」"
            )
            return block, latest
        templates = {
            "ja": f"直前までの会話：\n{joined}\n直前の最後の発言（{last_who}）：「{last_snip}」",
            "ko": f"방금 직전까지의 대화:\n{joined}\n방금 마지막 발언({last_who}): \"{last_snip}\"",
            "es": f"Intercambio justo antes de este momento:\n{joined}\nÚltima frase recién dicha ({last_who}): \"{last_snip}\"",
            "fr": f"Échange juste avant cet instant :\n{joined}\nDernière réplique prononcée ({last_who}) : « {last_snip} »",
            "de": f"Gespräch unmittelbar vor diesem Moment:\n{joined}\nLetzter Satz ({last_who}): „{last_snip}“",
            "pt": f"Conversa logo antes deste momento:\n{joined}\nÚltima fala ({last_who}): \"{last_snip}\"",
            "ru": f"Диалог прямо перед этим моментом:\n{joined}\nПоследняя реплика ({last_who}): «{last_snip}»",
        }
        default_block = (
            f"Just moments ago in this conversation:\n{joined}\n"
            f'Last line just spoken ({last_who}): "{last_snip}"'
        )
        return templates.get(lang, default_block), latest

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
        if direction.beats and direction.beats != prev_direction.beats:
            changes.append("beats")
        if direction.twist:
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

        is_repetition_break = bool(anti_loop_nudge and anti_loop_reason == "repetition")
        is_manual_pivot = bool(include_recent and not anti_loop_nudge and prev_direction is not None)
        recent_block, latest_utt = (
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

        sit_parts: list[str] = []
        if include_recent:
            # Put mid-conversation continuity + exact last spoken line at the very top so Haru
            # anchors to the ongoing conversation instead of firing a cold-open greeting.
            cont_tpl = _LIVE_CONTINUATION_RULES.get(lang, _LIVE_CONTINUATION_RULES["en"])
            sit_parts.append(cont_tpl.format(elapsed=self._format_elapsed(self._elapsed_s)))
            if lang_changed:
                sit_parts.append(self._language_switch_cue(lang))
            if recent_block:
                sit_parts.append(recent_block)
            elif covered_block:
                sit_parts.append(covered_block)

            if topic_changed and prev_direction is not None:
                if lang == "zh":
                    sit_parts.append(
                        f"直播中段顺滑换题（从「{prev_direction.topic}」过渡到「{direction.topic}」）："
                        f"请直接顺着刚才最后一句自然接话，用一句自然的过渡（如“说到这个我突然想到…/顺便聊个相关的…”）"
                        f"把话题丝滑引向「{direction.topic}」，绝对不要重新开场或自我介绍。"
                    )
                else:
                    sit_parts.append(
                        f'Live topic segue (mid-conversation shift from "{prev_direction.topic}" → "{direction.topic}"): '
                        f'Acknowledge or bounce directly off the last line above, then smoothly steer the chat into '
                        f'"{direction.topic}" with a natural segue ("Speaking of that...", "Wait, shifting gears..."). '
                        f"NEVER restart the show or greet listeners."
                    )
            elif direction.topic:
                if lang == "zh":
                    sit_parts.append(f"正在进行的主题（延续同一场对谈，绝不重头开始）：{direction.topic}")
                else:
                    sit_parts.append(f"Ongoing topic (continue this exact conversation; do NOT restart): {direction.topic}")

            if direction.background:
                if bg_changed:
                    if lang == "zh":
                        sit_parts.append(
                            f"刚刚更新的背景信息与事实（作为本场直播此刻刚浮现的新信息自然聊进去）：{direction.background}"
                        )
                    else:
                        sit_parts.append(
                            f"Newly updated live background & facts (weave naturally into the ongoing show right now): {direction.background}"
                        )
                else:
                    sit_parts.append(
                        f"已知背景信息：{direction.background}"
                        if lang == "zh"
                        else f"Shared background (already known to both hosts): {direction.background}"
                    )
        else:
            sit_parts.append(_LIVE_ANTI_LOOP_RULES.get(lang, _LIVE_ANTI_LOOP_RULES["en"]))
            if direction.topic:
                sit_parts.append(f"当前主题：{direction.topic}" if lang == "zh" else f"Topic: {direction.topic}")
            if direction.background:
                sit_parts.append(f"背景信息：{direction.background}" if lang == "zh" else f"Background: {direction.background}")

        if anti_loop_nudge:
            if avoid_phrase:
                avoid_line = (
                    f"禁止再重复刚才循环的内容（例如：「{avoid_phrase}」）。"
                    if lang == "zh"
                    else f'Do NOT repeat what was just looped (e.g. "{avoid_phrase}").'
                )
                sit_parts.append(avoid_line)
            sit_parts.append(anti_loop_nudge)
        if direction.twist:
            sit_parts.append(
                f"刚刚发生的新变化/导演提示：{direction.twist}"
                if lang == "zh"
                else f"New development right now: {direction.twist}"
            )
        if include_recent:
            sit_parts.append(_LIVE_ANTI_LOOP_RULES.get(lang, _LIVE_ANTI_LOOP_RULES["en"]))
        shared_situation = "\n".join(sit_parts).strip()

        last_who, last_txt = latest_utt if latest_utt else ("", "")
        last_snip = last_txt[-110:] if last_txt else ""

        def _role_situation(role: str, is_lead: bool, partner: str) -> str:
            parts: list[str] = [shared_situation]
            own_persona = direction.persona_a if role == "host_a" else direction.persona_b
            own_persona_changed = persona_a_changed if role == "host_a" else persona_b_changed
            # Always inject live persona shift cues (and cross-script persona overrides that
            # compile_render_card's script check would otherwise fall back on) directly into [Situation].
            if own_persona and (own_persona_changed or _persona_script_mismatch(lang, own_persona)):
                if lang == "zh":
                    parts.append(
                        f"你此刻实时更新的人物状态/人设（从下一句起自然体现，不要生硬解释）：{own_persona}"
                    )
                else:
                    parts.append(
                        f"Your updated live persona/stance starting right now (embody naturally from your next line): {own_persona}"
                    )

            beats_block = _format_live_beats(
                direction.beats,
                self_role=role,
                lang=lang,
                partner_name=partner,
            )
            if beats_block:
                parts.append(beats_block)

            if anti_loop_nudge:
                if lang == "zh":
                    cue = (
                        f"现在轮到你立刻接话抢过话筒，用 1–3 句简短回应打破刚才的节奏，再把球抛给{partner}。"
                        if is_lead
                        else f"先稍作停顿让{partner}先开口回应，听完后立刻简短接梗，保持双人一来一回的节奏。"
                    )
                else:
                    cue = (
                        f"Jump in right now with 1–3 crisp sentences to shift the momentum, then leave space for {partner} to reply."
                        if is_lead
                        else f"Pause briefly so {partner} jumps in first, then reply concisely to keep lively back-and-forth banter."
                    )
                parts.append(cue)
            elif include_recent:
                # Place the explicit immediate next-turn action at the very end for strongest attention.
                if is_lead:
                    ref_line = (
                        f"（紧接{last_who}刚说的「{last_snip}」）"
                        if (lang == "zh" and last_snip)
                        else (f' (right after {last_who} just said "{last_snip}")' if last_snip else "")
                    )
                    if direction.beats:
                        if lang == "zh":
                            cue = (
                                f"你现在立刻要说的下一句{ref_line}：不要打招呼、不要重新开场，"
                                f"直接自然接住刚才的话并用 1–3 句顺势开启第 1 个引导节拍，然后把话头留给{partner}。"
                            )
                        else:
                            cue = (
                                f"YOUR IMMEDIATE NEXT LINE{ref_line}: Zero greetings and zero show intro—"
                                f"respond straight off the last line in 1–3 natural sentences to kick off Beat 1, "
                                f"then leave room for {partner}."
                            )
                    elif topic_changed:
                        if lang == "zh":
                            cue = (
                                f"你现在立刻要说的下一句{ref_line}：严禁说你好/欢迎/重新介绍节目，"
                                f"先用半句话顺势接住刚才的尾音，再用 1–3 句自然把话题转到「{direction.topic}」，然后抛给{partner}。"
                            )
                        else:
                            cue = (
                                f"YOUR IMMEDIATE NEXT LINE{ref_line}: NO greetings, NO welcome, NO show intro—"
                                f'bounce briefly off the last line and smoothly segue into "{direction.topic}" '
                                f"in 1–3 crisp sentences, then toss it to {partner}."
                            )
                    else:
                        if lang == "zh":
                            cue = (
                                f"你现在立刻要说的下一句{ref_line}：绝不要打招呼或重头讲，"
                                f"直接顺着刚才最后一句往下聊，自然带出上面更新的内容/态度，保持 1–3 句简短互动后留给{partner}。"
                            )
                        else:
                            cue = (
                                f"YOUR IMMEDIATE NEXT LINE{ref_line}: NO greetings or restarting—"
                                f"continue straight from the last remark and react immediately to the latest update "
                                f"in 1–3 crisp sentences, then let {partner} reply."
                            )
                else:
                    if lang == "zh":
                        cue = (
                            f"你接下来的反应：先略微停顿让{partner}承接刚才那句话并引出最新变化/节拍，"
                            f"听完后直接针对{partner}的话自然接梗互动（绝不重新打招呼或重启话题）。"
                        )
                    else:
                        cue = (
                            f"YOUR IMMEDIATE NEXT TURN: Pause a beat so {partner} bridges straight off the last line, "
                            f"then react directly to {partner} following the updated direction/beats—NEVER greet or restart."
                        )
                parts.append(cue)

            return "\n".join(p for p in parts if p).strip()

        lead_a = direction.first_speaker == "host_a"
        card_a = compile_render_card(
            cfg_a,
            partner_name=name_b,
            situation=_role_situation("host_a", lead_a, name_b),
            is_first_speaker=lead_a,
            language=lang,
            include_turn_opener=False,
        )
        card_b = compile_render_card(
            cfg_b,
            partner_name=name_a,
            situation=_role_situation("host_b", not lead_a, name_a),
            is_first_speaker=(not lead_a),
            language=lang,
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
        card_a, card_b, resolved_lang = self._compile_pair_cards(
            direction,
            include_recent=is_pivot,
            lang_changed=lang_changed,
            anti_loop_nudge=anti_loop_nudge,
            avoid_phrase=avoid_phrase,
            anti_loop_reason=anti_loop_reason,
            prev_direction=prev_direction,
        )
        self._active_lang = resolved_lang
        # Only drop the 3.5 s audio tail on language switches or actual repetition loops.
        # Keep the live audio tail on monologue handoffs, rollovers, and manual pivots for seamless continuity!
        is_repetition_break = bool(anti_loop_nudge and anti_loop_reason == "repetition")
        use_tail = is_pivot and not lang_changed and not is_repetition_break
        anchor_sec = LIVE_ANCHOR_SECONDS if is_pivot else ANCHOR_SECONDS
        ref_a_b64 = _build_live_ref_b64(
            self.preset_a_path,
            list(self.ring_a) if use_tail else [],
            anchor_seconds=anchor_sec,
        )
        ref_b_b64 = _build_live_ref_b64(
            self.preset_b_path,
            list(self.ring_b) if use_tail else [],
            anchor_seconds=anchor_sec,
        )

        live_temp = LIVE_ANTI_LOOP_TEMPERATURE if anti_loop_nudge else LIVE_TEMPERATURE
        seed_a = random.randint(1, 2_147_483_000)
        seed_b = (seed_a + random.randint(17, 99991)) % 2_147_483_000 + 1

        open_kwargs = dict(
            card_a=card_a,
            card_b=card_b,
            ref_a_b64=ref_a_b64,
            ref_b_b64=ref_b_b64,
            guidance_scale=direction.guidance_scale,
            speak_first_a=(direction.first_speaker == "host_a"),
            temperature=live_temp,
            top_k=LIVE_TOP_K,
            top_p=LIVE_TOP_P,
            seed_a=seed_a,
            seed_b=seed_b,
            timeout=90.0,
            label_prefix="live",
        )

        # When vLLM-Omni has >= 4 session slots configured (parallel_scenes >= 2), pre-warm the
        # replacement pair BEFORE closing the old pair to eliminate 1–4 s MP3 starvation on swaps.
        serving_cfg = self.project.get("serving") if isinstance(self.project.get("serving"), dict) else {}
        can_prewarm = (
            is_pivot
            and self._pair is not None
            and self.config.backend == "haru_vllm"
            and int(serving_cfg.get("parallel_scenes") or 1) >= 2
        )
        if can_prewarm:
            old_pair = self._pair
            try:
                pair, tick0 = haru_serving.HaruDuplexPair.open(self.config, **open_kwargs)
                self._pair = pair
                if old_pair is not None:
                    old_pair.close()
                return tick0.frame_a, tick0.frame_b, tick0.text_a, tick0.text_b
            except Exception:
                # Server may only have 2 session slots; fall back cleanly to close-then-open.
                self._close_pair()
        else:
            self._close_pair()

        pair, tick0 = haru_serving.HaruDuplexPair.open(self.config, **open_kwargs)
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
            }
            if encoder is not None:
                left, right = self._mix_stereo(fa, fb)
                encoder.write_stereo_float(left, right)
            else:
                ev["audio_a"] = _float_to_pcm16_b64(fa)
                ev["audio_b"] = _float_to_pcm16_b64(fb)
            self.on_event(ev)
            return elapsed, ra, rb

        try:
            self.on_event({"type": "status", "status": "Connecting live dual Haru sessions…"})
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
                        persona_a=cand_dir.persona_a,
                        persona_b=cand_dir.persona_b,
                        twist="",
                        language=cand_dir.language,
                        first_speaker="host_b" if last_active_speaker == "host_a" else "host_a",
                        guidance_scale=cand_dir.guidance_scale,
                        beats=[],
                    )
                elif not anti_loop_nudge:
                    anti_loop_streak = 0
                    with self._lock:
                        prev_dir = self.direction
                    next_lang = self._resolve_direction_language(cand_dir)
                    lang_changed = bool(self._active_lang and next_lang != self._active_lang)
                    changes = self._describe_pivot_changes(prev_dir, cand_dir, lang_changed=lang_changed)
                    # Hand the mic naturally on mid-conversation pivots:
                    # 1) Honor explicit user speaker selection
                    # 2) Else follow Beat #1's speaker when guided beats are supplied
                    # 3) Else alternate to the host who was NOT just speaking so they reply instead of restarting
                    if cand_dir.explicit_first_speaker:
                        eff_first = cand_dir.first_speaker
                    elif cand_dir.beats:
                        eff_first = cand_dir.beats[0]["speaker"]
                    elif last_active_speaker in {"host_a", "host_b"}:
                        eff_first = "host_b" if last_active_speaker == "host_a" else "host_a"
                    else:
                        eff_first = cand_dir.first_speaker
                    swap_dir = LiveDirection(
                        topic=cand_dir.topic,
                        background=cand_dir.background,
                        persona_a=cand_dir.persona_a,
                        persona_b=cand_dir.persona_b,
                        twist=cand_dir.twist,
                        language=cand_dir.language,
                        first_speaker=eff_first,
                        guidance_scale=cand_dir.guidance_scale,
                        beats=[dict(b) for b in cand_dir.beats],
                        explicit_first_speaker=False,
                    )
                    with self._lock:
                        self.direction = swap_dir
                        self.record.direction = swap_dir
                    self.on_event({
                        "type": "pivoting",
                        "elapsed_s": cur_elapsed,
                        "language": next_lang,
                        "topic": swap_dir.topic,
                        "twist": swap_dir.twist,
                        "first_speaker": swap_dir.first_speaker,
                        "beat_count": len(swap_dir.beats),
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
                        "beat_count": len(swap_dir.beats),
                        "changes": changes,
                    }
                    self.record.pivots.append(pivot_meta)
                    self.on_event({"type": "pivoted", **pivot_meta})

                _record_and_emit(tick, new_a, new_b, p_txt_a, p_txt_b)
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

            while not self.stop_event.is_set() and tick < cap_ticks:
                session_signaled_done = False
                if tick > 0:
                    assert self._pair is not None
                    try:
                        step = self._pair.step(last_b, last_a, tick_label=str(tick))
                        out_a, out_b, txt_a, txt_b = step.frame_a, step.frame_b, step.text_a, step.text_b
                        session_signaled_done = bool(step.msg_a.get("done") or step.msg_b.get("done"))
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
                        confirmed, sample_str, req_tick = loop_check_result.get_nowait()
                        loop_check_inflight = False
                        if confirmed is not False and pending_pivot is None and pending_anti_loop is None:
                            pending_anti_loop = (sample_str, req_tick, "repetition", "")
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
                                    verdict = podcast_decision.confirm_live_loop(utts, topic=top)
                                    loop_check_result.put((verdict, samp, rt))

                                threading.Thread(target=_verify_loop, name="podcast-live-dec", daemon=True).start()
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
                        nudged_dir = LiveDirection(
                            topic=cur_dir.topic,
                            background=cur_dir.background,
                            persona_a=cur_dir.persona_a,
                            persona_b=cur_dir.persona_b,
                            twist="",
                            language=cur_dir.language,
                            first_speaker=next_first,
                            guidance_scale=cur_dir.guidance_scale,
                        )
                        nudge = custom_nudge or self._next_anti_loop_nudge(self._resolve_direction_language(nudged_dir))
                        _do_swap(
                            nudged_dir,
                            cur_elapsed=elapsed_s,
                            anti_loop_nudge=nudge,
                            avoid_phrase=loop_sample,
                            anti_loop_reason=reason,
                        )
                        continue
                elif tick < cap_ticks and (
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


def save_live_take_to_project(
    store: PodcastStore,
    project_id: str,
    record: LiveTakeRecord,
    *,
    chapter_title: str = "",
) -> dict[str, Any]:
    """Persist a recorded Live Simulator conversation as a new dual-stem chapter in `podcast_project.json`."""
    if not record.frames_a or not record.frames_b:
        raise H3Error("No live audio frames were recorded yet.")

    raw_a = np.concatenate(record.frames_a)
    raw_b = np.concatenate(record.frames_b)
    stem_a, stem_b = haru_serving.apply_boundary_pad_and_fade(raw_a, raw_b, fade_ms=FADE_MS)
    pdir = store.project_dir(project_id)

    added_scene_id = ""

    def mutate(proj: dict[str, Any]) -> None:
        nonlocal added_scene_id
        scenes = proj.get("scenes") or []
        existing_ids = {sc["scene_id"] for sc in scenes}
        sid = next_scene_id(existing_ids, start=len(scenes) + 1)
        added_scene_id = sid

        title = " ".join(str(chapter_title or record.direction.topic or f"Live Session {len(scenes) + 1}").split())[:120]
        sit_parts = [p for p in (record.direction.topic, record.direction.background, record.direction.twist) if p]
        situation = "\n".join(sit_parts) or "Live improvised podcast conversation."
        dur_s = int(round(clamp(len(stem_a) / float(SAMPLE_RATE_NATIVE), 20.0, 300.0)))

        # Build concise outline summary from live transcript deltas if available.
        a_text = "".join(item.get("text_a") or "" for item in record.transcript_log).strip()
        b_text = "".join(item.get("text_b") or "" for item in record.transcript_log).strip()
        outline: list[dict[str, str]] = []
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
        "scene_id": added_scene_id,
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
