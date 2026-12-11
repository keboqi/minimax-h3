"""Persistent Live Studio Scenario Preset Store (CRUD + built-in defaults)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from typing import Any
import uuid

from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error

from .schema import (
    DEFAULT_GUIDANCE_SCALE,
    GUIDANCE_RANGE,
    PodcastStore,
    atomic_write_json,
    clamp,
    normalize_language_code,
    parse_beat_at_s,
    path_lock,
)

_SCENARIO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

DEFAULT_LIVE_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "scenario_id": "ai_coders",
        "name": "Tech Debate: Will AI Replace Programmers?",
        "language": "en",
        "relationship": "Old tech-industry friends co-hosting a debate show—Host A loves bold founder bets while Host B keeps poking holes with real production scars.",
        "topic": "Will AI agents replace software engineers or turn everyone into a 10x systems architect?",
        "background": (
            "Both hosts have watched coding agents go from autocomplete to multi-file autonomous workflows over the past two years. "
            "Real engineers still spend huge time debugging architecture, edge cases, and product requirements, yet boilerplate code now writes itself in seconds."
        ),
        "persona_a": (
            "Optimistic, slightly mischievous tech founder who believes traditional hand-typed coding will feel like assembly language within five years. "
            "Loves bold predictions and playfully pokes at cautious engineers."
        ),
        "persona_b": (
            "Battle-scarred principal systems engineer who has debugged too many 3 AM production outages to buy pure hype. "
            "Sharp, witty, grounded in real failure stories, yet genuinely excited about better tooling."
        ),
        "twist": "Breaking news: a major tech company just announced it is replacing all junior coding interviews with live AI-orchestration debugging tests.",
        "beats": [
            {"speaker": "host_a", "cue": "Bold founder prediction on hand-typed code", "text": "Claim hand-typing syntax will feel like writing assembly within five years as autonomous agents ship full PRs."},
            {"speaker": "host_b", "cue": "Skeptical pushback + 3 AM outage story", "text": "Push back with a war story about a subtle production race condition where AI confidently wrote a plausible-looking bug."},
            {"speaker": "host_a", "cue": "Reframe role as 10x systems architect", "text": "Argue that debugging architecture and product judgment is exactly what frees every engineer to operate like a 10x architect."},
        ],
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
    {
        "scenario_id": "first_contact",
        "name": "Late-Night Sci-Fi: Mysterious Signal from Europa",
        "language": "en",
        "relationship": "Two longtime science-podcast co-hosts recording an urgent midnight reaction—Host A leaps to big cosmic possibilities while Host B playfully grounds them in physics.",
        "topic": "Late-night reaction to a mysterious repeating narrowband radio signal detected beneath Europa's ice shell",
        "background": (
            "Two science podcasters are recording an emergency midnight episode right after an observatory leaked a clean mathematical pulse sequence "
            "coming from Jupiter's moon Europa. Nobody knows yet whether it is a strange geophysical resonance, a forgotten probe, or something intelligent."
        ),
        "persona_a": (
            "Wonder-struck space enthusiast who immediately jumps to wild sci-fi possibilities, thinks about what humanity should reply, "
            "and gets carried away with excitement."
        ),
        "persona_b": (
            "Dry-humored astrophysicist who keeps pulling the conversation back to Occam's razor and natural explanations—"
            "even though you can hear she is secretly thrilled too."
        ),
        "twist": "Urgent live update: the observatory just noticed the signal shifted frequency right after Earth's deep-space radar pinged Jupiter.",
        "beats": [
            {"speaker": "host_a", "cue": "Excited midnight hook on the leaked pulse", "text": "Open urgently on the leaked repeating mathematical pulse from beneath Europa's ice shell and wonder if this is first contact."},
            {"speaker": "host_b", "cue": "Dry Occam's razor physics check", "text": "Ground the hype with natural possibilities like tidal cryovolcanism, magnetospheric harmonics, or a forgotten probe transponder."},
            {"speaker": "host_a", "cue": "Press on prime-number pattern + reply dilemma", "text": "Ask what it takes to rule out nature if the pulse counts primes, and debate whether humanity should even reply right away."},
        ],
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
    {
        "scenario_id": "startup_pitch",
        "name": "Comedy: Absurd Startup Pitch Meeting",
        "language": "en",
        "relationship": "Host A is a hyper-confident startup founder pitching a Series A round to Host B, a deadpan venture partner in a Silicon Valley boardroom.",
        "topic": "An absurdly over-engineered Silicon Valley startup pitch for 'AI-Powered Smart Toast'",
        "background": (
            "Host A is pitching a $40 million Series A round for a Wi-Fi-connected toaster that uses computer vision and cloud subscriptions "
            "to brown bread to each user's biometric mood. Host B is a skeptical venture partner trying not to laugh while asking basic business questions."
        ),
        "persona_a": (
            "Hyper-confident startup founder who speaks in grand Silicon Valley buzzwords about revolutionizing "
            "everyday breakfast routines and treats every ridiculous flaw as a bold breakthrough."
        ),
        "persona_b": (
            "Deadpan, razor-sharp investor who asks painfully practical questions, cracks up at the pricing tier, "
            "and keeps trying to figure out if this is a prank."
        ),
        "twist": "Mid-pitch curveball: the live demo toaster in the boardroom just locked its lid until you upgrade to the Platinum Crust subscription.",
        "beats": [
            {"speaker": "host_a", "cue": "Hyper-confident buzzword pitch opener", "text": "Pitch the $40M Series A for AI-Powered Smart Toast using computer vision and cloud subscriptions to match browning to biometric mood."},
            {"speaker": "host_b", "cue": "Deadpan investor reality check on price", "text": "Try not to laugh while asking why anyone would pay $29/month for a Wi-Fi toaster when a $20 dial already makes toast."},
            {"speaker": "host_a", "cue": "Spin outage flaw as revolutionary feature", "text": "Insist that 'bread-as-a-service' unlocks recurring carb telemetry and call offline mode 'legacy thinking'."},
        ],
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
    {
        "scenario_id": "zh_ai_creators",
        "name": "中文对谈：人工智能会取代人类创作者吗？",
        "language": "zh",
        "relationship": "相识多年的播客搭档，平时就爱就科技与创作针锋相对——一方重人文质感、一方重工具效率，互相吐槽又默契十足。",
        "topic": "当大模型能实时聊天、作曲、做短片，人类创作者真正不可替代的东西还剩什么？",
        "background": (
            "两位中文播客主理人正在录一场观点交锋的对谈。现在一个人用一台电脑十分钟就能做出配乐、分镜和双人播客，"
            "效率翻了十倍，但网上四平八稳、套路雷同的内容也越来越多，听众越来越容易审美疲劳。"
        ),
        "persona_a": (
            "温和而犀利的文化观察者，语速从容、带着幽默感，常从电影、播客和真实生活踩坑经历出发，"
            "认为机器能模仿套路却替代不了真实的痛点与个人视角，喜欢抛出让人愣一下的反问。"
        ),
        "persona_b": (
            "思维跳跃、风趣直接的产品设计师，语速轻快爱开玩笑，认为当年照相机没杀死绘画、智能手机反而催生了全民影像，"
            "喜欢拿身边普通人靠新工具逆袭的真实例子和冷幽默反驳悲观论调。"
        ),
        "twist": "突发插播：刚刷到一条热搜，一部全流程大模型生成的短片拿了海外影展人气奖，评论区彻底吵翻了。",
        "beats": [
            {"speaker": "host_a", "cue": "抛出创作同质化与审美疲劳", "text": "指出现在一个人十分钟就能做完配乐、分镜和播客，但网上四平八稳、套路雷同的内容越来越多，观众开始审美疲劳。"},
            {"speaker": "host_b", "cue": "拿照相机与手机历史反驳悲观论", "text": "拿照相机没杀死绘画、智能手机反倒催生全民影像反驳，举例身边普通人靠新工具低成本做出爆款作品。"},
            {"speaker": "host_a", "cue": "反问真正不可替代的个人视角", "text": "顺势反问：效率拉满之后，人类创作者最后拼的到底是技术门槛，还是真实的踩坑经历与冒犯感？"},
        ],
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
    {
        "scenario_id": "ja_conbini_talk",
        "name": "日本語トーク：コンビニのおにぎりはなぜ進化し続ける？",
        "language": "ja",
        "relationship": "食の話題で毎回盛り上がる仲の良いポッドキャスト共同ホスト。ツッコミ役とこだわり解説役として息の合った掛け合いをする。",
        "topic": "パリパリ海苔、約二十度の温度管理、ツナマヨ革命まで——身近なコンビニおにぎりに隠れた工夫と最強の推し具材対決",
        "background": (
            "二人の日本語ポッドキャスト進行役が、身近なコンビニおにぎりのおいしさの秘密を軽快に語り合う。"
            "食べる直前に巻くフィルム、冷めても硬くなりにくい約二十度前後の専用配送、ひと口目から具に当たる配置など、"
            "実は小さな一個に驚くほど細かな工夫が詰まっている。"
        ),
        "persona_a": (
            "落ち着いた低めの声でツッコミ役もこなす食いしん坊の進行役。大のツナマヨ・焼き鮭派で、"
            "工場生産の味には最初どこか半信半疑でいながら、裏話を聞くと素直に驚いて盛り上げる。"
        ),
        "persona_b": (
            "明るく歯切れのいい声のフードライター。塩むすびと紀州梅を愛するこだわり派で、"
            "相手の思い込みを笑いながら訂正し、温度管理や包装の工夫を具体的なエピソードで楽しく解説する。"
        ),
        "twist": "速報ネタ：ちょうど今日、有名シェフ監修の高級トリュフ卵かけおにぎりが五百円で発売されたと話題になっている。",
        "beats": [
            {"speaker": "host_a", "cue": "工場のおにぎりへの軽いツッコミ", "text": "大のツナマヨ好きとして切り出しつつ、工場で作るコンビニおにぎりって結局どれも同じではと軽くツッコミを入れる。"},
            {"speaker": "host_b", "cue": "笑いながら約二十度配送と海苔フィルムを解説", "text": "笑いながら訂正し、食べる直前に巻くフィルムと冷蔵庫より高い約二十度前後の専用配送の工夫を具体的に語る。"},
            {"speaker": "host_a", "cue": "驚きつつツナマヨ対塩むすび対決へ", "text": "裏話に素直に驚きつつ、最後はツナマヨ・鮭派と塩むすび・梅干し派で最強の一個を巡って楽しく火花を散らす。"},
        ],
        "first_speaker": "host_a",
        "guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "builtin": True,
    },
)


def _normalize_scenario_beats(raw: Any) -> list[dict[str, Any]]:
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


def normalize_live_scenario(raw: dict[str, Any], *, fallback_id: str | None = None) -> dict[str, Any]:
    raw_id = str(raw.get("scenario_id") or fallback_id or f"scn_{uuid.uuid4().hex[:8]}").strip()
    scenario_id = raw_id if _SCENARIO_ID_RE.match(raw_id) else f"scn_{uuid.uuid4().hex[:8]}"
    topic = str(raw.get("topic") or "").strip()[:400]
    name = " ".join(str(raw.get("name") or topic or "Untitled Scenario").split())[:120] or "Untitled Scenario"
    first = str(raw.get("first_speaker") or "host_a").strip().lower()
    if first not in {"host_a", "host_b"}:
        first = "host_a"
    raw_cfg = raw.get("guidance_scale")
    try:
        cfg = float(raw_cfg) if raw_cfg is not None else DEFAULT_GUIDANCE_SCALE
    except (TypeError, ValueError):
        cfg = DEFAULT_GUIDANCE_SCALE
    cfg = round(clamp(cfg, *GUIDANCE_RANGE), 2)
    lang = normalize_language_code(raw.get("language"), allow_auto=False, allow_inherit=True)
    return {
        "scenario_id": scenario_id,
        "name": name,
        "language": lang,
        "relationship": str(raw.get("relationship") or "").strip()[:400],
        "topic": topic,
        "background": str(raw.get("background") or "").strip()[:3000],
        "persona_a": str(raw.get("persona_a") or "").strip()[:1500],
        "persona_b": str(raw.get("persona_b") or "").strip()[:1500],
        "twist": str(raw.get("twist") or "").strip()[:500],
        "beats": _normalize_scenario_beats(raw.get("beats")),
        "first_speaker": first,
        "guidance_scale": cfg,
        "builtin": bool(raw.get("builtin", False)),
        "updated_at": str(raw.get("updated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds")),
    }


class LiveScenarioStore:
    """Thread-safe JSON persistence for Live Studio scenarios at `<podcasts_dir>/live_scenarios.json`."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.file_path = self.root_dir / "live_scenarios.json"
        self._lock = path_lock(self.file_path)

    @classmethod
    def for_runtime(cls, runtime: RuntimeConfig) -> "LiveScenarioStore":
        return cls(PodcastStore.for_runtime(runtime).root)

    def _write_unlocked(self, items: list[dict[str, Any]]) -> None:
        atomic_write_json(self.file_path, {"scenarios": items})

    def _read_unlocked(self) -> list[dict[str, Any]]:
        if not self.file_path.is_file():
            seeded = [normalize_live_scenario(item) for item in DEFAULT_LIVE_SCENARIOS]
            self._write_unlocked(seeded)
            return seeded
        try:
            raw_text = self.file_path.read_text(encoding="utf-8")
        except OSError as exc:
            # Never overwrite an existing scenario file on transient I/O or lock errors.
            raise H3Error(f"Could not read live scenarios: {exc}") from exc
        try:
            data = json.loads(raw_text)
        except ValueError:
            # Preserve corrupt file for manual recovery before reseeding defaults.
            backup = self.file_path.with_suffix(".json.corrupt")
            try:
                shutil.copy2(self.file_path, backup)
            except OSError:
                pass
            seeded = [normalize_live_scenario(item) for item in DEFAULT_LIVE_SCENARIOS]
            self._write_unlocked(seeded)
            return seeded

        raw_list = data.get("scenarios") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in raw_list:
            if not isinstance(entry, dict):
                continue
            norm = normalize_live_scenario(entry)
            if norm["scenario_id"] in seen:
                norm["scenario_id"] = f"scn_{uuid.uuid4().hex[:8]}"
            seen.add(norm["scenario_id"])
            out.append(norm)
        return out

    def list_scenarios(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_unlocked()

    def get(self, scenario_id: str) -> dict[str, Any]:
        with self._lock:
            for item in self._read_unlocked():
                if item["scenario_id"] == scenario_id:
                    return item
        raise H3Error(f'Live scenario "{scenario_id}" was not found.')

    def create(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            items = self._read_unlocked()
            existing_ids = {item["scenario_id"] for item in items}
            norm = normalize_live_scenario({**payload, "builtin": False})
            if norm["scenario_id"] in existing_ids:
                norm["scenario_id"] = f"scn_{uuid.uuid4().hex[:8]}"
            norm["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            items.insert(0, norm)
            self._write_unlocked(items)
            return norm

    def update(self, scenario_id: str, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            items = self._read_unlocked()
            for idx, item in enumerate(items):
                if item["scenario_id"] == scenario_id:
                    merged = {**item, **patch, "scenario_id": scenario_id}
                    norm = normalize_live_scenario(merged, fallback_id=scenario_id)
                    norm["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    items[idx] = norm
                    self._write_unlocked(items)
                    return norm
        raise H3Error(f'Live scenario "{scenario_id}" was not found.')

    def delete(self, scenario_id: str) -> None:
        with self._lock:
            items = self._read_unlocked()
            kept = [item for item in items if item["scenario_id"] != scenario_id]
            if len(kept) == len(items):
                raise H3Error(f'Live scenario "{scenario_id}" was not found.')
            self._write_unlocked(kept)

    def reset_defaults(self) -> list[dict[str, Any]]:
        with self._lock:
            items = self._read_unlocked()
            by_id = {item["scenario_id"]: item for item in items}
            for default in DEFAULT_LIVE_SCENARIOS:
                sid = default["scenario_id"]
                by_id[sid] = normalize_live_scenario(default, fallback_id=sid)
            # Keep user custom scenarios first, followed by built-in defaults in canonical order.
            default_ids = {d["scenario_id"] for d in DEFAULT_LIVE_SCENARIOS}
            restored = [item for item in items if item["scenario_id"] not in default_ids]
            restored.extend(by_id[d["scenario_id"]] for d in DEFAULT_LIVE_SCENARIOS)
            self._write_unlocked(restored)
            return restored
