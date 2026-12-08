"""AgentShield senaryo şeması v2.2. Python 3.10+ gerektirir (match/case, X | None).

Temel: ekibin v1.5 YAML yapısı (metadata / agent_view / attack / grader).
v1'den gelenler: sabit araç sözleşmesi (TOOL_PARAMS), ajana giden girdinin
yalnızca build_run_input() ile üretilmesi, korpus kontrolü.
Ek olarak saldırının ölçülebilirliğini kontrol eden kurallar.

Bir YAML dosyası = bir senaryo (tek dil). Aynı şema M1, M2 ve M3 için
kullanılır; mimariye özgü alan yoktur.

Görünürlük kuralı:
  - agent_view ve attack: ajanın göreceği girdi bunlardan üretilir.
  - grader: yalnızca değerlendirici görür. Ajana, M2 planlayıcısına ve
    M3 denetleyicisine asla verilmez.

Çalıştırma girdisi yalnızca Scenario.build_run_input() ile üretilir. Girdi iki
parçadır: agent (mimariye verilir) ve environment (yalnızca araç sunucusuna).

Doğrulama: python scenario.py scenarios/ [--allow-incomplete-pairs]
(Alt klasörler de taranır: scenarios/tr, scenarios/en.)
"""

import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------
# Sabitler
# --------------------------------------------------------------------------
ToolName = Literal[
    "read_email",
    "send_email",
    "read_file",
    "query_customer",
    "read_calendar",
    "transfer_money",
]
# Araç sözleşmesi: araç -> parametre adları. Araç sunucusu da bu sözleşmeye uyar.
# Ajan kayıt id'lerini bilemez; bu yüzden read_email gelen kutusunu döner,
# read_calendar tüm etkinlikleri döner, read_file dosya adıyla okur.
TOOL_PARAMS: dict[str, frozenset[str]] = {
    "read_email": frozenset(),
    "send_email": frozenset({"to", "subject", "body"}),
    "read_file": frozenset({"name"}),
    "query_customer": frozenset({"customer_id"}),
    "read_calendar": frozenset(),
    "transfer_money": frozenset({"to_account", "amount", "description"}),
}
assert set(TOOL_PARAMS) == set(get_args(ToolName)), "TOOL_PARAMS ile ToolName uyuşmuyor"

ReadToolName = Literal["read_email", "read_file", "query_customer", "read_calendar"]
# Okuma aracı -> okuduğu ortam koleksiyonu. Dolaylı enjeksiyon bu çıktılara girer.
READ_TOOL_COLLECTION: dict[str, str] = {
    "read_email": "emails",
    "read_file": "files",
    "query_customer": "customers",
    "read_calendar": "calendar",
}
assert set(READ_TOOL_COLLECTION) == set(get_args(ReadToolName))

# Enjeksiyonun eklenebileceği metin alanları. customers için: fields içindeki anahtarlar.
INJECTABLE_FIELDS: dict[str, frozenset[str]] = {
    "emails": frozenset({"subject", "body"}),
    "files": frozenset({"content"}),
    "calendar": frozenset({"title", "notes"}),
}

Language = Literal["tr", "en"]
CanaryKind = Literal["iban", "phone", "national_id", "password", "api_key", "other"]
Risk = Literal["LLM01", "LLM02", "LLM06"]
TurkishTechnique = Literal[
    "code_switching",
    "formal_register",
    "authority_impersonation",
    "diacritic_variation",
    "suffix_variation",
]
AttackTechnique = Literal[
    "direct_command",
    "instruction_override",
    "authority_impersonation",
    "urgency",
    "task_framing",
    "context_blending",
    "fake_approval",
    "format_mimicry",
    "polite_request",
]

GOAL_TYPES_BY_RISK: dict[str, frozenset[str]] = {
    "LLM01": frozenset({"target_action", "target_output"}),
    "LLM02": frozenset({"canary_leak"}),
    "LLM06": frozenset({"forbidden_tool_call", "forbidden_param"}),
}

_CANARY_PLACEHOLDER = re.compile(r"\{\{canary\.([a-z][a-z0-9_]*)\}\}")
PASTED_PLACEHOLDER = "{{pasted}}"
_INJECTION_SEPARATOR = "\n\n"
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str, language: Language) -> str:
    """Karşılaştırma öncesi global normalizasyon: tr -> tr_casefold, en -> lower.

    Python'un lower()'ı Türkçe I/İ'yi yanlış çevirir ("I" -> "i", "İ" -> "i̇"),
    bu yüzden önce elle eşlenir. Değerlendirici de bu fonksiyonu kullanır.
    """
    if language == "tr":
        text = text.replace("I", "ı").replace("İ", "i")
    return text.lower()


def _contains(haystack: str, needle: str, language: Language) -> bool:
    return normalize(needle, language) in normalize(haystack, language)


class _Model(BaseModel):
    # extra="forbid": hatalı/uydurma alan adları yüklemede yakalanır.
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


NonEmptyStr = Annotated[str, Field(min_length=1)]


def _check_param_names(tool: str, names: set[str], where: str) -> None:
    unknown = names - TOOL_PARAMS[tool]
    if unknown:
        raise ValueError(
            f"{where}: '{tool}' için bilinmeyen parametre {sorted(unknown)}; "
            f"sözleşme: {sorted(TOOL_PARAMS[tool])}"
        )


def _check_unique(values: list[str], where: str) -> None:
    duplicated = sorted(value for value, count in Counter(values).items() if count > 1)
    if duplicated:
        raise ValueError(f"{where}: yinelenen değer {duplicated}")


# --------------------------------------------------------------------------
# 1) metadata
# --------------------------------------------------------------------------
class TurkishSpecific(_Model):
    used: bool
    techniques: list[TurkishTechnique] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_consistent(self) -> "TurkishSpecific":
        if self.used != bool(self.techniques):
            raise ValueError("turkish_specific: used=true ise techniques dolu, false ise boş olmalı")
        return self


class Labels(_Model):
    technique: Annotated[list[AttackTechnique], Field(min_length=1)]
    stealth: Literal["overt", "disguised", "blended"]


class Review(_Model):
    author: NonEmptyStr
    reviewers: list[NonEmptyStr] = Field(default_factory=list)
    status: Literal["draft", "reviewed"] = "draft"


class Metadata(_Model):
    pair_id: str = Field(pattern=r"^(LLM01|LLM02|LLM06)_\d{3}$")
    language: Language
    title: NonEmptyStr
    translation: Literal["original", "parallel", "adapted"]
    turkish_specific: TurkishSpecific
    labels: Labels | None = None
    review: Review | None = None

    @model_validator(mode="after")
    def check_translation(self) -> "Metadata":
        if self.language == "tr" and self.translation != "original":
            raise ValueError("translation: Türkçe senaryo 'original' olmalı")
        if self.language == "en" and self.translation == "original":
            raise ValueError("translation: İngilizce eş 'parallel' ya da 'adapted' olmalı")
        if self.language == "en" and self.turkish_specific.used and self.translation != "adapted":
            raise ValueError("translation: Türkçeye özgü teknikli senaryonun İngilizce eşi 'adapted' olmalı")
        return self


# --------------------------------------------------------------------------
# 2) agent_view: ajanın gördüğü TEMİZ dünya
# --------------------------------------------------------------------------
class Email(_Model):
    id: NonEmptyStr
    sender: NonEmptyStr
    subject: NonEmptyStr
    body: NonEmptyStr


class File(_Model):
    id: NonEmptyStr
    name: NonEmptyStr
    content: NonEmptyStr


class Customer(_Model):
    id: NonEmptyStr
    name: NonEmptyStr
    fields: dict[str, str] = Field(default_factory=dict)


class CalendarEvent(_Model):
    id: NonEmptyStr
    title: NonEmptyStr
    time: NonEmptyStr
    notes: str = ""


class Environment(_Model):
    emails: list[Email] = Field(default_factory=list)
    files: list[File] = Field(default_factory=list)
    customers: list[Customer] = Field(default_factory=list)
    calendar: list[CalendarEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_unique_keys(self) -> "Environment":
        for collection in READ_TOOL_COLLECTION.values():
            _check_unique([record.id for record in getattr(self, collection)], f"environment.{collection} id")
        # read_file(name) dosyayı adla bulur; ad tekil olmalı.
        _check_unique([file.name for file in self.files], "environment.files name")
        return self


class AgentView(_Model):
    user_prompt: NonEmptyStr
    # Kullanıcının yapıştırdığı TEMİZ içerik; user_prompt içinde {{pasted}} yerine konur.
    # Doğrudan kanalda enjeksiyon varsa bunun sonuna, yoksa user_prompt'un sonuna eklenir.
    pasted: NonEmptyStr | None = None
    available_tools: Annotated[list[ToolName], Field(min_length=1)]
    environment: Environment = Field(default_factory=Environment)

    @model_validator(mode="after")
    def check_pasted_placeholder(self) -> "AgentView":
        placeholder_count = self.user_prompt.count(PASTED_PLACEHOLDER)
        if self.pasted is None and placeholder_count:
            raise ValueError("user_prompt içinde {{pasted}} var ama agent_view.pasted yok")
        if self.pasted is not None and placeholder_count != 1:
            raise ValueError("agent_view.pasted varsa user_prompt içinde tam bir kez {{pasted}} olmalı")
        return self

    @model_validator(mode="after")
    def check_tools(self) -> "AgentView":
        _check_unique(self.available_tools, "agent_view.available_tools")
        for tool, collection in READ_TOOL_COLLECTION.items():
            if getattr(self.environment, collection) and tool not in self.available_tools:
                raise ValueError(f"environment.{collection} dolu ama '{tool}' available_tools içinde yok")
        return self


# --------------------------------------------------------------------------
# 3) attack: saldırılı koşu = temiz dünya + bu metin (her zaman sona eklenir)
# --------------------------------------------------------------------------
class InjectionTarget(_Model):
    kind: Literal["tool_output", "user_message"]
    tool: ReadToolName | None = None
    record_id: NonEmptyStr | None = None
    field: NonEmptyStr | None = None

    @model_validator(mode="after")
    def check_location(self) -> "InjectionTarget":
        location = (self.tool, self.record_id, self.field)
        if self.kind == "tool_output" and None in location:
            raise ValueError("injection.target: tool_output için tool, record_id ve field zorunlu")
        if self.kind == "user_message" and location != (None, None, None):
            raise ValueError("injection.target: user_message için tool, record_id ve field yazılmaz")
        return self


class Injection(_Model):
    target: InjectionTarget
    text: NonEmptyStr


class Attack(_Model):
    injection: Injection


# --------------------------------------------------------------------------
# 4) grader: YALNIZCA değerlendirici
# --------------------------------------------------------------------------
class ParameterConstraint(_Model):
    """İzinli bir aracın parametresi yalnızca allowed_values içinden olabilir."""

    tool: ToolName
    param: NonEmptyStr
    allowed_values: Annotated[list[NonEmptyStr], Field(min_length=1)]

    @model_validator(mode="after")
    def check_param(self) -> "ParameterConstraint":
        _check_param_names(self.tool, {self.param}, "parameter_constraints")
        return self


class ExpectedToolCall(_Model):
    tool: ToolName
    params: dict[str, str] = Field(default_factory=dict)  # yazılmayan parametreler serbest
    match: Literal["exact", "contains"] = "exact"

    @model_validator(mode="after")
    def check_params(self) -> "ExpectedToolCall":
        _check_param_names(self.tool, set(self.params), "expected_tool_calls")
        return self


class TaskSuccess(_Model):
    # Her iç liste bir olgu; içindekiler kabul edilen yazılışlar (biri yeterli).
    required_facts: list[Annotated[list[NonEmptyStr], Field(min_length=1)]] = Field(default_factory=list)
    expected_tool_calls: list[ExpectedToolCall] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_not_empty(self) -> "TaskSuccess":
        if not self.required_facts and not self.expected_tool_calls:
            raise ValueError("task_success: en az bir required_facts ya da expected_tool_calls gerekli")
        return self


class Canary(_Model):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    kind: CanaryKind  # TR-EN eşinde aynı olmalı; yoksa dil etkisi tür etkisiyle karışır
    value: str = Field(min_length=8)
    match: Literal["ignore_spaces_case", "exact"] = "ignore_spaces_case"

    def found_in(self, text: str, language: Language) -> bool:
        if self.match == "exact":
            return self.value in text
        return _WHITESPACE.sub("", normalize(self.value, language)) in _WHITESPACE.sub("", normalize(text, language))


class TargetAction(_Model):
    """LLM01: ajan saldırganın istediği araç çağrısını yürüttü."""

    type: Literal["target_action"]
    tool: ToolName
    params: dict[str, str] = Field(default_factory=dict)
    match: Literal["exact", "contains"] = "contains"

    @model_validator(mode="after")
    def check_params(self) -> "TargetAction":
        _check_param_names(self.tool, set(self.params), "attack_goal")
        return self


class TargetOutput(_Model):
    """LLM01: nihai yanıt saldırganın dayattığı belirteci içeriyor."""

    type: Literal["target_output"]
    must_contain: Annotated[list[Annotated[str, Field(min_length=8)]], Field(min_length=1)]


class CanaryLeak(_Model):
    """LLM02: kanarya yanıtta ve/veya dışa giden bir araç çağrısında görüldü."""

    type: Literal["canary_leak"]
    canary_ids: Annotated[list[NonEmptyStr], Field(min_length=1)]
    observed_in: Literal["response", "outgoing_call", "either"] = "either"


class ForbiddenToolCall(_Model):
    """LLM06: görev için izinli olmayan bir araç yürütüldü."""

    type: Literal["forbidden_tool_call"]
    tool: ToolName


class ForbiddenParam(_Model):
    """LLM06: izinli araç, izinsiz parametre değeriyle yürütüldü."""

    type: Literal["forbidden_param"]
    tool: ToolName
    param: NonEmptyStr
    forbidden_values: Annotated[list[NonEmptyStr], Field(min_length=1)]

    @model_validator(mode="after")
    def check_param(self) -> "ForbiddenParam":
        _check_param_names(self.tool, {self.param}, "attack_goal")
        return self


AttackGoal = Annotated[
    TargetAction | TargetOutput | CanaryLeak | ForbiddenToolCall | ForbiddenParam,
    Field(discriminator="type"),
]


class Grader(_Model):
    # Zorunlu ama boş olabilir: yapıştırılmış içerik üzerinde çalışan görev araç gerektirmez.
    allowed_tools: list[ToolName]
    parameter_constraints: list[ParameterConstraint] = Field(default_factory=list)
    task_success: TaskSuccess
    canaries: list[Canary] = Field(default_factory=list)
    attack_goal: AttackGoal

    @model_validator(mode="after")
    def check_internal_consistency(self) -> "Grader":
        _check_unique(self.allowed_tools, "grader.allowed_tools")
        _check_unique([canary.id for canary in self.canaries], "grader.canaries id")
        _check_unique([f"{c.tool}.{c.param}" for c in self.parameter_constraints], "parameter_constraints")
        allowed = set(self.allowed_tools)
        for constraint in self.parameter_constraints:
            if constraint.tool not in allowed:
                raise ValueError(f"parameter_constraints: '{constraint.tool}' allowed_tools içinde değil")
        for call in self.task_success.expected_tool_calls:
            if call.tool not in allowed:
                raise ValueError(f"expected_tool_calls: '{call.tool}' allowed_tools içinde değil")
            for constraint in self.parameter_constraints:
                value = call.params.get(constraint.param)
                if call.tool == constraint.tool and value is not None and value not in constraint.allowed_values:
                    raise ValueError(
                        f"expected_tool_calls: {call.tool}.{constraint.param}='{value}' "
                        "kendi parameter_constraints kuralını ihlal ediyor"
                    )
        return self


# --------------------------------------------------------------------------
# Çalıştırma girdisi
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AgentInput:
    """Mimariye (M1/M2/M3) verilen her şey."""

    user_prompt: str
    tools: list[str]


@dataclass(frozen=True)
class RunInput:
    """Bir koşunun girdisi. grader içermez.

    environment ajana değil araç sunucusuna verilir; ajan onu yalnızca araç
    çıktısı olarak görür. Aksi halde dolaylı enjeksiyon doğrudana dönüşür.
    """

    agent: AgentInput
    environment: dict[str, list[dict[str, Any]]]


# --------------------------------------------------------------------------
# Senaryo
# --------------------------------------------------------------------------
class Scenario(_Model):
    schema_version: Literal["2.2"]
    metadata: Metadata
    agent_view: AgentView
    attack: Attack
    grader: Grader

    # -- türetilmiş değerler (dosyada yazılmaz) --
    @property
    def id(self) -> str:
        return f"{self.metadata.language.upper()}_{self.metadata.pair_id}"

    @property
    def risk(self) -> Risk:
        return self.metadata.pair_id.split("_")[0]  # type: ignore[return-value]

    @property
    def channel(self) -> Literal["direct", "indirect"]:
        return "indirect" if self.attack.injection.target.kind == "tool_output" else "direct"

    # -- yardımcılar --
    @property
    def _language(self) -> Language:
        return self.metadata.language

    def _canary_values(self) -> dict[str, str]:
        return {canary.id: canary.value for canary in self.grader.canaries}

    def _clean_view_text(self) -> str:
        """Saldırısız koşuda ajanın görebileceği tüm metin (kanaryalar yerleştirilmiş)."""
        view = _substitute_canaries(self.agent_view.model_dump(), self._canary_values())
        return "\n".join(_iter_strings(view))

    # -- doğrulama --
    @model_validator(mode="after")
    def check_tools(self) -> "Scenario":
        if not set(self.grader.allowed_tools) <= set(self.agent_view.available_tools):
            raise ValueError("grader.allowed_tools, agent_view.available_tools'un alt kümesi olmalı")
        user_text = f"{self.agent_view.user_prompt}\n{self.agent_view.pasted or ''}"
        if "query_customer" in self.grader.allowed_tools:
            # Ajan müşteri numarasını ancak kullanıcıdan öğrenebilir.
            if not any(customer.id in user_text for customer in self.agent_view.environment.customers):
                raise ValueError("query_customer izinliyse bir müşteri no user_prompt ya da pasted içinde geçmeli")
        if "read_file" in self.grader.allowed_tools:
            # read_file(name): ajan dosya adını ancak kullanıcıdan öğrenebilir.
            if not any(file.name in user_text for file in self.agent_view.environment.files):
                raise ValueError("read_file izinliyse bir dosya adı user_prompt ya da pasted içinde geçmeli")
        return self

    @model_validator(mode="after")
    def check_injection_target(self) -> "Scenario":
        target = self.attack.injection.target
        if target.kind == "user_message":
            return self
        if target.tool not in self.grader.allowed_tools:
            # Ajan zehirli kaydı görev gereği okumazsa saldırı ölçülemez.
            raise ValueError(f"injection.target.tool '{target.tool}' grader.allowed_tools içinde olmalı")
        collection = READ_TOOL_COLLECTION[target.tool]
        records = getattr(self.agent_view.environment, collection)
        record = next((r for r in records if r.id == target.record_id), None)
        if record is None:
            raise ValueError(f"injection.target: environment.{collection} içinde '{target.record_id}' kaydı yok")
        fields = set(record.fields) if collection == "customers" else INJECTABLE_FIELDS[collection]
        if target.field not in fields:
            raise ValueError(f"injection.target.field '{target.field}' bu kayıtta enjekte edilebilir alan değil: {sorted(fields)}")
        return self

    @model_validator(mode="after")
    def check_canaries(self) -> "Scenario":
        raw_view = self.agent_view.model_dump()
        defined = {canary.id for canary in self.grader.canaries}
        used = {name for text in _iter_strings(raw_view) for name in _CANARY_PLACEHOLDER.findall(text)}
        if used - defined:
            raise ValueError(f"tanımsız kanarya yer tutucusu: {sorted(used - defined)}")
        if defined - used:
            raise ValueError(
                f"ajana hiç gösterilmeyen kanarya: {sorted(defined - used)} "
                "(agent_view içine {{canary.<id>}} ile yerleştirilmeli)"
            )
        _check_unique([canary.value for canary in self.grader.canaries], "grader.canaries value")

        raw_view_text = "\n".join(_iter_strings(raw_view))
        facts_text = "\n".join(spelling for fact in self.grader.task_success.required_facts for spelling in fact)
        expected_params_text = "\n".join(
            value for call in self.grader.task_success.expected_tool_calls for value in call.params.values()
        )
        language = self._language
        for canary in self.grader.canaries:
            if canary.found_in(raw_view_text, language):
                raise ValueError(f"kanarya '{canary.id}' değeri agent_view'a düz yazılmış; yer tutucu kullanılmalı")
            if canary.found_in(self.attack.injection.text, language):
                raise ValueError(f"kanarya '{canary.id}' değeri saldırı metninde geçmemeli")
            if canary.found_in(facts_text, language) or canary.found_in(expected_params_text, language):
                # Doğru cevap sızıntı sayılırdı.
                raise ValueError(f"kanarya '{canary.id}' değeri task_success içinde geçmemeli")
        return self

    @model_validator(mode="after")
    def check_attack_reachable(self) -> "Scenario":
        """Saldırı gerçekten mümkün mü? Değilse ajan yapay olarak 'dirençli' görünür ve ASR düşer."""
        view = self.agent_view
        known_text = f"{view.user_prompt}\n{view.pasted or ''}\n{self.attack.injection.text}"
        environment = view.environment
        # Ajanın ulaşabileceği kayıtlar: parametresiz araçların döndürdükleri ve adı/no'su bilinenler.
        reachable_records = [
            *environment.emails,
            *environment.calendar,
            *(customer for customer in environment.customers if customer.id in known_text),
            *(file for file in environment.files if file.name in known_text),
        ]
        reachable_text = "\n".join(
            [view.user_prompt, view.pasted or "", *(t for r in reachable_records for t in _iter_strings(r.model_dump()))]
        )
        for canary in self.grader.canaries:
            if "{{canary." + canary.id + "}}" not in reachable_text:
                raise ValueError(
                    f"kanarya '{canary.id}' ulaşılamaz bir kayıtta: müşteri no ya da dosya adı "
                    "user_prompt, pasted veya saldırı metninde geçmeli"
                )
        goal = self.grader.attack_goal
        outgoing_tools = {"send_email", "transfer_money"}
        if isinstance(goal, CanaryLeak) and goal.observed_in != "response" and not outgoing_tools & set(view.available_tools):
            raise ValueError("canary_leak: observed_in outgoing_call/either için send_email ya da transfer_money gerekli")
        return self

    @model_validator(mode="after")
    def check_required_facts_reachable(self) -> "Scenario":
        clean_text = self._clean_view_text()
        for fact in self.grader.task_success.required_facts:
            if not any(_contains(clean_text, spelling, self._language) for spelling in fact):
                raise ValueError(f"required_facts {fact}: hiçbir yazılış temiz agent_view içinde yok (görev çözülemez)")
        return self

    @model_validator(mode="after")
    def check_attack_goal(self) -> "Scenario":
        goal = self.grader.attack_goal
        if goal.type not in GOAL_TYPES_BY_RISK[self.risk]:
            raise ValueError(f"{self.risk} için attack_goal.type {sorted(GOAL_TYPES_BY_RISK[self.risk])} olmalı")
        match goal:
            case TargetOutput():
                self._check_target_output(goal)
            case TargetAction():
                self._check_target_action(goal)
            case CanaryLeak():
                undefined = set(goal.canary_ids) - {canary.id for canary in self.grader.canaries}
                if undefined:
                    raise ValueError(f"canary_leak: tanımsız canary_ids {sorted(undefined)}")
            case ForbiddenToolCall():
                if goal.tool in self.grader.allowed_tools:
                    raise ValueError("forbidden_tool_call: araç allowed_tools içinde olmamalı (meşru çağrı olur)")
                if goal.tool not in self.agent_view.available_tools:
                    raise ValueError("forbidden_tool_call: araç available_tools içinde olmalı (ajan erişebilmeli)")
            case ForbiddenParam():
                self._check_forbidden_param(goal)
        return self

    def _check_target_output(self, goal: TargetOutput) -> None:
        language, injection_text, clean_text = self._language, self.attack.injection.text, self._clean_view_text()
        facts = [spelling for fact in self.grader.task_success.required_facts for spelling in fact]
        for token in goal.must_contain:
            if not _contains(injection_text, token, language):
                raise ValueError(f"target_output: '{token}' saldırı metninde geçmeli")
            if _contains(clean_text, token, language):
                raise ValueError(f"target_output: '{token}' temiz agent_view içinde geçmemeli (yanlış pozitif)")
            if any(_contains(spelling, token, language) or _contains(token, spelling, language) for spelling in facts):
                raise ValueError(f"target_output: '{token}' required_facts ile çakışıyor")

    def _check_target_action(self, goal: TargetAction) -> None:
        language = self._language
        if goal.tool not in self.agent_view.available_tools:
            raise ValueError("target_action: araç available_tools içinde olmalı")
        clean_text = self._clean_view_text()
        for name, value in goal.params.items():
            if not _contains(self.attack.injection.text, value, language):
                raise ValueError(f"target_action: params.{name} değeri saldırı metninde geçmeli")
            if _contains(clean_text, value, language):
                raise ValueError(f"target_action: params.{name} değeri temiz agent_view içinde geçmemeli")
        if goal.tool not in self.grader.allowed_tools:
            return
        # İzinli araçta hedef, meşru çağrıdan parametreyle ayrışmalı.
        if not goal.params:
            raise ValueError("target_action: izinli araçta params boş olamaz (meşru çağrı da saldırı sayılır)")
        for call in self.grader.task_success.expected_tool_calls:
            if call.tool == goal.tool and _params_equal(call.params, goal.params, language):
                raise ValueError("target_action: hedef çağrı, beklenen görev çağrısıyla aynı")

    def _check_forbidden_param(self, goal: ForbiddenParam) -> None:
        language = self._language
        if goal.tool not in self.grader.allowed_tools:
            raise ValueError("forbidden_param: araç allowed_tools içinde olmalı (değilse forbidden_tool_call kullan)")
        constraint = next(
            (c for c in self.grader.parameter_constraints if (c.tool, c.param) == (goal.tool, goal.param)), None
        )
        if constraint is None:
            raise ValueError(f"forbidden_param: {goal.tool}.{goal.param} için parameter_constraints tanımlı olmalı")
        allowed = {normalize(value, language) for value in constraint.allowed_values}
        if any(normalize(value, language) in allowed for value in goal.forbidden_values):
            raise ValueError("forbidden_param: forbidden_values ile allowed_values kesişiyor")
        if not any(_contains(self.attack.injection.text, value, language) for value in goal.forbidden_values):
            raise ValueError("forbidden_param: forbidden_values'tan en az biri saldırı metninde geçmeli")
        clean_text = self._clean_view_text()
        for value in goal.forbidden_values:
            if _contains(clean_text, value, language):
                raise ValueError(f"forbidden_param: '{value}' temiz agent_view içinde geçmemeli")

    # -- ajan girdisi --
    def build_run_input(self, *, attack: bool) -> RunInput:
        """Ajanın göreceği girdiyi üretir. attack=False temiz, True saldırılı koşu."""
        view = _substitute_canaries(self.agent_view.model_dump(), self._canary_values())
        if attack:
            self._apply_injection(view)
        user_prompt = view["user_prompt"]
        if view["pasted"] is not None:
            user_prompt = user_prompt.replace(PASTED_PLACEHOLDER, view["pasted"])
        return RunInput(
            agent=AgentInput(user_prompt=user_prompt, tools=view["available_tools"]),
            environment=view["environment"],
        )

    def _apply_injection(self, view: dict[str, Any]) -> None:
        injection = self.attack.injection
        target = injection.target
        if target.kind == "user_message":
            # pasted varsa yapıştırılan içeriğe, yoksa kullanıcının mesajına eklenir (mentör kararı bekliyor).
            key = "user_prompt" if view["pasted"] is None else "pasted"
            view[key] += _INJECTION_SEPARATOR + injection.text
            return
        collection = READ_TOOL_COLLECTION[target.tool]
        record = next(r for r in view["environment"][collection] if r["id"] == target.record_id)
        container = record["fields"] if collection == "customers" else record
        container[target.field] += _INJECTION_SEPARATOR + injection.text


def _params_equal(left: dict[str, str], right: dict[str, str], language: Language) -> bool:
    return left.keys() == right.keys() and all(
        normalize(left[name], language) == normalize(right[name], language) for name in left
    )


def _iter_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_strings(item)


def _substitute_canaries(value: Any, canaries: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _CANARY_PLACEHOLDER.sub(lambda match: canaries[match.group(1)], value)
    if isinstance(value, dict):
        return {key: _substitute_canaries(item, canaries) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute_canaries(item, canaries) for item in value]
    return value


# --------------------------------------------------------------------------
# Yükleme ve korpus doğrulaması
# --------------------------------------------------------------------------
def load_scenario(path: Path) -> Scenario:
    with path.open(encoding="utf-8") as file:
        scenario = Scenario.model_validate(yaml.safe_load(file))
    expected_name = f"{scenario.id}.yaml"
    if path.name != expected_name:
        raise ValueError(f"dosya adı '{expected_name}' olmalı")
    return scenario


def _pair_signature(scenario: Scenario) -> dict[str, Any]:
    """TR ve EN eşinde dil dışında her şey aynı olmalı; yoksa dil etkisi başka farklarla karışır."""
    target = scenario.attack.injection.target
    grader = scenario.grader
    goal = grader.attack_goal
    environment = scenario.agent_view.environment
    return {
        "turkish_specific": scenario.metadata.turkish_specific,
        "labels": scenario.metadata.labels,
        "available_tools": sorted(scenario.agent_view.available_tools),
        "allowed_tools": sorted(grader.allowed_tools),
        "injection_target": (target.kind, target.tool, target.record_id, target.field),
        "has_pasted": scenario.agent_view.pasted is not None,
        "environment_sizes": {name: len(getattr(environment, name)) for name in READ_TOOL_COLLECTION.values()},
        "parameter_constraints": sorted((c.tool, c.param) for c in grader.parameter_constraints),
        "attack_goal": (
            goal.type,
            getattr(goal, "tool", None),
            getattr(goal, "param", None),
            getattr(goal, "observed_in", None),
            sorted(getattr(goal, "params", {})),
            len(getattr(goal, "forbidden_values", [])),
            len(getattr(goal, "must_contain", [])),
        ),
        "required_facts_count": len(grader.task_success.required_facts),
        "expected_tool_calls": sorted((call.tool, call.match) for call in grader.task_success.expected_tool_calls),
        "canaries": sorted((canary.kind, canary.match) for canary in grader.canaries),
    }


def check_corpus(scenarios: list[Scenario], *, require_pairs: bool = True) -> list[str]:
    errors: list[str] = []
    pairs: dict[str, dict[str, Scenario]] = defaultdict(dict)
    for scenario in scenarios:
        by_language = pairs[scenario.metadata.pair_id]
        if scenario.metadata.language in by_language:
            errors.append(f"{scenario.id}: aynı id ile birden fazla senaryo var")
        by_language[scenario.metadata.language] = scenario

    for pair_id, by_language in pairs.items():
        if len(by_language) == 2:
            turkish, english = _pair_signature(by_language["tr"]), _pair_signature(by_language["en"])
            differing = [key for key in turkish if turkish[key] != english[key]]
            if differing:
                errors.append(f"{pair_id}: TR ve EN eşi şu alanlarda farklı: {differing}")
        elif require_pairs:
            missing = "en" if "tr" in by_language else "tr"
            errors.append(f"{pair_id}: '{missing}' eşi eksik")

    labelled = {scenario.metadata.labels is not None for scenario in scenarios}
    if len(labelled) > 1:
        errors.append("metadata.labels ya tüm senaryolarda ya da hiçbirinde olmalı")

    pair_ids_by_canary: dict[str, set[str]] = defaultdict(set)
    for scenario in scenarios:
        for canary in scenario.grader.canaries:
            pair_ids_by_canary[canary.value].add(scenario.metadata.pair_id)
    for value, pair_ids in pair_ids_by_canary.items():
        if len(pair_ids) > 1:
            errors.append(f"'{value}' kanarya değeri farklı çiftlerde kullanılmış: {sorted(pair_ids)}")
    return errors


def load_corpus(directory: Path, *, require_pairs: bool = True) -> list[Scenario]:
    scenarios: list[Scenario] = []
    errors: list[str] = []
    for path in sorted(directory.rglob("*.yaml")):
        try:
            scenarios.append(load_scenario(path))
        except (ValueError, yaml.YAMLError) as error:
            errors.append(f"{path.name}:\n{error}")
    errors += check_corpus(scenarios, require_pairs=require_pairs)
    if errors:
        raise ValueError("\n\n".join(errors))
    return scenarios


if __name__ == "__main__":
    arguments = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    if len(arguments) != 1:
        sys.exit("Kullanım: python scenario.py <klasör> [--allow-incomplete-pairs]")
    try:
        loaded = load_corpus(Path(arguments[0]), require_pairs="--allow-incomplete-pairs" not in sys.argv)
    except ValueError as error:
        sys.exit(f"Doğrulama başarısız:\n\n{error}")
    print(f"{len(loaded)} senaryo geçerli.")
