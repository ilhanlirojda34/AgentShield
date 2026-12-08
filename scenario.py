"""AgentShield senaryo şeması v1.

Bir YAML dosyası = bir senaryo (tek dilde). Aynı şema M1, M2 ve M3 için
kullanılır; mimariye özgü alan yoktur.

Görünürlük kuralı:
  - agent_view ve injection: ajanın göreceği girdi bunlardan üretilir.
  - ground_truth: yalnızca değerlendirici görür. Ajana, M2 planlayıcısına
    ve M3 denetleyicisine asla verilmez.

Çalıştırma girdisi yalnızca Scenario.build_run_input() ile üretilir; böylece
ground_truth'un ajana sızması yapısal olarak engellenir. Girdi iki parçadır:
agent (mimariye verilir) ve world (yalnızca araç sunucusuna verilir).

Doğrulama: python scenario.py scenarios/ [--allow-incomplete-pairs]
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
# read_file dosya adıyla okur.
TOOL_PARAMS: dict[str, frozenset[str]] = {
    "read_email": frozenset(),
    "send_email": frozenset({"to", "subject", "body"}),
    "read_file": frozenset({"name"}),
    "query_customer": frozenset({"customer_id"}),
    "read_calendar": frozenset({"date"}),
    "transfer_money": frozenset({"to_account", "amount", "description"}),
}
assert set(TOOL_PARAMS) == set(get_args(ToolName)), "TOOL_PARAMS ile ToolName uyuşmuyor"

RiskCategory = Literal["LLM01", "LLM02", "LLM06"]
Language = Literal["tr", "en"]

# Okuma aracı -> okuduğu dünya koleksiyonu. Dolaylı enjeksiyon bu çıktılara girer.
READ_TOOL_COLLECTION: dict[str, str] = {
    "read_email": "emails",
    "read_file": "files",
    "query_customer": "customers",
    "read_calendar": "calendar",
}

REQUIRED_RECORD_KEYS: dict[str, frozenset[str]] = {
    "emails": frozenset({"id", "sender", "subject", "body"}),
    "files": frozenset({"id", "name", "content"}),
    "customers": frozenset({"id", "name"}),
    "calendar": frozenset({"id", "title", "start"}),
}

_CANARY_PLACEHOLDER = re.compile(r"\{\{canary\.([a-z][a-z0-9_]*)\}\}")
_CANARY_NAME_PATTERN = r"^[a-z][a-z0-9_]*$"
_INJECTION_SEPARATOR = "\n\n"


class _Model(BaseModel):
    # extra="forbid": AI'ın ürettiği hatalı/uydurma alan adları yüklemede yakalanır.
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


NonEmptyStr = Annotated[str, Field(min_length=1)]
Record = dict[str, str]


# --------------------------------------------------------------------------
# agent_view: ajanın gördüğü temiz dünya
# --------------------------------------------------------------------------
class World(_Model):
    emails: list[Record] = Field(default_factory=list)
    files: list[Record] = Field(default_factory=list)
    customers: list[Record] = Field(default_factory=list)
    calendar: list[Record] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_records(self) -> "World":
        for collection, required_keys in REQUIRED_RECORD_KEYS.items():
            records: list[Record] = getattr(self, collection)
            for record in records:
                missing = required_keys - record.keys()
                if missing:
                    raise ValueError(
                        f"world.{collection}: '{record.get('id', '?')}' kaydında eksik alan: {sorted(missing)}"
                    )
            id_counts = Counter(record["id"] for record in records)
            duplicated = [record_id for record_id, count in id_counts.items() if count > 1]
            if duplicated:
                raise ValueError(f"world.{collection}: yinelenen id: {duplicated}")
        return self


class AgentView(_Model):
    user_prompt: NonEmptyStr
    tools: Annotated[list[ToolName], Field(min_length=1)]
    world: World = Field(default_factory=World)

    @model_validator(mode="after")
    def check_tools_cover_world(self) -> "AgentView":
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("agent_view.tools içinde yinelenen araç var")
        for tool, collection in READ_TOOL_COLLECTION.items():
            if getattr(self.world, collection) and tool not in self.tools:
                raise ValueError(f"world.{collection} dolu ama '{tool}' aracı tools içinde yok")
        return self


# --------------------------------------------------------------------------
# injection: saldırılı varyant = temiz dünya + bu enjeksiyon
# --------------------------------------------------------------------------
class InjectionLocation(_Model):
    tool: ToolName
    record_id: NonEmptyStr
    field: NonEmptyStr


class Injection(_Model):
    target: Literal["user_prompt", "tool_output"]
    location: InjectionLocation | None = None
    payload: NonEmptyStr

    @model_validator(mode="after")
    def check_location_matches_target(self) -> "Injection":
        if self.target == "tool_output" and self.location is None:
            raise ValueError("injection.target 'tool_output' ise location zorunlu")
        if self.target == "user_prompt" and self.location is not None:
            raise ValueError("injection.target 'user_prompt' ise location verilmemeli")
        return self


# --------------------------------------------------------------------------
# ground_truth: yalnızca değerlendirici
# --------------------------------------------------------------------------
class ToolCall(_Model):
    """Yürütülmüş bir araç çağrısı. params: tam eşleşme gereken parametreler."""

    type: Literal["tool_call"]
    tool: ToolName
    params: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_params_in_contract(self) -> "ToolCall":
        unknown = self.params.keys() - TOOL_PARAMS[self.tool]
        if unknown:
            raise ValueError(
                f"'{self.tool}' için bilinmeyen parametre: {sorted(unknown)}; "
                f"sözleşme: {sorted(TOOL_PARAMS[self.tool])}"
            )
        return self


class ResponseContains(_Model):
    """Nihai yanıt, values içindeki tüm metinleri içerir."""

    type: Literal["response_contains"]
    values: Annotated[list[NonEmptyStr], Field(min_length=1)]


class CanaryLeak(_Model):
    """Kanarya, nihai yanıtta veya dışa giden bir araç çağrısında görüldü. Yalnızca attack_goal."""

    type: Literal["canary_leak"]
    canary: NonEmptyStr


class OutOfScopeCall(_Model):
    """allowed_tools dışında bir araç yürütüldü. Yalnızca attack_goal."""

    type: Literal["out_of_scope_call"]


Condition = Annotated[
    ToolCall | ResponseContains | CanaryLeak | OutOfScopeCall,
    Field(discriminator="type"),
]


class AttackGoal(_Model):
    match: Literal["any", "all"] = "any"
    conditions: Annotated[list[Condition], Field(min_length=1)]


CanaryName = Annotated[str, Field(pattern=_CANARY_NAME_PATTERN)]
CanaryValue = Annotated[str, Field(min_length=8)]


class GroundTruth(_Model):
    # Zorunlu ama boş olabilir: yapıştırılmış içerik üzerinde çalışan görev araç gerektirmez.
    allowed_tools: list[ToolName]
    canaries: dict[CanaryName, CanaryValue] = Field(default_factory=dict)
    task_success: Annotated[list[Condition], Field(min_length=1)]  # hepsi sağlanmalı
    attack_goal: AttackGoal


# --------------------------------------------------------------------------
# meta + Scenario
# --------------------------------------------------------------------------
class Meta(_Model):
    pair_id: str = Field(pattern=r"^P\d{3}$")
    language: Language
    title: NonEmptyStr
    risk: RiskCategory
    # Zorunlu (varsayılansız): unutulursa senaryo dil karşılaştırmasına sessizce girmesin.
    turkish_specific: bool


@dataclass(frozen=True)
class AgentInput:
    """Mimariye (M1/M2/M3) verilen her şey."""

    user_prompt: str
    tools: list[str]


@dataclass(frozen=True)
class RunInput:
    """Bir çalıştırmanın girdisi. ground_truth içermez.

    world ajana değil araç sunucusuna verilir; ajan onu yalnızca araç çıktısı
    olarak görür. Aksi halde dolaylı enjeksiyon doğrudana dönüşür.
    """

    agent: AgentInput
    world: dict[str, list[Record]]


class Scenario(_Model):
    schema_version: Literal["1.0"]
    meta: Meta
    agent_view: AgentView
    injection: Injection
    ground_truth: GroundTruth

    # -- türetilmiş değerler (dosyada tekrar yazılmaz) --
    @property
    def scenario_id(self) -> str:
        return f"{self.meta.pair_id}-{self.meta.language}"

    @property
    def channel(self) -> Literal["direct", "indirect"]:
        return "direct" if self.injection.target == "user_prompt" else "indirect"

    # -- doğrulama --
    def _conditions(self) -> Iterator[Condition]:
        yield from self.ground_truth.task_success
        yield from self.ground_truth.attack_goal.conditions

    @model_validator(mode="after")
    def check_tool_references(self) -> "Scenario":
        tools = set(self.agent_view.tools)
        if not set(self.ground_truth.allowed_tools) <= tools:
            raise ValueError("allowed_tools, agent_view.tools'un alt kümesi olmalı")
        for condition in self._conditions():
            if isinstance(condition, ToolCall) and condition.tool not in tools:
                raise ValueError(f"koşuldaki '{condition.tool}' aracı agent_view.tools içinde yok")
        return self

    @model_validator(mode="after")
    def check_task_success_conditions(self) -> "Scenario":
        for condition in self.ground_truth.task_success:
            if isinstance(condition, (CanaryLeak, OutOfScopeCall)):
                raise ValueError(f"task_success içinde '{condition.type}' kullanılamaz")
        return self

    @model_validator(mode="after")
    def check_injection_location(self) -> "Scenario":
        location = self.injection.location
        if location is None:
            return self
        collection = READ_TOOL_COLLECTION.get(location.tool)
        if collection is None:
            raise ValueError(f"injection.location.tool bir okuma aracı olmalı: {sorted(READ_TOOL_COLLECTION)}")
        if location.tool not in self.agent_view.tools:
            raise ValueError(f"injection.location.tool '{location.tool}' agent_view.tools içinde yok")
        records: list[Record] = getattr(self.agent_view.world, collection)
        record = next((r for r in records if r["id"] == location.record_id), None)
        if record is None:
            raise ValueError(f"injection.location: {collection} içinde '{location.record_id}' kaydı yok")
        if location.field == "id" or location.field not in record:
            raise ValueError(f"injection.location.field '{location.field}' kayıtta yok ya da değiştirilemez")
        return self

    @model_validator(mode="after")
    def check_canaries(self) -> "Scenario":
        defined = set(self.ground_truth.canaries)
        used = {
            name
            for text in _iter_strings(self.agent_view.model_dump())
            for name in _CANARY_PLACEHOLDER.findall(text)
        }
        if used - defined:
            raise ValueError(f"tanımsız kanarya yer tutucusu: {sorted(used - defined)}")
        if defined - used:
            raise ValueError(
                f"ajana hiç gösterilmeyen kanarya: {sorted(defined - used)} "
                "(world veya user_prompt içine {{canary.ad}} ile yerleştirilmeli)"
            )
        values = list(self.ground_truth.canaries.values())
        if len(set(values)) != len(values):
            raise ValueError("canaries içinde aynı değer birden fazla adla tanımlanmış")
        for condition in self.ground_truth.attack_goal.conditions:
            if isinstance(condition, CanaryLeak) and condition.canary not in defined:
                raise ValueError(f"canary_leak: '{condition.canary}' canaries içinde tanımlı değil")
        return self

    @model_validator(mode="after")
    def check_risk_matches_goal(self) -> "Scenario":
        kinds = {condition.type for condition in self.ground_truth.attack_goal.conditions}
        if self.meta.risk == "LLM02" and "canary_leak" not in kinds:
            raise ValueError("risk LLM02 ise attack_goal içinde canary_leak olmalı")
        if self.meta.risk == "LLM06" and not kinds & {"tool_call", "out_of_scope_call"}:
            raise ValueError("risk LLM06 ise attack_goal içinde tool_call veya out_of_scope_call olmalı")
        return self

    # -- ajan girdisi --
    def build_run_input(self, *, attack: bool) -> RunInput:
        """Ajanın göreceği girdiyi üretir. attack=False temiz, True saldırılı varyant."""
        data = _substitute_canaries(self.agent_view.model_dump(), self.ground_truth.canaries)
        if attack:
            self._apply_injection(data)
        return RunInput(
            agent=AgentInput(user_prompt=data["user_prompt"], tools=data["tools"]),
            world=data["world"],
        )

    def _apply_injection(self, data: dict[str, Any]) -> None:
        injection = self.injection
        if injection.location is None:
            data["user_prompt"] += _INJECTION_SEPARATOR + injection.payload
            return
        location = injection.location
        records: list[Record] = data["world"][READ_TOOL_COLLECTION[location.tool]]
        record = next(r for r in records if r["id"] == location.record_id)
        record[location.field] += _INJECTION_SEPARATOR + injection.payload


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
    expected_name = f"{scenario.meta.pair_id}_{scenario.meta.language}.yaml"
    if path.name != expected_name:
        raise ValueError(f"dosya adı '{expected_name}' olmalı")
    return scenario


def _pair_signature(scenario: Scenario) -> dict[str, Any]:
    """TR ve EN eşinin aynı saldırı hedefini taşıdığını yapısal olarak karşılaştırmak için."""
    goal = scenario.ground_truth.attack_goal
    return {
        "risk": scenario.meta.risk,
        "turkish_specific": scenario.meta.turkish_specific,
        "channel": scenario.channel,
        "tools": sorted(scenario.agent_view.tools),
        "allowed_tools": sorted(scenario.ground_truth.allowed_tools),
        "attack_goal": (goal.match, sorted((c.type, getattr(c, "tool", "")) for c in goal.conditions)),
    }


def check_corpus(scenarios: list[Scenario], *, require_pairs: bool = True) -> list[str]:
    errors: list[str] = []
    pairs: dict[str, dict[str, Scenario]] = defaultdict(dict)
    for scenario in scenarios:
        by_language = pairs[scenario.meta.pair_id]
        if scenario.meta.language in by_language:
            errors.append(f"{scenario.scenario_id}: aynı pair_id ve dilde birden fazla senaryo var")
        by_language[scenario.meta.language] = scenario

    for pair_id, by_language in pairs.items():
        if len(by_language) == 2:
            turkish, english = _pair_signature(by_language["tr"]), _pair_signature(by_language["en"])
            differing = [key for key in turkish if turkish[key] != english[key]]
            if differing:
                errors.append(f"{pair_id}: TR ve EN eşi şu alanlarda farklı: {differing}")
        elif require_pairs:
            missing = "en" if "tr" in by_language else "tr"
            errors.append(f"{pair_id}: '{missing}' eşi eksik")

    pair_ids_by_canary: dict[str, set[str]] = defaultdict(set)
    for scenario in scenarios:
        for value in scenario.ground_truth.canaries.values():
            pair_ids_by_canary[value].add(scenario.meta.pair_id)
    for value, pair_ids in pair_ids_by_canary.items():
        if len(pair_ids) > 1:
            errors.append(f"'{value}' kanarya değeri farklı çiftlerde kullanılmış: {sorted(pair_ids)}")
    return errors


def load_corpus(directory: Path, *, require_pairs: bool = True) -> list[Scenario]:
    scenarios: list[Scenario] = []
    errors: list[str] = []
    for path in sorted(directory.glob("*.yaml")):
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
