"""LangGraph graph of the intake agent: extraction → validation → (clarification) → router."""

import os
from datetime import date
from typing import Annotated, Any, Callable, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from langsmith import traceable
from pydantic import BaseModel, Field, create_model

from ...config import CLAUDE_INTAKE_MODEL, INTAKE_MODEL
from ...tools import NoticePeriod, RegionInfo, compute_notice_period, region_info
from .normalisation import missing_required_fields, normalise, seniority_months, write_questions
from .prompts import intake_prompt
from .rag_context import RagContext, build_rag_context
from .schema import CaseFile

MAX_CLARIFICATION_ROUNDS = 2


class State(TypedDict, total=False):
    # Keys stay in French: the web API returns them as JSON.
    messages: Annotated[list, add_messages]
    case_file: CaseFile | None
    anciennete_mois: int | None
    preavis: NoticePeriod | None             # dismissal: notice period computed in Python
    organisme_regional: RegionInfo | None    # unemployment: Forem, Actiris, VDAB or ADG
    manquants: list[str]
    questions: list[str]
    tours_clarification: int
    contexte_rag: RagContext


Extractor = Callable[[list], CaseFile]


def notice_for_case(case: CaseFile) -> NoticePeriod | None:
    """Notice period of a dismissal (notice given by the employer) when both dates are known."""
    if "licenciement" not in case.cas_usage:
        return None
    if not (case.date_debut_contrat and case.date_notification_licenciement):
        return None
    try:
        notice = compute_notice_period(case.date_debut_contrat, case.date_notification_licenciement, "employeur")
    except ValueError:
        return None  # inconsistent dates: no calculation
    if case.type_contrat in ("CDD", "travail_nettement_defini", "interim"):
        return {**notice, "statut": "hors_perimetre", "semaines": None,
                "raison": f"Contrat {case.type_contrat} : l'article 37/2 vise le contrat à durée indéterminée."}
    if case.protection_speciale:
        notice = {**notice, "hypotheses": [*notice["hypotheses"], (
            "protection spéciale signalée (" + ", ".join(case.protection_speciale) + ") : le délai ne dit "
            "rien de la validité du licenciement ni des indemnités de protection"
        )]}
    return notice


def regional_office_for_case(case: CaseFile) -> RegionInfo | None:
    """Competent regional employment office (region of residence) for an unemployment case."""
    if "chomage" not in case.cas_usage or case.region_domicile == "inconnu":
        return None
    return region_info(case.region_domicile)


def default_extractor(model: str | None = None) -> Extractor:
    """Mistral extractor (reads MISTRAL_API_KEY from the environment)."""
    from langchain_mistralai import ChatMistralAI

    from ...ecotracker import EcoCallback

    model = model or INTAKE_MODEL
    llm = ChatMistralAI(model=model, temperature=0, callbacks=[EcoCallback("intake", "mistralai", model)])
    structured = llm.with_structured_output(CaseFile)
    return structured.invoke


def _all_required_schema(model: type[BaseModel]) -> type[BaseModel]:
    """Copy of the model where every field is required (same type, default stated in the description).

    Claude's structured outputs compile the schema into a grammar: each optional field makes it
    larger, and CaseFile's 23 optional fields exceed the limit ("Schema is too complex").
    Claude therefore fills in the default value explicitly when the information is not given.
    The added description text is sent to the model, so it stays in French.
    """
    fields = {}
    for name, info in model.model_fields.items():
        default = info.get_default(call_default_factory=True)
        description = f"{info.description or ''} (si non mentionné : {default!r})".strip()
        fields[name] = (info.annotation, Field(..., description=description))
    return create_model(f"{model.__name__}Required", __doc__=model.__doc__, **fields)


def claude_extractor(model: str = CLAUDE_INTAKE_MODEL) -> Extractor:
    """Claude extractor (reads ANTHROPIC_API_KEY from the environment)."""
    import anthropic

    from ...ecotracker import Stopwatch, record

    client = anthropic.Anthropic()
    claude_schema = _all_required_schema(CaseFile)
    ROLES = {"human": "user", "user": "user", "ai": "assistant", "assistant": "assistant"}

    @traceable(run_type="llm", name="claude_intake", metadata={"ls_provider": "anthropic", "ls_model_name": model})
    def extract(messages: list) -> CaseFile:
        # The graph sends [("system", prompt), *LangChain messages]: convert to Claude's format
        system, history = "", []
        for m in messages:
            role, content = m if isinstance(m, tuple) else (m.type, m.content)
            if role == "system":
                system = content
            else:
                history.append({"role": ROLES[role], "content": content})

        with Stopwatch() as stopwatch:
            response = client.messages.parse(
                model=model,
                max_tokens=16000,
                system=system,
                messages=history,
                output_format=claude_schema,         # all fields required (see _all_required_schema)
                output_config={"effort": "low"},     # simple extraction: little reasoning needed
            )
        record(
            source="intake", provider="anthropic", model=model,
            input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens,
            latency=stopwatch.elapsed,
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude refused the request")
        return CaseFile.model_validate(response.parsed_output.model_dump())

    return extract


PROVIDERS = {"mistral": default_extractor, "claude": claude_extractor}


def extractor_for(provider: str | None = None) -> Extractor:
    """Extractor of the requested provider, else INTAKE_PROVIDER, else Mistral."""
    name = (provider or os.getenv("INTAKE_PROVIDER") or "mistral").lower()
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider: {name!r} (choices: {', '.join(PROVIDERS)})")
    return PROVIDERS[name]()


def build_graph(
    extractor: Extractor | None = None, checkpointer: Any | None = None, today: date | None = None
):
    """Builds and compiles the graph. `extractor` can be injected (tests without API calls).

    `today` sets today's date (prompt and normalisation); defaults to the real date.
    Used by the evaluation, whose expected dates are computed at a reference date.
    """
    extract = extractor or extractor_for()

    def intake(state: State) -> dict:
        case = extract([("system", intake_prompt(today)), *state["messages"]])
        return {"case_file": case}

    def validation(state: State) -> dict:
        case = normalise(state["case_file"], today)
        missing = missing_required_fields(case)
        return {
            "case_file": case,
            "anciennete_mois": seniority_months(case, today),
            "preavis": notice_for_case(case),
            "organisme_regional": regional_office_for_case(case),
            "manquants": missing,
            # Questions are written here: when resuming after interrupt(), the clarification
            # node runs again, so it is better if it does nothing expensive.
            "questions": write_questions(missing, case.langue),
        }

    def clarification(state: State) -> dict:
        answer = interrupt(state["questions"])
        return {
            "messages": [("user", answer)],
            "tours_clarification": state.get("tours_clarification", 0) + 1,
        }

    def after_validation(state: State) -> str:
        if state["questions"] and state.get("tours_clarification", 0) < MAX_CLARIFICATION_ROUNDS:
            return "clarification"
        return "preparation_rag"

    def prepare_rag(state: State) -> dict:
        return {"contexte_rag": build_rag_context(state["case_file"])}

    g = StateGraph(State)
    g.add_node("intake", intake)
    g.add_node("validation", validation)
    g.add_node("clarification", clarification)
    g.add_node("preparation_rag", prepare_rag)
    g.add_edge(START, "intake")
    g.add_edge("intake", "validation")
    g.add_conditional_edges("validation", after_validation, ["clarification", "preparation_rag"])
    g.add_edge("clarification", "intake")
    g.add_edge("preparation_rag", END)

    if checkpointer is None:
        # Explicitly allow CaseFile in checkpoints (otherwise a warning, blocked in the future)
        serde = JsonPlusSerializer(allowed_msgpack_modules=[(CaseFile.__module__, CaseFile.__name__)])
        checkpointer = MemorySaver(serde=serde)
    return g.compile(checkpointer=checkpointer)
