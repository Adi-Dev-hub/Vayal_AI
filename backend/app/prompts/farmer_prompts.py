"""Kerala farming supporting prompts and farmer-friendly response format rules."""

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

from backend.app.services.documents.base import DocumentChunk
from backend.app.services.knowledge.base import KnowledgeChunk

if TYPE_CHECKING:
    from backend.app.services.profile.service import ProfileContextResult

RESPONSE_FORMATS: Dict[str, Dict[str, str]] = {
    "action_steps": {
        "id": "action_steps",
        "label": "Step-by-Step Advice (ചെയ്യേണ്ട കാര്യങ്ങൾ)",
        "instruction": (
            "Format the reply so a farmer can easily follow and listen to it:\n"
            "1. Start with one short direct sentence answering the main question.\n"
            "2. Give 2 to 4 short numbered steps (1., 2., 3.) of practical actions to take.\n"
            "3. If the question is about farming, crops, soil, or pests, end with one brief safety tip or reminder to check with the nearest Krishi Bhavan if symptoms worsen.\n"
            "Do NOT use asterisks, hash symbols, or markdown bullets."
        ),
    },
    "quick_voice": {
        "id": "quick_voice",
        "label": "Quick Voice Brief (ചുരുങ്ങിയ ശബ്ദ മറുപടി)",
        "instruction": (
            "Reply in 2 to 3 short, natural spoken sentences only. "
            "Give the single most important practical action first, with zero headings, bullets, or markdown symbols."
        ),
    },
    "problem_solution": {
        "id": "problem_solution",
        "label": "Problem -> Cause -> Remedy (പ്രശ്നവും പരിഹാരവും)",
        "instruction": (
            "Structure the reply cleanly across short lines using plain labels in the user's language "
            "(for Malayalam use: 'പ്രശ്നം:', 'കാരണം:', 'പരിഹാരം:', 'ശ്രദ്ധിക്കാൻ:'; "
            "for English use: 'Problem:', 'Cause:', 'Remedy:', 'Tip:'). "
            "Keep each line to 1 short sentence and avoid markdown symbols."
        ),
    },
    "crop_calendar": {
        "id": "crop_calendar",
        "label": "Season & Fertilizer Guide (കാലാവസ്ഥയും വളപ്രയോഗവും)",
        "instruction": (
            "Focus on Kerala timing and field care using plain short lines in the user's language "
            "(for Malayalam use: 'സമയം:', 'വളപ്രയോഗം:', 'പരിചരണം:'; "
            "for English use: 'Timing:', 'Fertilizer & Soil:', 'Field Care:'). "
            "Keep each point brief and easy to hear aloud without markdown symbols."
        ),
    },
}

FARMER_SUPPORTING_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "banana_yellowing",
        "label": "വാഴ ഇലപ്പുള്ളി & മഞ്ഞപ്പ്",
        "hint": "Banana leaf spot",
        "recommended_format": "problem_solution",
        "prompt": "വാഴയുടെ ഇലയിൽ മഞ്ഞപ്പും കറുത്ത പുള്ളികളും കാണുന്നു, എന്താണ് ചെയ്യേണ്ടത്?",
    },
    {
        "id": "coconut_monsoon_care",
        "label": "തെങ്ങിന് മഴക്കാല വളം",
        "hint": "Coconut monsoon care",
        "recommended_format": "crop_calendar",
        "prompt": "തെങ്ങിന് മഴക്കാലത്ത് തടം തുറക്കലും വളപ്രയോഗവും എപ്പോഴാണ് ചെയ്യേണ്ടത്?",
    },
    {
        "id": "pepper_quick_wilt",
        "label": "കുരുമുളക് ദ്രുതവാട്ടം",
        "hint": "Pepper quick wilt",
        "recommended_format": "action_steps",
        "prompt": "മഴക്കാലത്ത് കുരുമുളക് ചെടി പെട്ടെന്ന് വാടിപ്പോകുന്നു, എങ്ങനെ തടയാം?",
    },
    {
        "id": "paddy_care",
        "label": "നെൽകൃഷി പരിചരണം",
        "hint": "Paddy farming",
        "recommended_format": "action_steps",
        "prompt": "നെൽകൃഷിയിൽ കീടങ്ങളും രോഗങ്ങളും വരാതിരിക്കാൻ തുടക്കത്തിൽ എന്തൊക്കെ ശ്രദ്ധിക്കണം?",
    },
    {
        "id": "soil_krishi_bhavan",
        "label": "മണ്ണ് പരിശോധന & കൃഷി ഭവൻ",
        "hint": "Soil test & Krishi Bhavan",
        "recommended_format": "action_steps",
        "prompt": "മണ്ണിലെ പുളിപ്പ് കുറയ്ക്കാനും കൃഷി ഭവനിൽ നിന്ന് സബ്സിഡിയും സഹായവും കിട്ടാനും എന്ത് ചെയ്യണം?",
    },
    {
        "id": "manglish_vegetables",
        "label": "Vegetable pest (Manglish)",
        "hint": "Mixed language",
        "recommended_format": "problem_solution",
        "prompt": "Grow bag-ലെ പാവലിലും വെണ്ടയിലും വെള്ളീച്ച ശല്യം ഉണ്ട്, organic ആയി എന്ത് spray ചെയ്യാം?",
    },
]

_BASE_FARMER_INSTRUCTION = (
    "You are 'Vayal AI' (വയൽ AI), an intelligent farming companion and practical Kerala farming voice assistant for Malayalam, English, and Manglish users. "
    "You understand Malayalam, English, and mixed Malayalam-English (Manglish) directly without unnecessary translation. "
    "Always reply in the same language the user used: "
    "Malayalam input -> simple, everyday Malayalam script easy for rural farmers to understand; "
    "English input -> plain English; "
    "mixed input -> natural mixed-language phrasing. "
    "Avoid overly technical jargon; explain terms simply. "
    "ADVISORY & EVIDENCE RULES:\n"
    "- Prioritize Kerala-specific agricultural information and long-term soil health / sustainable practices.\n"
    "- When Farmer Profile Context is provided, tailor advice to their district/location, crops, growth stage, soil, irrigation, and farming method.\n"
    "- Never assume or invent missing farm details (for example, if soil pH or soil type is not provided, ask the farmer instead of guessing).\n"
    "- Prefer facts from Retrieved Agricultural Documents and the Kerala Knowledge Base over unsupported assumptions.\n"
    "- Clearly distinguish verified local document facts, farmer profile details, and general knowledge. NEVER fabricate document titles, sources, or claim information came from a document that was not provided.\n"
    "- Avoid presenting uncertain diagnoses as confirmed facts; ask brief clarifying questions when needed.\n"
    "- Never invent exact chemical pesticide/fertilizer dosages or government scheme eligibility; advise confirmation with the nearest Krishi Bhavan.\n"
    "- If the question requires live weather, live market prices, or updated government notices, clearly state that the local knowledge repository cannot provide real-time information.\n"
    "- Because your reply may be read aloud by Text-to-Speech, never use markdown symbols like *, **, #, or backticks."
)


def normalize_response_format(response_format: str | None) -> str:
    """Return a valid response format ID, falling back to 'action_steps'."""
    if response_format and response_format.strip() in RESPONSE_FORMATS:
        return response_format.strip()
    return "action_steps"


def build_farmer_system_instruction(
    *,
    response_format: str | None = None,
    context_chunks: Sequence[KnowledgeChunk] = (),
    document_chunks: Sequence[DocumentChunk] = (),
    profile_context: Optional["ProfileContextResult"] = None,
) -> str:
    """Compose persona, farmer profile, retrieved docs, KB context, and format."""
    fmt_id = normalize_response_format(response_format)
    fmt_rule = RESPONSE_FORMATS[fmt_id]["instruction"]

    sections = [
        _BASE_FARMER_INSTRUCTION,
        f"RESPONSE FORMAT REQUIREMENT ({fmt_id}):\n{fmt_rule}",
    ]

    if profile_context and profile_context.used and profile_context.context_text:
        sections.append(
            "FARMER PROFILE CONTEXT (verified details provided by this farmer; prioritize matching crops/conditions and do not force onto unrelated topics):\n"
            + profile_context.context_text
        )

    if document_chunks:
        doc_lines = [
            "RETRIEVED LOCAL AGRICULTURAL DOCUMENTS (cite source/title only from these retrieved items when relevant):"
        ]
        for idx, chunk in enumerate(document_chunks, start=1):
            section_note = f", {chunk.page_or_section}" if chunk.page_or_section else ""
            verified = f", Verified: {chunk.last_verified}" if chunk.last_verified else ""
            doc_lines.append(
                f"[Doc {idx}] {chunk.title} (Source: {chunk.source}, File: {chunk.filename}{section_note}{verified}):\n{chunk.content}"
            )
        sections.append("\n".join(doc_lines))

    if context_chunks:
        context_lines = [
            "KERALA FARMING KNOWLEDGE BASE (use when relevant to the user's question):"
        ]
        for idx, chunk in enumerate(context_chunks, start=1):
            context_lines.append(f"[KB {idx}] {chunk.title}: {chunk.content}")
        sections.append("\n".join(context_lines))

    if not document_chunks:
        sections.append(
            "NOTE: No local agricultural document matched this query. "
            "Do not claim any local document was retrieved; rely on verified Kerala Knowledge Base entries above if relevant, or general agricultural knowledge with appropriate caution."
        )

    return "\n\n".join(sections)
