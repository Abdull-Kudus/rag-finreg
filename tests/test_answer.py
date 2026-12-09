from finrag.answer import REFUSAL, answer, build_prompt, is_refusal, parse_citations
from finrag.retrieve import Hit


def hit(i: int, doc: str = "bog-cyber", page: int = 1) -> Hit:
    return Hit(i, doc, page, f"text {i}", "Cyber Directive", "Bank of Ghana", 0.0)


class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply
        self.prompts: list[str] = []

    def chat(self, system: str, user: str) -> str:
        self.prompts.append(user)
        return self.reply


def test_citations_map_to_pages_and_flag_out_of_range():
    hits = [hit(1, "bog-cyber", 7), hit(2, "bnr-cyber", 12)]
    cited, invalid = parse_citations("Ghana requires it [1]. Rwanda too [2][2]. Unknown [5].", hits)
    assert [(c.doc_id, c.page) for c in cited] == [("bog-cyber", 7), ("bnr-cyber", 12)]
    assert invalid == [5]


def test_prompt_numbers_sources_with_regulator_and_page():
    prompt = build_prompt("Q?", [hit(1, page=4)])
    assert "[1] Bank of Ghana - Cyber Directive, page 4" in prompt
    assert prompt.endswith("Question: Q?")


def test_answer_without_hits_refuses_without_calling_the_llm():
    llm = FakeLLM("should not be used")
    result = answer("Anything?", [], llm)
    assert result.refused and result.text == REFUSAL and llm.prompts == []


def test_refusal_detection():
    assert is_refusal("I could not find this in the documents.")
    assert not is_refusal("Banks must report within 24 hours [1].")


def test_cjk_bracket_citations_are_normalised():
    result = answer("Q?", [hit(1, "bog-cyber", 7), hit(2, "bnr-cyber", 12)], FakeLLM("Two hours【2】 and more [1]."))
    assert result.text == "Two hours[2] and more [1]."
    assert [c.number for c in result.citations] == [2, 1]
