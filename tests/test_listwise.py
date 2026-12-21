from llmrankers.listwise import create_permutation_instruction_chat
from llmrankers.rankers import SearchResult


def test_create_permutation_instruction_chat_terminates_when_prompt_exceeds_budget():
    # Even when the query alone exceeds the 4096 - 200 token budget,
    # max_length must stop at 0 instead of going negative (which slices [:-1] and loops forever).
    huge_query = "word " * 5000
    docs = [SearchResult(docid="d1", text="alpha beta gamma delta", score=1.0)]

    messages = create_permutation_instruction_chat(huge_query, docs, model_name="gpt-3.5-turbo")
    assert len(messages) == 6
    assert messages[3]["content"] == "[1] "
