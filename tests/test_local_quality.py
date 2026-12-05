from omlx.admin.local_quality import retrieval_prompt, score_retrieval


class CharTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        assert messages[0]["role"] == "user"
        return "<user>" + messages[0]["content"] + "</user><assistant>"

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(char) for char in text]


def test_retrieval_prompt_preserves_budget_and_places_record_inside_archive():
    filler = [ord("x")] * 1024
    tokens, expected = retrieval_prompt(CharTokenizer(), filler, "repeatable")
    text = "".join(map(chr, tokens))
    assert len(tokens) == len(filler)
    assert text.startswith("<user>") and text.endswith("</user><assistant>")
    assert text.index("BEGIN ARCHIVE") < text.index(expected["batch"]) < text.index("END ARCHIVE")
    assert retrieval_prompt(CharTokenizer(), filler, "repeatable") == (tokens, expected)


def test_retrieval_checks_values_and_format_separately():
    expected = {"batch": "A1", "packs": 14}
    assert score_retrieval('{"batch":"A1","packs":14}', expected) == {
        "batch": True, "packs": True, "json_only": True,
    }
    assert score_retrieval('The answer is {"batch":"A1","packs":true}.', expected) == {
        "batch": True, "packs": False, "json_only": False,
    }
    assert not any(score_retrieval("no JSON object", expected).values())
