"""Token-level exclusions on JSON schema formats (JSONSchemaFormat.exclude_tokens)."""

import json

import pytest

import xgrammar as xgr
from xgrammar.structural_tag import (
    AnyTextFormat,
    GrammarFormat,
    JSONSchemaFormat,
    OrFormat,
    SequenceFormat,
    StructuralTag,
    TokenFormat,
)

# A vocabulary where a control token "<|end|>" exists next to the ordinary tokens that spell
# the same text, as in chat formats whose control tokens decode to plain text.
VOCAB = [
    "{",
    "}",
    '"',
    ":",
    ",",
    "a",
    "b",
    "<",
    "|",
    "<|",
    "end",
    "|>",
    "<|end|>",
    "<|call|>",
    "a<|end|>",
    "key",
    "[",
    "]",
    '",',
    "1",
    "n",
    "s",
    "[EOS]",
]
T = {token: index for index, token in enumerate(VOCAB)}
END, CALL, EOS = T["<|end|>"], T["<|call|>"], T["[EOS]"]
CONTROLS = [END, CALL]
TOKENIZER_INFO = xgr.TokenizerInfo(VOCAB, stop_token_ids=EOS)


def compile_format(fmt, compiler=None):
    compiler = compiler or xgr.GrammarCompiler(TOKENIZER_INFO, cache_enabled=False)
    return compiler.compile_structural_tag(StructuralTag(format=fmt))


def schema_format(schema, exclude_tokens=CONTROLS, **kwargs):
    return JSONSchemaFormat(json_schema=schema, exclude_tokens=exclude_tokens, **kwargs)


def token_ids(tokens):
    return [T[token] if isinstance(token, str) else token for token in tokens]


def check_mask(matcher, vocab_size):
    """The mask must allow exactly the tokens that accept_token accepts."""
    mask = xgr.allocate_token_bitmask(1, vocab_size)
    matcher.fill_next_token_bitmask(mask)
    for token in range(vocab_size):
        allowed = bool((int(mask[0, token // 32]) >> (token % 32)) & 1)
        accepted = matcher.accept_token(token)
        if accepted:
            matcher.rollback(1)
        assert allowed == accepted, f"mask and accept_token disagree on token {token}"


def accepts(compiled, tokens, vocab_size=len(VOCAB)):
    """Whether the tokens are accepted one by one and complete the grammar."""
    matcher = xgr.GrammarMatcher(compiled)
    for token in token_ids(tokens):
        check_mask(matcher, vocab_size)
        if not matcher.accept_token(token):
            return False
    return matcher.is_terminated()


def rejects(compiled, tokens, vocab_size=len(VOCAB)):
    """Whether every token but the last is accepted and the last one is rejected."""
    matcher = xgr.GrammarMatcher(compiled)
    *prefix, last = token_ids(tokens)
    for token in prefix:
        check_mask(matcher, vocab_size)
        assert matcher.accept_token(token), f"token {token} of the prefix is rejected"
    check_mask(matcher, vocab_size)
    return not matcher.accept_token(last)


STRING_SCHEMAS = [
    {"type": "string"},
    {"type": "string", "maxLength": 16},
    {"type": "string", "minLength": 1, "maxLength": 16},
    {"type": "string", "pattern": "^[ab<|end>]*$"},
    {"type": "string", "pattern": "^[ab<|end>]{1,16}$"},
    # A long repetition in a pattern becomes a separate rule when the pattern is compiled.
    {"type": "string", "pattern": "^[ab<|end>]{1,300}$"},
]


@pytest.mark.parametrize("schema", STRING_SCHEMAS)
@pytest.mark.parametrize("control", CONTROLS)
def test_control_tokens_rejected_in_strings(schema, control):
    without = compile_format(schema_format(schema, exclude_tokens=[]))
    compiled = compile_format(schema_format(schema))
    tokens = ['"', "a", control, '"', EOS]
    # The text of the control token is valid string content, so it is accepted without exclusions.
    assert accepts(without, tokens) == (control == END or "pattern" not in schema)
    assert rejects(compiled, ['"', "a", control])
    assert accepts(compiled, ['"', "a", '"', EOS])


@pytest.mark.parametrize("schema", STRING_SCHEMAS)
def test_text_spelled_with_other_tokens_is_accepted(schema):
    compiled = compile_format(schema_format(schema))
    assert accepts(compiled, ['"', "<|", "end", "|>", '"', EOS])
    assert accepts(compiled, ['"', "a<|end|>", '"', EOS])
    assert accepts(compiled, ['"', "<", "|", "a", '"', EOS])


@pytest.mark.parametrize(
    "schema,accepted,rejected",
    [
        (
            {"type": "string", "minLength": 2, "maxLength": 3},
            [["a", "a"], ["a", "<|"]],
            [[], ["a"], ["a", "a", "b", "a"], ["<|", "end"]],
        ),
        ({"type": "string", "minLength": 3}, [["a", "b", "a"], ["a", "<|"]], [["a", "b"], ["<|"]]),
        ({"type": "string", "maxLength": 2}, [[], ["<|"]], [["<|", "a"], ["a", "a", "a"]]),
        ({"type": "string", "pattern": "^a{2}$"}, [["a", "a"]], [["a"], ["a", "a", "a"]]),
    ],
)
def test_length_bounds_are_enforced(schema, accepted, rejected, capfd):
    compiled = compile_format(schema_format(schema))
    assert "Ignoring" not in capfd.readouterr().err
    for value in accepted:
        assert accepts(compiled, ['"', *value, '"', EOS])
    for value in rejected:
        assert not accepts(compiled, ['"', *value, '"', EOS])


@pytest.mark.parametrize("schema", STRING_SCHEMAS[:3])
def test_grammar_is_unchanged_but_for_the_attribute(schema):
    # The exclusion is applied to the token masks, not compiled into the grammar: a bounded string
    # keeps its repetition and the grammar is not multiplied by an exclusion automaton.
    without = xgr.Grammar.from_structural_tag(StructuralTag(format=schema_format(schema, [])))
    grammar = xgr.Grammar.from_structural_tag(StructuralTag(format=schema_format(schema)))
    attribute = f"[exclude_tokens=({END}, {CALL})]"
    assert str(grammar).count(attribute) == 1
    assert str(grammar).replace(attribute, "") == str(without)


def test_property_names_and_nested_values():
    schema = {
        "type": "object",
        "properties": {"key": {"type": "array", "items": {"type": "string", "maxLength": 4}}},
        "required": ["key"],
        "additionalProperties": {"type": "string"},
    }
    compiled = compile_format(schema_format(schema))
    prefix = ["{", '"', "key", '"', ":", "[", '"']
    assert accepts(compiled, [*prefix, "a", '"', "]", "}", EOS])
    assert rejects(compiled, [*prefix, END])
    assert rejects(compiled, [*prefix, "a", CALL])
    additional = ["{", '"', "key", '"', ":", "[", "]", ",", '"']
    assert accepts(compiled, [*additional, "<|", "b", '"', ":", '"', "b", '"', "}", EOS])
    assert rejects(compiled, [*additional, END])
    assert rejects(compiled, [*additional, "b", '"', ":", '"', END])


def test_token_leaving_the_string_is_excluded():
    # A token that starts inside the content and ends outside it is excluded as well.
    schema = {
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
        "additionalProperties": {"type": "string"},
    }
    prefix = ["{", '"', "key", '"', ":", '"', "a"]
    without = compile_format(schema_format(schema, []))
    compiled = compile_format(schema_format(schema, ['",']))
    assert accepts(without, [*prefix, '",', '"', "b", '"', ":", '"', '"', "}", EOS])
    assert rejects(compiled, [*prefix, '",'])
    assert accepts(compiled, [*prefix, '"', ",", '"', "b", '"', ":", '"', '"', "}", EOS])


def test_tokens_outside_the_format_are_allowed():
    fmt = SequenceFormat(elements=[schema_format({"type": "string"}), TokenFormat(token=END)])
    compiled = compile_format(fmt)
    assert accepts(compiled, ['"', "a", '"', END, EOS])
    assert rejects(compiled, ['"', "a", END])
    text = SequenceFormat(elements=[schema_format({"type": "string"}), AnyTextFormat()])
    assert accepts(compile_format(text), ['"', "a", '"', END, "a", EOS])
    assert rejects(compile_format(text), ['"', END])


def test_combined_with_excludes():
    compiled = compile_format(schema_format({"type": "string"}, excludes=["<|end|>"]))
    assert rejects(compiled, ['"', END])
    assert rejects(compiled, ['"', "<|", "end", "|>"])
    assert rejects(compiled, ['"', CALL])
    assert accepts(compiled, ['"', "<|", "end", '"', EOS])


def test_token_strings_are_resolved():
    by_id = compile_format(schema_format({"type": "string"}, [END]))
    by_string = compile_format(schema_format({"type": "string"}, ["<|end|>"]))
    for compiled in (by_id, by_string):
        assert rejects(compiled, ['"', END])
        assert accepts(compiled, ['"', CALL, '"', EOS])
    with pytest.raises(Exception, match='"<\\|missing\\|>" not found in vocabulary'):
        compile_format(schema_format({"type": "string"}, ["<|missing|>"]))


@pytest.mark.parametrize("exclude_tokens", ["bad", [-1], [1.5], [""], [None]])
def test_invalid_exclude_tokens(exclude_tokens):
    # Pass serialized JSON to exercise native validation independently of Pydantic.
    tag = {
        "type": "structural_tag",
        "format": {
            "type": "json_schema",
            "json_schema": {"type": "string"},
            "exclude_tokens": exclude_tokens,
        },
    }
    with pytest.raises(Exception, match="exclude_tokens"):
        xgr.GrammarCompiler(TOKENIZER_INFO).compile_structural_tag(json.dumps(tag))


def test_out_of_vocabulary_token_id():
    with pytest.raises(Exception, match="out of the vocabulary range"):
        compile_format(schema_format({"type": "string"}, [len(VOCAB)]))


def test_cache_isolation_and_serialization():
    compiler = xgr.GrammarCompiler(TOKENIZER_INFO, cache_enabled=True)
    schema = {"type": "string", "maxLength": 8}
    tokens = ['"', "a", END, '"', EOS]
    for exclude_tokens, allowed in (([], True), ([END], False), ([CALL], True), ([], True)):
        compiled = compile_format(schema_format(schema, exclude_tokens), compiler)
        assert accepts(compiled, tokens) == allowed
        recovered = xgr.CompiledGrammar.deserialize_json(compiled.serialize_json(), TOKENIZER_INFO)
        assert accepts(recovered, tokens) == allowed
    # Two formats with the same schema keep their own exclusions.
    fmt = SequenceFormat(
        elements=[schema_format({"type": "string"}), schema_format({"type": "string"}, [])]
    )
    compiled = compile_format(fmt, compiler)
    assert accepts(compiled, ['"', "a", '"', '"', END, '"', EOS])
    assert rejects(compiled, ['"', END])


def test_rollback():
    compiled = compile_format(schema_format({"type": "string"}))
    matcher = xgr.GrammarMatcher(compiled)
    for token in ['"', "a", "<|"]:
        assert matcher.accept_token(T[token])
    matcher.rollback(2)
    assert not matcher.accept_token(END)
    assert matcher.accept_token(T["a"])
    assert matcher.accept_token(T['"'])
    assert matcher.accept_token(EOS)


def test_ebnf_attribute_round_trip():
    ebnf = f'root ::= value "]"\nvalue[exclude_tokens=({CALL}, {END}, {END})] ::= [a-z<|>]+\n'
    grammar = xgr.Grammar.from_ebnf(ebnf)
    assert f"value[exclude_tokens=({END}, {CALL})] ::=" in str(grammar)
    assert str(xgr.Grammar.from_ebnf(str(grammar))) == str(grammar)
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(grammar)
    assert rejects(compiled, ["a", END])
    assert rejects(compiled, [CALL])
    assert accepts(compiled, ["a", "<|", "end", "|>", "]", EOS])
    plain = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar('root ::= [a-z<|>]+ "]"')
    assert accepts(plain, ["a", END, "]", EOS])


def test_two_rules_and_an_alternative_at_the_same_position():
    ebnf = (
        'root ::= outer "]"\n'
        "outer ::= first | second | other\n"
        f'first[exclude_tokens=({END})] ::= "<|end|>"\n'
        f'second[exclude_tokens=({CALL})] ::= "<|call|>"\n'
        'other ::= "<" [a-z]*\n'
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert rejects(compiled, [END])
    assert rejects(compiled, [CALL])
    assert accepts(compiled, ["<|", "end", "|>", "]", EOS])
    assert accepts(compiled, ["<", "a", "]", EOS])


def test_token_edges_inside_the_rule():
    # Token-level matches inside the rule are excluded too; outside the rule they are not.
    ebnf = (
        f'root ::= value ExcludeToken({EOS}) "]"\n'
        f"value[exclude_tokens=({END})] ::= Token({END}, {CALL}) | ExcludeToken({EOS})\n"
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert rejects(compiled, [END])
    assert accepts(compiled, [CALL, END, "]", EOS])
    assert accepts(compiled, ["a", CALL, "]", EOS])


@pytest.mark.parametrize("count", ["{2,3}", "{1,2}"])
@pytest.mark.parametrize("body", ["[a-z<|>]*", "([a-z<|>]*)"])
def test_repeated_rule(count, body):
    # The repetition of a rule whose body is one element must keep the reference to the rule.
    ebnf = f'root ::= value{count} "]"\nvalue[exclude_tokens=({END})] ::= {body}\n'
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert rejects(compiled, ["a", END])
    assert accepts(compiled, ["a", "<|", "end", "|>", "]", EOS])


def test_stop_token_as_a_terminal_inside_the_rule():
    # A stop token whose text completes the grammar is accepted as a terminal, unless the rule it
    # would start in excludes it.
    inside = f'root ::= value\nvalue[exclude_tokens=({EOS})] ::= "a" "[EOS]"\n'
    outside = f'root ::= value "[EOS]"\nvalue[exclude_tokens=({EOS})] ::= "a"\n'
    compiler = xgr.GrammarCompiler(TOKENIZER_INFO)
    assert rejects(compiler.compile_grammar(inside), ["a", EOS])
    assert accepts(compiler.compile_grammar(outside), ["a", EOS])


def test_rule_used_inside_and_outside():
    # The exclusion follows the derivation: the same rule excludes the token only where it is
    # reached from inside the rule with exclude_tokens.
    ebnf = (
        f'root ::= value "]" body "]"\nvalue[exclude_tokens=({END})] ::= "a" body\n'
        "body ::= [a-z<|>]*\n"
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert rejects(compiled, ["a", "b", END])
    assert accepts(compiled, ["a", "b", "]", "b", END, "]", EOS])


@pytest.mark.parametrize("alternatives", ["value | body", "body | value"])
def test_rule_reached_inside_and_outside_at_the_same_position(alternatives):
    # The two derivations of body at the same position must stay apart. The recursion keeps body
    # from being inlined into both places.
    ebnf = (
        f'root ::= ({alternatives}) "]"\nvalue[exclude_tokens=({END})] ::= body\n'
        'body ::= [a-z<|>] body | ""\n'
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert accepts(compiled, [END, "]", EOS])
    assert accepts(compiled, ["a", END, "]", EOS])


def test_inner_rule_overrides_outer_exclusions():
    ebnf = (
        f'root ::= outer "]"\nouter[exclude_tokens=({END})] ::= "a" inner\n'
        f"inner[exclude_tokens=({CALL})] ::= [a-z<|>]*\n"
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert rejects(compiled, [END])
    assert rejects(compiled, ["a", CALL])
    assert accepts(compiled, ["a", END, "]", EOS])


def test_temperature_rules_inside_and_around_the_rule():
    # The parser state carries the innermost rule of each attribute; entering a rule with one
    # attribute keeps the rule of the other.
    ebnf = (
        'root ::= "a" warm "]"\n'
        'warm[temperature=0.6] ::= "a" value\n'
        f'value[exclude_tokens=({END})] ::= "b" cool\n'
        'cool[temperature=0.2] ::= [a-z<|>]* "{" inner\n'
        f'inner[temperature=0.4, exclude_tokens=({CALL})] ::= "<" [a-z<|>]*\n'
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    matcher = xgr.GrammarMatcher(compiled, default_temperature=0.1)
    tokens = ["a", "a", "b", "a", "{", "<", "a", "]"]
    temperatures = []
    for token in tokens:
        assert matcher.accept_token(T[token])
        temperatures.append(matcher.temperature)
    assert temperatures == pytest.approx([0.6, 0.6, 0.2, 0.2, 0.4, 0.4, 0.4, 0.1])
    assert rejects(compiled, [*tokens[:4], END])
    assert rejects(compiled, [*tokens[:6], CALL])
    assert accepts(compiled, [*tokens[:6], END, "]", EOS])


def test_schemas_with_and_without_exclusions_share_helper_rules():
    # Identical parts of two schemas may be compiled into shared rules.
    schema = {
        "type": "object",
        "properties": {"n": {"type": "number"}, "s": {"type": "string", "maxLength": 200}},
        "required": ["n", "s"],
    }
    fmt = SequenceFormat(elements=[schema_format(schema), schema_format(schema, [])])
    compiled = compile_format(fmt)
    value = ["{", '"', "n", '"', ":", "1", ",", '"', "s", '"', ":", '"', "a"]
    assert rejects(compiled, [*value, END])
    assert accepts(compiled, [*value, '"', "}", *value, END, '"', "}", EOS])


@pytest.mark.parametrize("exclude_tokens", [[], [END]])
def test_character_budget_boundary(exclude_tokens):
    # Within the longest token of the end of a character budget, masks are computed from every
    # state at once. The budget leaves room for the control token here.
    attribute = f"[exclude_tokens=({END})]" if exclude_tokens else ""
    ebnf = (
        'root ::= outer "]"\n' "outer[max_chars=8] ::= value\n" f"value{attribute} ::= [a-z<|>]*\n"
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert accepts(compiled, [END, "]", EOS]) == (not exclude_tokens)
    assert accepts(compiled, ["a", END, "]", EOS]) == (not exclude_tokens)
    assert accepts(compiled, ["a<|end|>", "]", EOS])
    assert accepts(compiled, ["<|", "end", "|>", "]", EOS])
    assert rejects(compiled, ["a<|end|>", "a"])


@pytest.mark.parametrize("budget", ["", "[max_chars=8]"])
def test_alternative_outside_the_rule_at_the_same_position(budget):
    # The mask of the other alternative's state also covers the excluded rule predicted at the
    # same position; only the excluded rule can match the control token's text.
    ebnf = (
        'root ::= outer "]"\n'
        f"outer{budget} ::= value | other\n"
        f"value[exclude_tokens=({END})] ::= [a-z<|>]*\n"
        'other ::= "<" [a-z]*\n'
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert rejects(compiled, [END])
    assert accepts(compiled, ["<|", "end", "|>", "]", EOS])
    assert accepts(compiled, ["<", "a", "]", EOS])


def test_token_edge_outside_the_rule_at_the_same_position():
    # The recheck of the mask must also try the token-level edges of the states.
    ebnf = f'root ::= value "]" | Token({END}) "]"\nvalue[exclude_tokens=({END})] ::= [a-z<|>]*\n'
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert accepts(compiled, [END, "]", EOS])
    assert rejects(compiled, ["a", END])


def test_mask_listing_the_excluded_token_already():
    # The compiled mask of the state rejects <|end|> already and lists the tokens it rejects.
    ebnf = (
        'root ::= value "]"\n'
        f'value[exclude_tokens=({END}, {CALL})] ::= [a-z<|>]{{1,3}} | [a-z<|>] "<|end|>"{{0,3}}\n'
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    check_mask(xgr.GrammarMatcher(compiled), len(VOCAB))
    assert accepts(compiled, ["a", "<|", "end", "|>", "]", EOS])


def test_token_starting_before_the_rule_is_not_excluded():
    # Only the first byte of a listed token is checked against the rules it starts in.
    ebnf = f'root ::= "a" value "]"\nvalue[exclude_tokens=({T["a<|end|>"]})] ::= [a-z<|>]*\n'
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert accepts(compiled, ["a<|end|>", "]", EOS])
    assert rejects(compiled, ["a", "a<|end|>"])


def test_attribute_inside_a_grammar_format():
    ebnf = f'root ::= value "]"\nvalue[exclude_tokens=({END})] ::= [a-z<|>]*\n'
    compiled = compile_format(GrammarFormat(grammar=ebnf))
    assert rejects(compiled, ["a", END])
    assert accepts(compiled, ["a", "<|", "end", "|>", "]", EOS])


def test_grammar_with_a_lazy_rule():
    # The bodies of lazy rules are flattened by a pass that rebuilds every rule of the grammar.
    ebnf = (
        f'root ::= value "]" tail\nvalue[exclude_tokens=({END})] ::= [a-z<|>]*\n'
        'tail[lazy] ::= [a-z]* "]"\n'
    )
    compiled = xgr.GrammarCompiler(TOKENIZER_INFO).compile_grammar(ebnf)
    assert rejects(compiled, ["a", END])
    assert accepts(compiled, ["a", "<|", "end", "|>", "]", "b", "]", EOS])


def test_schemas_sharing_a_repetition_body():
    # Both schemas compile the bounded string to the same repetition body; only the first
    # excludes <|end|>, so a string with it must continue as the second schema.
    string = {"type": "string", "maxLength": 20}
    first = {
        "type": "object",
        "properties": {"s": string, "a": {"type": "integer"}},
        "required": ["s", "a"],
    }
    second = {
        "type": "object",
        "properties": {"s": string, "n": {"type": "integer"}},
        "required": ["s", "n"],
    }
    compiled = compile_format(
        OrFormat(elements=[schema_format(first, [END]), schema_format(second, [])])
    )
    start, end = ["{", '"', "s", '"', ":", '"', "a"], ['"', ",", '"']
    assert rejects(compiled, [*start, END, *end, "a"])
    assert accepts(compiled, [*start, END, *end, "n", '"', ":", "1", "}", EOS])
    assert accepts(compiled, [*start, *end, "a", '"', ":", "1", "}", EOS])


def test_deserialization_rejects_unsorted_exclude_tokens():
    ebnf = f'root ::= value\nvalue[exclude_tokens=({END}, {CALL})] ::= "a"\n'
    grammar = xgr.Grammar.from_ebnf(ebnf)
    value = json.loads(grammar.serialize_json())
    for rule in value["rules"]:
        if rule[-1]:
            rule[-1] = rule[-1][::-1]
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.Grammar.deserialize_json(json.dumps(value))


def compile_with_vocab(vocab, ebnf):
    info = xgr.TokenizerInfo(vocab, stop_token_ids=len(vocab) - 1)
    return xgr.GrammarCompiler(info, cache_enabled=False).compile_grammar(ebnf), info


@pytest.mark.parametrize("order", ['value "x" | body "y"', 'body "y" | value "x"'])
def test_completion_returns_to_the_parent_of_its_own_derivation(order):
    # Only the derivation outside value can take <|end|>, so it must be followed by "y".
    vocab = ["<|end|>", "<", "|end|>", "x", "y", "[EOS]"]
    ebnf = f'root ::= {order}\nvalue[exclude_tokens=(0)] ::= body\nbody ::= "<|end|>" body | ""\n'
    compiled, _ = compile_with_vocab(vocab, ebnf)
    assert rejects(compiled, [0, 3], len(vocab))
    assert accepts(compiled, [0, 4, 5], len(vocab))
    assert accepts(compiled, [1, 2, 3, 5], len(vocab))


def test_token_that_starts_before_the_rule_and_ends_in_a_token_edge():
    vocab = ["a", "b", "y", "ab", "[EOS]"]
    ebnf = 'root ::= "a" value "y"\nvalue[exclude_tokens=(3)] ::= ExcludeToken(4)\n'
    compiled, _ = compile_with_vocab(vocab, ebnf)
    assert accepts(compiled, [3, 2, 4], len(vocab))
    assert rejects(compiled, [3, 1], len(vocab))
    assert accepts(compiled, [0, 1, 2, 4], len(vocab))
    assert rejects(compiled, [0, 3], len(vocab))


def test_root_rule_attribute():
    vocab = ["a", "b", "[EOS]"]
    compiled, _ = compile_with_vocab(vocab, "root[exclude_tokens=(0)] ::= [ab]+\n")
    assert rejects(compiled, [0], len(vocab))
    assert accepts(compiled, [1, 1, 2], len(vocab))


def test_deserialization_rejects_excluded_ids_outside_the_vocabulary():
    compiled, info = compile_with_vocab(["a", "b", "[EOS]"], 'root[exclude_tokens=(0)] ::= "a"\n')
    value = json.loads(compiled.serialize_json())
    for rule in value["grammar"]["rules"]:
        if rule[-1]:
            rule[-1] = [info.vocab_size]
    with pytest.raises(xgr.DeserializeFormatError):
        xgr.CompiledGrammar.deserialize_json(json.dumps(value), info)
