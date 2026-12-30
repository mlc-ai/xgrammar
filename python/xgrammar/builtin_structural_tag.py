import json
from typing import Any, Callable, Dict, FrozenSet, List, Literal, Optional, Tuple, Union
from urllib.parse import unquote

from pydantic import TypeAdapter

from .openai_tool_call_schema import (
    AllowedToolChoiceParam,
    BuiltinToolChoiceParam,
    BuiltinToolParam,
    FunctionDefinition,
    FunctionToolParam,
    NamedToolChoiceParam,
    ToolChoiceOptionParam,
    ToolParam,
)
from .structural_tag import (
    AnyTextFormat,
    AnyTokensFormat,
    ConstStringFormat,
    DispatchFormat,
    Format,
    JSONSchemaFormat,
    OptionalFormat,
    OrFormat,
    PlusFormat,
    RegexFormat,
    RepeatFormat,
    SequenceFormat,
    StarFormat,
    StructuralTag,
    TagFormat,
    TagsWithSeparatorFormat,
    TokenFormat,
    TokenTriggeredTagsFormat,
    TriggeredTagsFormat,
)

# ---------- API Functions ----------


def get_model_structural_tag(
    model: str,
    tools: Optional[List[Union[ToolParam, dict]]] = None,
    tool_choice: Union[ToolChoiceOptionParam, dict, None] = "auto",
    reasoning: Union[bool, Literal["enabled", "disabled", "auto"]] = "enabled",
    force_reasoning: bool = False,
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    token_markers: bool = False,
) -> StructuralTag:
    r"""Get a structural tag for a model's reasoning and tool-call output format.

    Use this function when a serving engine needs a structural tag that matches
    a model's tool-call syntax. Pass the model format, the available tools, and
    the desired tool choice policy.

    This API is designed to resemble OpenAI Chat Completions API.

    Function tools use the OpenAI Chat Completions shape:
    ``{"type": "function", "function": {...}}``.

    Builtin tools use a compact shape:

    - ``type`` is the provider-level builtin tool type, such as
      ``"web_search_preview"``.
    - ``name`` is the exact tool name that may appear in model output. If it is
      omitted, ``type`` is used as the output name.
    - ``parameters`` is the JSON schema used to constrain the arguments emitted
      by the model.

    Examples
    --------
    Ordinary function tool:

    .. code-block:: python

        structural_tag = get_model_structural_tag(
            "llama",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
        )

    Harmony with a builtin web search tool:

    .. code-block:: python

        structural_tag = get_model_structural_tag(
            "harmony",
            tools=[
                {
                    "type": "web_search_preview",
                    "name": "browser.search",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                }
            ],
        )

    Force an ordinary function tool:

    .. code-block:: python

        structural_tag = get_model_structural_tag(
            "llama",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
            tool_choice={
                "type": "function",
                "function": {"name": "get_weather"},
            },
        )

    Force a builtin tool by type and output name:

    .. code-block:: python

        structural_tag = get_model_structural_tag(
            "harmony",
            tools=[...],
            tool_choice={"type": "web_search_preview"},
        )

    Allow only a subset of tools:

    .. code-block:: python

        structural_tag = get_model_structural_tag(
            "harmony",
            tools=[...],
            tool_choice={
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [
                        {"type": "function", "function": {"name": "get_weather"}},
                        {"type": "web_search_preview"},
                    ],
                },
            },
        )

    Parameters
    ----------
    model : str
        The model type of the structural tag template. It should be one of the registered values.
    tools : Optional[List[Union[ToolParam, dict]]]
        Function and builtin tools available to the model. Function tools use
        the Chat Completions shape. Builtin tools use ``type`` plus optional
        ``name`` and ``parameters`` fields. Defaults to ``None``, which is
        treated as an empty list.
    tool_choice : Union[ToolChoiceOptionParam, dict, None]
        Controls whether the model may or must call tools. Defaults to
        ``"auto"``.

        - ``"auto"`` lets the model choose between text output and tool calls.
        - ``None`` is treated the same as ``"auto"``.
        - ``"none"`` disables all tools.
        - ``"required"`` requires at least one available tool.
        - ``{"type": "function", "function": {"name": ...}}`` forces one
          function tool.
        - ``{"type": <builtin_type>}`` forces one builtin tool. Builtin tool
          choices are matched by ``type``.
        - ``{"type": "allowed_tools", "allowed_tools": ...}`` limits the
          available tools before applying its ``mode``. Its ``tools`` list may
          contain both function refs and builtin refs. Builtin refs are matched
          by ``type``.
    reasoning : Union[bool, Literal["enabled", "disabled", "auto"]]
        Controls the model-specific reasoning section. Use the recommended
        string modes ``"enabled"``, ``"disabled"``, or ``"auto"``.
        For models with a leading reasoning block, ``"auto"`` allows either a
        complete block or a direct response/tool call. Defaults to ``"enabled"``.
        The boolean aliases ``True`` and ``False`` are deprecated but remain
        supported by this dispatcher as ``"enabled"`` and ``"disabled"``,
        respectively. Model-specific builders accept the three string modes.
    force_reasoning : bool
        Deprecated. Control whether to keep the reasoning part but leave its content empty.
        Now we will embed the model's specific behavior into the structural tag function, so
        only controlling ``reasoning`` is enough.
    any_order : bool
        Relax object property ordering for every tool-argument schema. When
        ``True``, ``any_order=True`` is applied to every :class:`JSONSchemaFormat`
        in the generated structural tag, so each tool's arguments may be emitted
        in any property order (see :class:`JSONSchemaFormat` for the exact
        semantics). When ``False`` (default), the declared property order is kept
        with full validation. Default: ``False``.
    exclude_special_tokens : bool
        Whether to forbid model special tokens (such as ``<think>`` and
        ``</think>``) from appearing inside the free-text and triggered-text
        spans of the structural tag. Defaults to ``True``, which keeps the
        free-text spans constrained to exclude those tokens. Set to ``False``
        to allow them to appear as plain text. For models that have no special
        tokens to exclude (such as ``"harmony"``), this has no effect.
        For Kimi-K3, Gemma 4, Muse and Inkling 2, this also applies to tool-argument string values without
        ``pattern``/``format`` and to property names, nested JSON strings included;
        ``minLength``/``maxLength`` on such strings are dropped with a warning.
    max_whitespace_cnt : Optional[int]
        Applied to every tool-argument :class:`JSONSchemaFormat`. Caps the number
        of consecutive whitespace characters. Setting it (e.g. ``2``) bounds runs
        of whitespace, which avoids the unbounded-whitespace outputs some models
        emit in bad cases that would otherwise blow up grammar
        compilation/matching. Default: ``None``.
    parallel_tool_calls : bool
        Whether the model may emit more than one tool call in a single response.
        Follows the OpenAI Chat Completions parameter of the same name. Default
        ``True``, which keeps the multi-call grammar. When ``False``, the
        structural tag allows at most one tool call, so the response holds
        exactly zero or one call under ``tool_choice="auto"`` and exactly one
        under ``"required"`` or a forced tool. Because a second call is no
        longer reachable, generation must end once the single call is closed:
        free text is still allowed *before* the call but not after it.
    token_markers : bool
        Whether to match the control markers (``<tool_call>``, ``</think>``, ...) as their
        dedicated tokens instead of as strings, for output parsers that recognise the markers by
        token ID. Supported for ``"glm_4_7"``, ``"hydra_1_flash"``, ``"inkling_2"``, ``"muse"``,
        ``"qwen_3"``, ``"qwen_3_5"`` and ``"qwen_3_coder"``. Default: ``False``.

    Notes
    -----
    If a tool's ``parameters`` field is omitted or ``None``, its generated
    arguments are unconstrained JSON. If a function tool has ``strict=False``,
    its ``parameters`` schema is also treated as unconstrained. MiniMax M3's
    fixed-name XML converter currently rejects such unconstrained schemas.

    Returns
    -------
    StructuralTag
        A structural tag for function calling format.

    Raises
    ------
    ValueError
        If tool lists, tool choices, reasoning modes, or required tool availability are invalid,
        or if ``token_markers`` is requested for a model that does not declare its markers.
    """

    func = _structural_tag_registry.get(model)
    if func is None:
        supported = list(_structural_tag_registry.keys())
        raise ValueError(f"Unknown format type: {model}, supported types: {supported}")

    if not isinstance(token_markers, bool):
        raise ValueError("The 'token_markers' argument must be a bool.")
    markers = _structural_tag_marker_tokens.get(model)
    if token_markers and markers is None:
        supported = list(_structural_tag_marker_tokens.keys())
        raise ValueError(
            f"token_markers is not supported for model {model}, supported models: {supported}"
        )

    function_tools, builtin_tools, simplified_tool_choice = normalize_tool_choice(
        tools, tool_choice
    )

    if isinstance(reasoning, bool):
        reasoning_mode = "enabled" if reasoning else "disabled"
    elif isinstance(reasoning, str) and reasoning in ("enabled", "disabled", "auto"):
        reasoning_mode = reasoning
    else:
        raise ValueError(
            "The 'reasoning' argument must be a bool or one of: " "'enabled', 'disabled', 'auto'."
        )

    if not isinstance(parallel_tool_calls, bool):
        raise ValueError("The 'parallel_tool_calls' argument must be a bool.")

    structural_tag = func(
        function_tools,
        builtin_tools,
        simplified_tool_choice,
        reasoning_mode,
        any_order=any_order,
        exclude_special_tokens=exclude_special_tokens,
        max_whitespace_cnt=max_whitespace_cnt,
        parallel_tool_calls=parallel_tool_calls,
    )
    if token_markers:
        assert markers is not None
        structural_tag = _bind_marker_tokens(structural_tag, markers)
    return structural_tag


# ---------- Helper Functions And Constants ----------


SimplifiedToolChoice = Literal["auto", "required", "forced"]
BuiltinStructuralTagFn = Callable[..., StructuralTag]
_TOOL_ADAPTER = TypeAdapter(ToolParam)
_TOOL_CHOICE_ADAPTER = TypeAdapter(ToolChoiceOptionParam)

_structural_tag_registry: Dict[str, BuiltinStructuralTagFn] = {}
_structural_tag_marker_tokens: Dict[str, List[str]] = {}


def normalize_tool_choice(
    tools: Optional[List[Union[ToolParam, dict]]] = None,
    tool_choice: Union[ToolChoiceOptionParam, dict, None] = "auto",
) -> Tuple[List[FunctionToolParam], List[BuiltinToolParam], SimplifiedToolChoice]:
    r"""Normalize tools and tool choice for structural tag builders.

    This helper exposes the model-independent part of
    :func:`get_model_structural_tag`. It is intended for serving engines that
    want to own their model-specific structural tag templates while reusing
    OpenAI-style tool and tool-choice handling.

    The return value is not a new public tool-calling protocol. It is a compact
    prepared form for structural tag builder functions:

    - ordinary function tools are returned as ``FunctionToolParam`` objects;
    - builtin/server tools are returned as ``BuiltinToolParam`` objects;
    - public tool-choice values are simplified to ``"auto"``, ``"required"``,
      or ``"forced"``.

    Parameters
    ----------
    tools : Optional[List[Union[ToolParam, dict]]]
        Function and builtin tools available to the model. Function tools use
        the OpenAI Chat Completions shape,
        ``{"type": "function", "function": {...}}``. Builtin tools use
        ``type`` plus optional ``name`` and ``parameters`` fields. ``None`` is
        treated as an empty list.
    tool_choice : Union[ToolChoiceOptionParam, dict, None]
        Controls whether the model may or must call tools. This accepts the
        same values as :func:`get_model_structural_tag`:

        - ``"auto"`` keeps all available tools and lets the builder allow text
          or tool calls.
        - ``None`` is treated as ``"auto"``.
        - ``"none"`` clears all tools and returns simplified choice
          ``"auto"``. Builders already interpret auto with no tools as
          text-only.
        - ``"required"`` keeps all available tools and requires at least one
          function or builtin tool to remain available.
        - ``{"type": "function", "function": {"name": ...}}`` filters to the
          named function tool and returns simplified choice ``"forced"``.
        - ``{"type": <builtin_type>}`` filters to exactly one builtin tool
          whose ``type`` matches and returns simplified choice ``"forced"``.
        - ``{"type": "allowed_tools", "allowed_tools": ...}`` filters to the
          referenced tools and returns the nested allowed-tools ``mode`` as the
          simplified choice.

    Returns
    -------
    Tuple[List[FunctionToolParam], List[BuiltinToolParam], SimplifiedToolChoice]
        A tuple of ``(function_tools, builtin_tools, simplified_tool_choice)``
        ready to pass to a model-specific structural tag builder.

    Raises
    ------
    ValueError
        If ``tools`` is not a list, a referenced tool is missing, a builtin
        tool choice does not match exactly one builtin tool, ``required`` leaves
        no available tools, or ``forced`` does not resolve to exactly one tool.

    Examples
    --------
    Build tool-choice handling with an external model-specific builder:

    .. code-block:: python

        function_tools, builtin_tools, tool_choice = normalize_tool_choice(
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                        },
                    },
                }
            ],
            tool_choice={
                "type": "function",
                "function": {"name": "get_weather"},
            },
        )

        structural_tag = build_my_model_structural_tag(
            function_tools,
            builtin_tools,
            tool_choice,
            reasoning="enabled",
        )
    """

    if tools is None:
        tools = []
    if not isinstance(tools, list):
        raise ValueError("The 'tools' argument must be a list.")

    normalized_tools = [
        (
            tool
            if isinstance(tool, (FunctionToolParam, BuiltinToolParam))
            else _TOOL_ADAPTER.validate_python(tool)
        )
        for tool in tools
    ]

    # Model-specific functions need separate lists because builtin tools may use
    # a different output channel or recipient from ordinary function tools.
    function_tools = [tool for tool in normalized_tools if isinstance(tool, FunctionToolParam)]
    builtin_tools = [tool for tool in normalized_tools if isinstance(tool, BuiltinToolParam)]

    if tool_choice is None:
        normalized_tool_choice: ToolChoiceOptionParam = "auto"
    else:
        normalized_tool_choice = _TOOL_CHOICE_ADAPTER.validate_python(tool_choice)

    simplified_tool_choice: SimplifiedToolChoice
    if isinstance(normalized_tool_choice, AllowedToolChoiceParam):
        function_tools, builtin_tools = _filter_allowed_tools(
            function_tools, builtin_tools, normalized_tool_choice
        )
        simplified_tool_choice = normalized_tool_choice.allowed_tools.mode
    elif isinstance(normalized_tool_choice, NamedToolChoiceParam):
        tool_name = normalized_tool_choice.function.name
        function_tools = [tool for tool in function_tools if tool.function.name == tool_name]
        if not function_tools:
            raise ValueError(f"The tool with name '{tool_name}' is not found in the tools list.")
        builtin_tools = []
        simplified_tool_choice = "forced"
    elif isinstance(normalized_tool_choice, BuiltinToolChoiceParam):
        function_tools = []
        builtin_tools = [tool for tool in builtin_tools if tool.type == normalized_tool_choice.type]
        if len(builtin_tools) != 1:
            raise ValueError(
                "Builtin tool choice must match exactly one builtin tool, "
                f"got {len(builtin_tools)} matches."
            )
        simplified_tool_choice = "forced"
    elif normalized_tool_choice == "none":
        # The internal functions already treat auto with no tools as text-only.
        function_tools = []
        builtin_tools = []
        simplified_tool_choice = "auto"
    else:
        simplified_tool_choice = normalized_tool_choice

    if simplified_tool_choice == "required" and not function_tools and not builtin_tools:
        raise ValueError(
            "The 'tools' list is empty, which is not allowed when " "'tool_choice' is 'required'."
        )
    if simplified_tool_choice == "forced" and len(function_tools) + len(builtin_tools) != 1:
        raise ValueError("Forced tool choice must resolve to exactly one tool.")

    return function_tools, builtin_tools, simplified_tool_choice


def _get_function_parameters(
    function: Union[FunctionDefinition, BuiltinToolParam]
) -> Union[Dict[str, Any], bool]:
    """Return the JSON schema used for constrained tool arguments.

    ``None`` parameters and non-strict function tools are intentionally mapped
    to ``True`` so the generated arguments remain syntactically constrained but
    schema-unconstrained.
    """

    if isinstance(function, FunctionDefinition) and function.strict is False:
        return True
    if function.parameters is None:
        return True
    return function.parameters


def _get_builtin_tool_name(tool: BuiltinToolParam) -> str:
    """Return the model-output name for a builtin tool."""

    return tool.name or tool.type


def _text_excludes(exclude_special_tokens: bool, tokens: List[str]) -> List[str]:
    """Resolve the tokens to forbid inside a structural tag's free-text spans.

    Built-in structural tags normally forbid model special tokens (such as
    ``<think>`` and ``</think>``) from appearing inside the free-text and
    triggered-text spans, so the model cannot emit them as plain text. Some
    downstream setups do not want this restriction. When
    ``exclude_special_tokens`` is ``True`` (the default), this returns
    *tokens* unchanged; when ``False``, it returns an empty list so nothing is
    excluded.
    """

    return list(tokens) if exclude_special_tokens else []


def _build_reasoning_prefix(
    *,
    reasoning_mode: Literal["enabled", "disabled", "auto"],
    think_tag_begin: str,
    think_tag_end: str,
    exclude_special_tokens: bool,
    reasoning_exclude_tokens: List[str],
    prompt_end_with_think: bool = True,
    reasoning_suffix: str = "",
) -> Optional[Format]:
    """Build a conventional leading reasoning block.

    ``enabled`` continues an opener already present in the prompt by default.
    ``auto`` makes a complete reasoning block optional. ``disabled`` omits the
    block. Models with a different protocol keep their model-specific assembly.
    """

    if reasoning_mode not in ("enabled", "disabled", "auto"):
        raise ValueError(
            "The 'reasoning_mode' argument must be one of: 'enabled', 'disabled', 'auto'."
        )
    if reasoning_mode == "disabled":
        return None

    begin = "" if reasoning_mode == "enabled" and prompt_end_with_think else think_tag_begin
    prefix: Format = TagFormat(
        begin=begin,
        content=AnyTextFormat(
            excludes=_text_excludes(exclude_special_tokens, reasoning_exclude_tokens)
        ),
        end=think_tag_end,
    )
    if reasoning_suffix:
        prefix = SequenceFormat(elements=[prefix, ConstStringFormat(value=reasoning_suffix)])
    if reasoning_mode == "auto":
        prefix = OptionalFormat(content=prefix)
    return prefix


def _assemble_structural_tag(prefix: Optional[Format], suffix: Format) -> StructuralTag:
    """Assemble an optional reasoning prefix and a model-specific suffix."""

    if prefix is None:
        return StructuralTag(format=suffix)
    return StructuralTag(format=SequenceFormat(elements=[prefix, suffix]))


def _bind_marker_tokens(structural_tag: StructuralTag, markers: List[str]) -> StructuralTag:
    """Match the given marker strings as their dedicated tokens instead of as text.

    Markers in triggers, tag ``begin``/``end`` and constant strings become token formats; the
    surrounding text is kept, and markers inside schema-driven content stay strings. Free text
    under a token end becomes :class:`AnyTokensFormat` (its ``excludes`` must be markers) and in
    token-triggered free text marker ``excludes`` become token-level (other excludes are dropped),
    so free text may contain a marker spelled from sub-tokens: use this only with parsers that
    recognise markers by token ID. Compile the result with a tokenizer-configured
    :class:`GrammarCompiler`. Markers under a :class:`RepeatFormat` stay strings; a token end over
    a Repeat or Dispatch format, or a list-valued ``end`` with an alternative ending in a marker,
    raises :class:`ValueError`.

    Parameters
    ----------
    structural_tag : StructuralTag
        The structural tag to rewrite, typically from :func:`get_model_structural_tag`.
    markers : List[str]
        Marker strings that are single tokens in the target tokenizer.

    Returns
    -------
    StructuralTag
        The rewritten structural tag, or ``structural_tag`` itself if no marker occurs in it.
    """

    unique_markers = {marker for marker in markers if marker}
    if not unique_markers:
        return structural_tag
    bound = _MarkerBinder(unique_markers).bind(structural_tag.format)
    if bound is structural_tag.format:
        return structural_tag
    return structural_tag.model_copy(update={"format": bound})


class _MarkerBinder:
    def __init__(self, markers: "set[str]") -> None:
        # Longest first, so a marker that extends another marker wins.
        self._markers = sorted(markers, key=len, reverse=True)

    def bind(self, fmt: Format) -> Format:
        if isinstance(fmt, ConstStringFormat):
            return self._bind_const_string(fmt)
        if isinstance(fmt, TagFormat):
            return self._bind_tag(fmt)
        if isinstance(fmt, TriggeredTagsFormat):
            return self._bind_triggered_tags(fmt)
        if isinstance(fmt, TagsWithSeparatorFormat):
            return _replace(fmt, "tags", [self._bind_tag(tag) for tag in fmt.tags])
        if isinstance(fmt, (SequenceFormat, OrFormat)):
            return _replace(fmt, "elements", [self.bind(element) for element in fmt.elements])
        if isinstance(fmt, (OptionalFormat, PlusFormat, StarFormat)):
            return _replace(fmt, "content", self.bind(fmt.content))
        # RepeatFormat is left untouched: token formats beneath it are not
        # resolved against the tokenizer, so its markers stay strings.
        return fmt

    def _leading_marker(self, text: str) -> Optional[str]:
        return next((marker for marker in self._markers if text.startswith(marker)), None)

    def _trailing_marker(self, text: str) -> Optional[str]:
        return next((marker for marker in self._markers if text.endswith(marker)), None)

    def _split_literal(self, text: str) -> List[Format]:
        """Split a literal into const strings and marker tokens."""
        parts: List[Format] = []
        while text:
            best: Optional[Tuple[int, str]] = None
            for marker in self._markers:
                index = text.find(marker)
                if index != -1 and (best is None or index < best[0]):
                    best = (index, marker)
            if best is None:
                parts.append(ConstStringFormat(value=text))
                break
            index, marker = best
            if index:
                parts.append(ConstStringFormat(value=text[:index]))
            parts.append(TokenFormat(token=marker))
            text = text[index + len(marker) :]
        return parts

    def _bind_const_string(self, fmt: ConstStringFormat) -> Format:
        parts = self._split_literal(fmt.value)
        if not parts or (len(parts) == 1 and isinstance(parts[0], ConstStringFormat)):
            return fmt
        if len(parts) == 1:
            return parts[0]
        return SequenceFormat(elements=parts)

    def _bind_tag(
        self, tag: TagFormat, *, begin_marker: Optional[str] = None, keep_begin: bool = False
    ) -> TagFormat:
        """Move a leading begin marker and a trailing end marker onto tokens.

        The rest of ``begin`` and ``end`` is folded into the tag content so the
        accepted text stays the same.
        """
        begin = tag.begin
        end = tag.end
        lead: List[Format] = []
        tail: List[Format] = []
        if isinstance(begin, str) and not keep_begin:
            marker = begin_marker or self._leading_marker(begin)
            if marker is not None and begin.startswith(marker):
                lead = self._split_literal(begin[len(marker) :])
                begin = TokenFormat(token=marker)
        end_marker: Optional[str] = None
        if isinstance(end, list):
            bound = [alt for alt in end if self._trailing_marker(alt) is not None]
            if bound:
                raise ValueError(
                    "Token markers cannot bind a tag whose `end` is a list of alternatives "
                    f"when one of them ends with a marker (got {bound!r}); use a single end "
                    "string or leave that tag unbound"
                )
        if isinstance(end, str):
            end_marker = self._trailing_marker(end)
            if end_marker is not None:
                tail = self._split_literal(end[: -len(end_marker)])
                end = TokenFormat(token=end_marker)
        content = self.bind(tag.content)
        if end_marker is not None:
            # String-level free text does not see a token end; make it token-level so the end
            # token stops it.
            content = self._token_level(content)
        if lead or tail:
            content = SequenceFormat(elements=[*lead, content, *tail])
        if begin is tag.begin and end is tag.end and content is tag.content:
            return tag
        return tag.model_copy(update={"begin": begin, "content": content, "end": end})

    def _bind_triggered_tags(self, fmt: TriggeredTagsFormat) -> Format:
        """Dispatch on the marker token when every trigger starts with it."""
        marker = next(
            (
                marker
                for marker in self._markers
                if all(trigger.startswith(marker) for trigger in fmt.triggers)
                and all(
                    isinstance(tag.begin, str) and tag.begin.startswith(marker) for tag in fmt.tags
                )
            ),
            None,
        )
        if marker is None:
            # The trigger is ordinary text; keep string dispatch but still bind
            # the markers inside the tags.
            return _replace(fmt, "tags", [self._bind_tag(tag, keep_begin=True) for tag in fmt.tags])
        return TokenTriggeredTagsFormat(
            trigger_tokens=[marker],
            tags=[self._bind_tag(tag, begin_marker=marker) for tag in fmt.tags],
            # Only markers are known to be single tokens; other string excludes
            # cannot be expressed at the token level and are dropped.
            exclude_tokens=[text for text in fmt.excludes if text in self._markers],
            at_least_one=fmt.at_least_one,
            stop_after_first=fmt.stop_after_first,
        )

    def _token_level(self, fmt: Format) -> Format:
        """Turn the free text under a token end into token-level formats."""
        if isinstance(fmt, AnyTextFormat):
            if fmt.max_chars is not None or any(text not in self._markers for text in fmt.excludes):
                raise ValueError(
                    "Token markers need the free text under a token end to be token-level: "
                    f"its excludes must be markers and max_chars unset (got {fmt!r})"
                )
            return AnyTokensFormat(exclude_tokens=list(fmt.excludes), max_tokens=fmt.max_tokens)
        if isinstance(fmt, TriggeredTagsFormat):
            raise ValueError(
                "Token markers cannot keep string-triggered tags under a token end; "
                "their triggers must start with a marker"
            )
        if isinstance(fmt, (SequenceFormat, OrFormat)):
            return _replace(fmt, "elements", [self._token_level(e) for e in fmt.elements])
        if isinstance(fmt, (OptionalFormat, PlusFormat, StarFormat)):
            return _replace(fmt, "content", self._token_level(fmt.content))
        if isinstance(fmt, (RepeatFormat, DispatchFormat)):
            raise ValueError(
                "Token markers cannot put a token end over a Repeat or Dispatch format; "
                "the free text inside it would stay string-level"
            )
        return fmt


def _replace(fmt: Format, field: str, value: Any) -> Format:
    """Copy ``fmt`` with ``field`` replaced, unless nothing actually changed."""
    current = getattr(fmt, field)
    if isinstance(value, list):
        unchanged = len(value) == len(current) and all(
            new is old for new, old in zip(value, current)
        )
    else:
        unchanged = value is current
    return fmt if unchanged else fmt.model_copy(update={field: value})


def _filter_allowed_tools(
    tools: List[FunctionToolParam],
    builtin_tools: List[BuiltinToolParam],
    tool_choice: AllowedToolChoiceParam,
) -> Tuple[List[FunctionToolParam], List[BuiltinToolParam]]:
    """Filter tools according to a public allowed-tools tool choice."""

    allowed_function_names = set()
    allowed_builtin_types = set()
    for allowed_tool in tool_choice.allowed_tools.tools:
        if allowed_tool.type == "function":
            if allowed_tool.function is None:
                raise ValueError("Allowed function tool references must include 'function'.")
            allowed_function_names.add(allowed_tool.function.name)
        else:
            allowed_builtin_types.add(allowed_tool.type)

    missing_function_names = allowed_function_names - {tool.function.name for tool in tools}
    if missing_function_names:
        raise ValueError(
            f"Allowed function tools are not found in the tools list: {missing_function_names}."
        )

    filtered_builtin_tools = [tool for tool in builtin_tools if tool.type in allowed_builtin_types]
    matched_builtin_types = {tool.type for tool in filtered_builtin_tools}
    missing_builtin_refs = allowed_builtin_types - matched_builtin_types
    if missing_builtin_refs:
        raise ValueError(
            f"Allowed builtin tools are not found in the tools list: {missing_builtin_refs}."
        )

    filtered_tools = [tool for tool in tools if tool.function.name in allowed_function_names]
    return filtered_tools, filtered_builtin_tools


def register_model_structural_tag(name: str, *, marker_tokens: Optional[List[str]] = None):
    """Register a model-specific structural tag function under *name*.

    The decorated function is stored in the internal registry so that
    :func:`get_model_structural_tag` can look it up by the ``model``
    argument. Use this to add support for a new model format.

    Parameters
    ----------
    name : str
        The model format key, e.g. ``"llama"``, ``"harmony"``.
    marker_tokens : Optional[List[str]]
        The model's control markers that are single tokens in its tokenizer. Declaring them
        enables ``token_markers=True`` in :func:`get_model_structural_tag`. Default: ``None``.

    Examples
    --------
    .. code-block:: python

        @register_model_structural_tag("my_model")
        def get_my_model_structural_tag(
            tools=None, builtin_tools=None, tool_choice="auto",
            reasoning="enabled", **kwargs,
        ):
            ...
    """

    def decorator(func):
        _structural_tag_registry[name] = func
        if marker_tokens is None:
            _structural_tag_marker_tokens.pop(name, None)
        else:
            _structural_tag_marker_tokens[name] = list(marker_tokens)
        return func

    return decorator


# ---------- Each Built-in Structural Tag Function ----------


@register_model_structural_tag("llama")
def get_llama_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get Llama style structural tag format.

    Corresponding model key: ``"llama"``.

    Reference: https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: ignored because this format has no reasoning part.

    Supported models:

    - Meta-Llama-3
    - Llama-3.1
    - Llama-3.2

    Returns
    -------
    StructuralTag
        A structural tag for function calling format.
        This format is used by Llama 3 and other models that follow the same style.
    """
    TOOL_NAME_PREFIX = '{"name": "'
    PARAMETERS_FIELD_PREFIX = '", "parameters": '
    TOOL_OBJECT_BEGIN_PREFIX = '{"name": "'
    TOOL_OBJECT_PARAMETERS_PREFIX = '", "parameters": '
    TOOLS_TRIGGER = '{"name": '
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]

    tools = tools or []
    if builtin_tools:
        raise ValueError("Llama does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(TOOL_OBJECT_BEGIN_PREFIX + name + TOOL_OBJECT_PARAMETERS_PREFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end="}",
                )
            )

        if len(tags) > 0:
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOLS_TRIGGER],
                tags=tags,
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = TagFormat(
            begin=(TOOL_NAME_PREFIX + function.name + PARAMETERS_FIELD_PREFIX),
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(function),
                any_order=any_order,
                max_whitespace_cnt=max_whitespace_cnt,
            ),
            end="}",
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(TOOL_OBJECT_BEGIN_PREFIX + name + TOOL_OBJECT_PARAMETERS_PREFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end="}",
                )
            )
        assert len(tags) > 0
        suffix_tag = TriggeredTagsFormat(
            triggers=[TOOLS_TRIGGER],
            tags=tags,
            excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
            at_least_one=True,
            stop_after_first=not parallel_tool_calls,
        )

    return StructuralTag(format=suffix_tag)


@register_model_structural_tag("kimi")
def get_kimi_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get Kimi-K2 style structural tag format.

    Corresponding model key: ``"kimi"``.

    Reference: https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/docs/tool_call_guidance.md

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: ``"enabled"`` keeps the reasoning part,
      ``"disabled"`` removes it, and ``"auto"`` makes a complete reasoning
      block optional.

    Supported models:

    - Kimi-K2
    - Kimi-K2.5

    Returns
    -------
    StructuralTag
        A structural tag template.
        This format is used by Kimi-K2 and other models that follow the same style.
    """
    TOOL_CALL_BEGIN = "<|tool_call_begin|>"
    TOOL_CALL_BEGIN_PREFIX = f"{TOOL_CALL_BEGIN}functions."
    TOOL_CALL_SUFFIX = ":"
    TOOL_CALL_ARGUMENT_BEGIN = "<|tool_call_argument_begin|>"
    TOOL_CALL_END = "<|tool_call_end|>"
    TOOL_CALLS_SECTION_BEGIN = "<|tool_calls_section_begin|>"
    TOOL_CALLS_SECTION_END = "<|tool_calls_section_end|>"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]

    tools = tools or []
    if builtin_tools:
        raise ValueError("Kimi does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN_PREFIX}{name}{TOOL_CALL_SUFFIX}",
                    content=SequenceFormat(
                        elements=[
                            RegexFormat(pattern=r"\d+"),
                            ConstStringFormat(value=TOOL_CALL_ARGUMENT_BEGIN),
                            JSONSchemaFormat(
                                json_schema=parameters,
                                any_order=any_order,
                                max_whitespace_cnt=max_whitespace_cnt,
                            ),
                        ]
                    ),
                    end=TOOL_CALL_END,
                )
            )

        if len(tags) > 0:
            inner_tool_calls = TagsWithSeparatorFormat(
                tags=tags, separator="", at_least_one=True, stop_after_first=not parallel_tool_calls
            )
            tool_calls = TagFormat(
                begin=TOOL_CALLS_SECTION_BEGIN, content=inner_tool_calls, end=TOOL_CALLS_SECTION_END
            )
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALLS_SECTION_BEGIN],
                tags=[tool_calls],
                excludes=_text_excludes(
                    exclude_special_tokens, [*THINK_EXCLUDE_TOKENS, TOOL_CALL_BEGIN]
                ),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOL_CALLS_SECTION_BEGIN),
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN_PREFIX}{function.name}{TOOL_CALL_SUFFIX}",
                    content=SequenceFormat(
                        elements=[
                            RegexFormat(pattern=r"\d+"),
                            ConstStringFormat(value=TOOL_CALL_ARGUMENT_BEGIN),
                            JSONSchemaFormat(
                                json_schema=_get_function_parameters(function),
                                any_order=any_order,
                                max_whitespace_cnt=max_whitespace_cnt,
                            ),
                        ]
                    ),
                    end=TOOL_CALL_END,
                ),
                ConstStringFormat(value=TOOL_CALLS_SECTION_END),
            ]
        )
    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN_PREFIX}{name}{TOOL_CALL_SUFFIX}",
                    content=SequenceFormat(
                        elements=[
                            RegexFormat(pattern=r"\d+"),
                            ConstStringFormat(value=TOOL_CALL_ARGUMENT_BEGIN),
                            JSONSchemaFormat(
                                json_schema=parameters,
                                any_order=any_order,
                                max_whitespace_cnt=max_whitespace_cnt,
                            ),
                        ]
                    ),
                    end=TOOL_CALL_END,
                )
            )
        assert len(tags) > 0
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOL_CALLS_SECTION_BEGIN),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator="",
                    at_least_one=True,
                    stop_after_first=not parallel_tool_calls,
                ),
                ConstStringFormat(value=TOOL_CALLS_SECTION_END),
            ]
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        # Kimi-K2 does not prefill <think>; preserve enabled mode's acceptance of it.
        reasoning_exclude_tokens=THINK_EXCLUDE_TOKENS if reasoning == "auto" else [],
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("kimi_k3")
def get_kimi_k3_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    r"""Get Kimi-K3 style structural tag format.

    Corresponding model key: ``"kimi_k3"``.

    Kimi-K3 uses a token-delimited block format instead of the Kimi-K2 style. An
    assistant message looks like::

        <|open|>think<|sep|>...<|close|>think<|sep|>
        <|open|>response<|sep|>...<|close|>response<|sep|>
        <|open|>tools<|sep|>
            <|open|>call tool="NAME" index="1"<|sep|>
                <|open|>argument key="KEY" type="TYPE"<|sep|>VALUE<|close|>argument<|sep|>
                ...
            <|close|>call<|sep|>
            ...
        <|close|>tools<|sep|>
        <|close|>message<|sep|>

    (line breaks above are for readability only; the blocks are emitted back to
    back).

    The chat template's generation prompt already ends with the opening marker of
    the first block -- ``<|open|>think<|sep|>`` in thinking mode and
    ``<|open|>response<|sep|>`` otherwise -- so the constrained output starts
    *inside* that block's body and this structural tag does not include that
    marker. Every later marker is generated by the model.

    The tool-call arguments are emitted one tag per argument and are constrained
    by :class:`JSONSchemaFormat` with ``style="kimi_k3_xml"``: string values are
    raw text, and other value types remain JSON-style. With ``exclude_special_tokens=True``,
    string values without ``pattern``/``format`` and property names exclude ``<|open|>``,
    ``<|close|>``, and ``<|sep|>`` (see :class:`JSONSchemaFormat` for the exact rules);
    argument and call wrappers remain outside this exclusion scope.

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: selects ``"enabled"``, ``"disabled"``, or adaptive
      ``"auto"`` reasoning.

    Supported models:

    - Kimi-K3

    Returns
    -------
    StructuralTag
        A structural tag template.
        This format is used by Kimi-K3 and other models that follow the same style.
    """
    OPEN = "<|open|>"
    CLOSE = "<|close|>"
    SEP = "<|sep|>"
    THINK_BEGIN = f"{OPEN}think{SEP}"
    THINK_END = f"{CLOSE}think{SEP}"
    RESPONSE_BEGIN = f"{OPEN}response{SEP}"
    RESPONSE_END = f"{CLOSE}response{SEP}"
    TOOLS_SECTION_BEGIN = f"{OPEN}tools{SEP}"
    TOOLS_SECTION_END = f"{CLOSE}tools{SEP}"
    TOOL_CALL_BEGIN_PREFIX = f'{OPEN}call tool="'
    TOOL_CALL_INDEX_PREFIX = '" index="'
    TOOL_CALL_BEGIN_SUFFIX = f'"{SEP}'
    TOOL_CALL_END = f"{CLOSE}call{SEP}"
    MESSAGE_END = f"{CLOSE}message{SEP}"
    SPECIAL_EXCLUDE_TOKENS = [OPEN, CLOSE]
    XML_STYLE = "kimi_k3_xml"

    def _make_call_tag(function: FunctionDefinition) -> TagFormat:
        # <|open|>call tool="NAME" index="N"<|sep|>arguments<|close|>call<|sep|>
        return TagFormat(
            begin=f"{TOOL_CALL_BEGIN_PREFIX}{function.name}{TOOL_CALL_INDEX_PREFIX}",
            content=SequenceFormat(
                elements=[
                    RegexFormat(pattern=r"\d+"),
                    ConstStringFormat(value=TOOL_CALL_BEGIN_SUFFIX),
                    JSONSchemaFormat(
                        json_schema=_get_function_parameters(function),
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                        excludes=_text_excludes(exclude_special_tokens, [OPEN, CLOSE, SEP]),
                    ),
                ]
            ),
            end=TOOL_CALL_END,
        )

    tools = tools or []
    if builtin_tools:
        raise ValueError("Kimi K3 does not support builtin tools.")
    tools_part: Optional[Any] = None
    if tool_choice == "auto":
        tags = [_make_call_tag(tool.function) for tool in tools]
        if len(tags) > 0:
            tools_part = OptionalFormat(
                content=TagFormat(
                    begin=TOOLS_SECTION_BEGIN,
                    content=TagsWithSeparatorFormat(
                        tags=tags,
                        separator="",
                        at_least_one=True,
                        stop_after_first=not parallel_tool_calls,
                    ),
                    end=TOOLS_SECTION_END,
                )
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        tools_part = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOLS_SECTION_BEGIN),
                _make_call_tag(tools[0].function),
                ConstStringFormat(value=TOOLS_SECTION_END),
            ]
        )

    elif tool_choice == "required":
        tags = [_make_call_tag(tool.function) for tool in tools]
        assert len(tags) > 0
        tools_part = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOLS_SECTION_BEGIN),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator="",
                    at_least_one=True,
                    stop_after_first=not parallel_tool_calls,
                ),
                ConstStringFormat(value=TOOLS_SECTION_END),
            ]
        )

    # The generation prompt already emitted the first block's opening marker, so the
    # constrained output starts inside its body: the think body in reasoning mode, the
    # response body otherwise. Only the remaining markers are generated by the model.
    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_BEGIN,
        think_tag_end=THINK_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=SPECIAL_EXCLUDE_TOKENS,
    )
    elements: List[Any] = []
    if prefix_tag is not None:
        elements.append(prefix_tag)
    elements.append(
        TagFormat(
            begin="" if reasoning == "disabled" else RESPONSE_BEGIN,
            content=AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, SPECIAL_EXCLUDE_TOKENS)
            ),
            end=RESPONSE_END,
        )
    )
    if tools_part is not None:
        elements.append(tools_part)
    # The message closes right after the last block;
    elements.append(ConstStringFormat(value=MESSAGE_END))

    return StructuralTag(format=SequenceFormat(elements=elements))


@register_model_structural_tag("deepseek_r1")
def get_deepseek_r1_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get DeepSeek-R1 style structural tag format.

    Corresponding model key: ``"deepseek_r1"``.

    Reference: https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/main/tokenizer_config.json

    Supported models:

    - DeepSeek-R1
    - DeepSeek-R1-0528
    """
    TOOL_CALLS_BEGIN = "<｜tool▁calls▁begin｜>"
    TOOL_CALLS_END = "<｜tool▁calls▁end｜>"
    TOOL_CALL_BEGIN = "<｜tool▁call▁begin｜>"
    TOOL_CALL_END = "<｜tool▁call▁end｜>"
    TOOL_SEP = "<｜tool▁sep｜>"
    JSON_RENDER_BEGIN = "\n```json\n"
    JSON_RENDER_END = "\n```"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]

    tools = tools or []
    if builtin_tools:
        raise ValueError("DeepSeek R1 does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN}function{TOOL_SEP}{name}{JSON_RENDER_BEGIN}",
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=f"{JSON_RENDER_END}{TOOL_CALL_END}",
                )
            )

        if len(tags) > 0:
            inner_tool_calls = TagsWithSeparatorFormat(
                tags=tags,
                separator="\n",
                at_least_one=True,
                stop_after_first=not parallel_tool_calls,
            )
            tool_calls = TagFormat(
                begin=TOOL_CALLS_BEGIN, content=inner_tool_calls, end=TOOL_CALLS_END
            )
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALLS_BEGIN],
                tags=[tool_calls],
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        parameters = _get_function_parameters(function)
        suffix_tag = TagFormat(
            begin=f"{TOOL_CALLS_BEGIN}{TOOL_CALL_BEGIN}function{TOOL_SEP}{function.name}{JSON_RENDER_BEGIN}",
            content=JSONSchemaFormat(
                json_schema=parameters, any_order=any_order, max_whitespace_cnt=max_whitespace_cnt
            ),
            end=f"{JSON_RENDER_END}{TOOL_CALL_END}{TOOL_CALLS_END}",
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN}function{TOOL_SEP}{name}{JSON_RENDER_BEGIN}",
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=f"{JSON_RENDER_END}{TOOL_CALL_END}",
                )
            )

        assert len(tags) > 0
        inner_tool_calls = TagsWithSeparatorFormat(
            tags=tags, separator="\n", at_least_one=True, stop_after_first=not parallel_tool_calls
        )
        suffix_tag = TagFormat(begin=TOOL_CALLS_BEGIN, content=inner_tool_calls, end=TOOL_CALLS_END)

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=THINK_EXCLUDE_TOKENS,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("deepseek_v3_1")
def get_deepseek_v3_1_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get DeepSeek-V3.1 style structural tag format.

    Corresponding model key: ``"deepseek_v3_1"``.

    Reference: https://huggingface.co/deepseek-ai/DeepSeek-V3.1/blob/main/tokenizer_config.json

    Supported models:

    - DeepSeek-V3.1
    - DeepSeek-V3.2-Exp
    """
    TOOL_CALLS_BEGIN = "<｜tool▁calls▁begin｜>"
    TOOL_CALLS_END = "<｜tool▁calls▁end｜>"
    TOOL_CALL_BEGIN = "<｜tool▁call▁begin｜>"
    TOOL_CALL_END = "<｜tool▁call▁end｜>"
    TOOL_SEP = "<｜tool▁sep｜>"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]

    tools = tools or []
    if builtin_tools:
        raise ValueError("DeepSeek V3.1 does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN}{name}{TOOL_SEP}",
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )

        if len(tags) > 0:
            inner_tool_calls = TagsWithSeparatorFormat(
                tags=tags, separator="", at_least_one=True, stop_after_first=not parallel_tool_calls
            )
            tool_calls = TagFormat(
                begin=TOOL_CALLS_BEGIN, content=inner_tool_calls, end=TOOL_CALLS_END
            )
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALLS_BEGIN],
                tags=[tool_calls],
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        parameters = _get_function_parameters(function)
        suffix_tag = TagFormat(
            begin=f"{TOOL_CALLS_BEGIN}{TOOL_CALL_BEGIN}{function.name}{TOOL_SEP}",
            content=JSONSchemaFormat(
                json_schema=parameters, any_order=any_order, max_whitespace_cnt=max_whitespace_cnt
            ),
            end=f"{TOOL_CALL_END}{TOOL_CALLS_END}",
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN}{name}{TOOL_SEP}",
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )

        assert len(tags) > 0
        inner_tool_calls = TagsWithSeparatorFormat(
            tags=tags, separator="", at_least_one=True, stop_after_first=not parallel_tool_calls
        )
        suffix_tag = TagFormat(begin=TOOL_CALLS_BEGIN, content=inner_tool_calls, end=TOOL_CALLS_END)

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=THINK_EXCLUDE_TOKENS,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


_QWEN_MARKER_TOKENS = ["<think>", "</think>", "<tool_call>", "</tool_call>"]


@register_model_structural_tag("qwen_3_5", marker_tokens=_QWEN_MARKER_TOKENS)
@register_model_structural_tag("qwen_3_coder", marker_tokens=_QWEN_MARKER_TOKENS)
def get_qwen_3_5_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get Qwen XML tool-call structural tag format.

    Corresponding model keys: ``"qwen_3_5"`` and ``"qwen_3_coder"``.

    Reference: https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8/blob/main/chat_template.jinja

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: controls whether the reasoning prefix is required,
      omitted, or optional before the tool/text suffix.

    Supported models:

    - Qwen3.5
    - Qwen3.6
    - Qwen3-Coder
    - Qwen3-Coder-Next

    Returns
    -------
    StructuralTag
        A structural tag for Qwen XML function calling format.
    """
    TOOL_CALL_BEGIN_PREFIX = "<tool_call>\n<function="
    TOOL_CALL_BEGIN_SUFFIX = ">\n"
    TOOL_CALL_END = "\n</function>\n</tool_call>"
    TOOL_CALL_TRIGGER = "<tool_call>\n<function="
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_SUFFIX = "\n\n"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]
    tools = tools or []
    if builtin_tools:
        raise ValueError("Qwen 3.5 does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN_PREFIX}{name}{TOOL_CALL_BEGIN_SUFFIX}",
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style="qwen_xml",
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )

        if len(tags) > 0:
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALL_TRIGGER],
                tags=tags,
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = TagFormat(
            begin=f"{TOOL_CALL_BEGIN_PREFIX}{function.name}{TOOL_CALL_BEGIN_SUFFIX}",
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(function),
                style="qwen_xml",
                any_order=any_order,
                max_whitespace_cnt=max_whitespace_cnt,
            ),
            end=TOOL_CALL_END,
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN_PREFIX}{name}{TOOL_CALL_BEGIN_SUFFIX}",
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style="qwen_xml",
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )

        assert len(tags) > 0
        suffix_tag = TriggeredTagsFormat(
            triggers=[TOOL_CALL_TRIGGER],
            tags=tags,
            excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
            at_least_one=True,
            stop_after_first=not parallel_tool_calls,
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=THINK_EXCLUDE_TOKENS,
        reasoning_suffix=THINK_SUFFIX,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


get_qwen_3_coder_structural_tag = get_qwen_3_5_structural_tag
"""Deprecated alias for :func:`get_qwen_3_5_structural_tag`."""


@register_model_structural_tag("mimo")
def get_mimo_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get MiMo-V2.6 style structural tag format.

    Corresponding model key: ``"mimo"``.

    Reference: https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/chat_template.jinja

    MiMo uses the Qwen XML parameter format, but without the newlines that
    Qwen3-Coder puts between the wrapper tags::

        <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>

    String arguments are raw text; other values are JSON. Arguments are
    constrained by :class:`JSONSchemaFormat` with ``style="qwen_xml"``.

    With ``enable_thinking=True`` the chat template ends the generation prompt
    at ``<|im_start|>assistant\\n``, so ``reasoning="enabled"`` generates the
    complete ``<think>...</think>`` block. With ``enable_thinking=False`` the
    template renders ``<think></think>`` into the prompt; use
    ``reasoning="disabled"``, also when the serving engine manages reasoning
    itself.

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: selects ``"enabled"``, ``"disabled"``, or adaptive
      ``"auto"`` reasoning.

    Supported models:

    - MiMo-V2.6-Pro-RL
    - MiMo-V2.6-Flash-RL

    Returns
    -------
    StructuralTag
        A structural tag for MiMo function calling format.
    """
    if builtin_tools:
        raise ValueError("MiMo does not support builtin tools.")

    tool_start = "<tool_call>"
    text_excludes = ["<think>", "</think>", "</tool_call>", "<function="]
    reasoning_excludes = [tool_start, *text_excludes]
    tags = [
        TagFormat(
            begin=f"{tool_start}<function={tool.function.name}>",
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(tool.function),
                style="qwen_xml",
                any_order=any_order,
                max_whitespace_cnt=max_whitespace_cnt,
            ),
            end="</function></tool_call>",
        )
        for tool in tools or []
    ]
    if tool_choice == "forced":
        if not tags:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        suffix_tag = tags[0]
    elif tool_choice in ("auto", "required"):
        if tool_choice == "required" and not tags:
            raise ValueError("Required tool choice needs at least one function tool.")
        if tags:
            suffix_tag = TriggeredTagsFormat(
                triggers=[tool_start],
                tags=tags,
                excludes=_text_excludes(exclude_special_tokens, text_excludes),
                at_least_one=tool_choice == "required",
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, reasoning_excludes)
            )
    else:
        raise ValueError(f"Unsupported tool choice: {tool_choice}")

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin="<think>",
        think_tag_end="</think>",
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=reasoning_excludes,
        prompt_end_with_think=False,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("qwen_3", marker_tokens=_QWEN_MARKER_TOKENS)
def get_qwen_3_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get Qwen3 style structural tag format.

    Corresponding model key: ``"qwen_3"``.

    Reference: https://qwen.readthedocs.io/en/latest/framework/function_call.html

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: controls whether the reasoning block is required,
      omitted, or optional.

    Supported models:

    - Qwen3
    - Qwen3-Next

    Returns
    -------
    StructuralTag
        A structural tag template.
        This format is used by Qwen3 and other models that follow the same style.
    """
    TOOL_CALL_BEGIN_PREFIX = '<tool_call>\n{"name": "'
    ARGUMENTS_FIELD_PREFIX = '", "arguments": '
    TOOL_CALL_END = "}\n</tool_call>"
    TOOL_CALL_TRIGGER = "<tool_call>"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_SUFFIX = "\n\n"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]

    tools = tools or []
    if builtin_tools:
        raise ValueError("Qwen 3 does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(TOOL_CALL_BEGIN_PREFIX + name + ARGUMENTS_FIELD_PREFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )
        if len(tags) > 0:
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALL_TRIGGER],
                tags=tags,
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = TagFormat(
            begin=(TOOL_CALL_BEGIN_PREFIX + function.name + ARGUMENTS_FIELD_PREFIX),
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(function),
                any_order=any_order,
                max_whitespace_cnt=max_whitespace_cnt,
            ),
            end=TOOL_CALL_END,
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(TOOL_CALL_BEGIN_PREFIX + name + ARGUMENTS_FIELD_PREFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )

        assert len(tags) > 0
        suffix_tag = TriggeredTagsFormat(
            triggers=[TOOL_CALL_TRIGGER],
            tags=tags,
            excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
            at_least_one=True,
            stop_after_first=not parallel_tool_calls,
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=THINK_EXCLUDE_TOKENS,
        reasoning_suffix=THINK_SUFFIX,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("harmony")
def get_harmony_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get harmony(gpt-oss) style structural tag format.

    Corresponding model key: ``"harmony"``.

    Reference: https://developers.openai.com/cookbook/articles/openai-harmony
    Reference: https://huggingface.co/openai/gpt-oss-120b/blob/main/chat_template.jinja

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``builtin_tools``: a list of builtin tools. Each builtin tool should
      provide ``type``, optional ``name``, and ``parameters`` fields.
    - ``reasoning``: controls whether the analysis channel is available.

    Supported models:

    - gpt-oss

    Returns
    -------
    StructuralTag
        A structural tag template.
        This format is in OpenAI Harmony Response Format, which is used by GPT-oss
        and other models that follow the same style.
    """
    CALL_END = "<|call|>"
    FINAL_BEGIN = "<|channel|>final<|message|>"
    FINAL_END = ["<|end|>", "<|return|>"]
    ANALYSIS_BEGIN = "<|channel|>analysis<|message|>"
    TAG_SEPARATOR = "<|start|>assistant"

    def _function_tool_tags(name, parameters):
        """Generate tags for all supported harmony function tool call formats."""
        content = JSONSchemaFormat(
            json_schema=parameters, any_order=any_order, max_whitespace_cnt=max_whitespace_cnt
        )
        return [
            TagFormat(
                begin=f"<|channel|>commentary to=functions.{name}<|constrain|>json<|message|>",
                content=content,
                end=CALL_END,
            ),
            TagFormat(
                begin=f" to=functions.{name}<|channel|>commentary <|constrain|>json<|message|>",
                content=content,
                end=CALL_END,
            ),
            TagFormat(
                begin=f" to=functions.{name}<|channel|>commentary json<|message|>",
                content=content,
                end=CALL_END,
            ),
        ]

    def _builtin_tool_tags(name, parameters):
        """Generate tags for supported harmony builtin tool call formats."""
        content = JSONSchemaFormat(
            json_schema=parameters, any_order=any_order, max_whitespace_cnt=max_whitespace_cnt
        )
        return [
            TagFormat(
                begin=f"<|channel|>commentary to={name} code<|message|>",
                content=content,
                end=CALL_END,
            ),
            TagFormat(
                begin=f" to={name}<|channel|>commentary code<|message|>",
                content=content,
                end=CALL_END,
            ),
        ]

    tools = tools or []
    builtin_tools = builtin_tools or []
    tags = []

    if tool_choice == "auto":

        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            tags.extend(_function_tool_tags(function.name, parameters))

        for tool in builtin_tools:
            parameters = _get_function_parameters(tool)
            name = _get_builtin_tool_name(tool)
            tags.extend(_builtin_tool_tags(name, parameters))

        final_tag = TagFormat(begin=FINAL_BEGIN, content=AnyTextFormat(), end=FINAL_END)
        tags.append(final_tag)

    elif tool_choice == "forced":
        if builtin_tools:
            tags.extend(
                _builtin_tool_tags(
                    _get_builtin_tool_name(builtin_tools[0]),
                    _get_function_parameters(builtin_tools[0]),
                )
            )
        elif tools:
            function = tools[0].function
            tags.extend(_function_tool_tags(function.name, _get_function_parameters(function)))
        else:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")

    elif tool_choice == "required":
        for tool in builtin_tools:
            parameters = _get_function_parameters(tool)
            name = _get_builtin_tool_name(tool)
            tags.extend(_builtin_tool_tags(name, parameters))
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            tags.extend(_function_tool_tags(function.name, parameters))
        assert len(tags) > 0

    if reasoning != "disabled":
        analysis_tag = TagFormat(begin=ANALYSIS_BEGIN, content=AnyTextFormat(), end=FINAL_END)
        tags.append(analysis_tag)

    call_tags = [tag for tag in tags if tag.end == CALL_END]
    message_tags = [tag for tag in tags if tag.end != CALL_END]
    if tool_choice == "auto" and (parallel_tool_calls or not call_tags):
        tags_with_separator = TagsWithSeparatorFormat(tags=tags, separator=TAG_SEPARATOR)
        return StructuralTag(format=tags_with_separator)

    # Harmony carries tool calls, analysis and final messages in one message stream, so
    # capping the stream at a single message would also forbid an ordinary reasoning or
    # final message. Cap the tool-call messages alone: other messages first, then the
    # calls, which end the turn. "required" and forced need a call; a forced tool, or
    # parallel_tool_calls=False, allows exactly one.
    calls = TagsWithSeparatorFormat(
        tags=call_tags,
        separator=TAG_SEPARATOR,
        at_least_one=True,
        stop_after_first=not parallel_tool_calls or tool_choice == "forced",
    )
    if not message_tags:
        return StructuralTag(format=calls)
    messages_then_calls = SequenceFormat(
        elements=[
            TagsWithSeparatorFormat(tags=message_tags, separator=TAG_SEPARATOR, at_least_one=True),
            ConstStringFormat(value=TAG_SEPARATOR),
            calls,
        ]
    )
    elements = [calls, messages_then_calls]
    if tool_choice == "auto":
        elements.insert(0, TagsWithSeparatorFormat(tags=message_tags, separator=TAG_SEPARATOR))
    return StructuralTag(format=OrFormat(elements=elements))


@register_model_structural_tag("deepseek_v3_2")
def get_deepseek_v3_2_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get DeepSeek-V3.2 style structural tag format.

    Corresponding model key: ``"deepseek_v3_2"``.

    Supported models:

    - DeepSeek-V3.2
    """
    INVOKE_BEGIN_PREFIX = '<｜DSML｜invoke name="'
    INVOKE_BEGIN_SUFFIX = '">\n'
    # INVOKE_END keeps a trailing "\n" so the final invoke is followed by a
    # single "\n" before </｜DSML｜function_calls>, matching the official
    # DeepSeek-V3.2 chat template. The separator between consecutive invokes
    # is intentionally empty: the chat template joins tool calls with a single
    # "\n" and that "\n" is already supplied by INVOKE_END.
    INVOKE_END = "</｜DSML｜invoke>\n"
    INVOKE_SEPARATOR = ""
    TOOL_CALLS_PREFIX = "\n\n"
    FUNCTION_CALLS_BEGIN = "<｜DSML｜function_calls>\n"
    FUNCTION_CALLS_END = "</｜DSML｜function_calls>"
    FUNCTION_CALLS_TRIGGER = "<｜DSML｜function_calls>"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]
    XML_STYLE = "deepseek_xml"

    tools = tools or []
    if builtin_tools:
        raise ValueError("DeepSeek V3.2 does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                )
            )

        # generate function calling triggered tag
        if len(tags) > 0:
            function_calling_tags = TagsWithSeparatorFormat(
                tags=tags,
                separator=INVOKE_SEPARATOR,
                at_least_one=True,
                stop_after_first=not parallel_tool_calls,
            )

            suffix_tag = TriggeredTagsFormat(
                triggers=[FUNCTION_CALLS_TRIGGER],
                tags=[
                    TagFormat(
                        begin=FUNCTION_CALLS_BEGIN,
                        content=function_calling_tags,
                        end=FUNCTION_CALLS_END,
                    )
                ],
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOL_CALLS_PREFIX + FUNCTION_CALLS_BEGIN),
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + function.name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=_get_function_parameters(function),
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                ),
                ConstStringFormat(value=FUNCTION_CALLS_END),
            ]
        )
    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                )
            )
        assert len(tags) > 0
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOL_CALLS_PREFIX + FUNCTION_CALLS_BEGIN),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator=INVOKE_SEPARATOR,
                    at_least_one=True,
                    stop_after_first=not parallel_tool_calls,
                ),
                ConstStringFormat(value=FUNCTION_CALLS_END),
            ]
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=THINK_EXCLUDE_TOKENS,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("minimax")
def get_minimax_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get MiniMax-M2.5 style structural tag format.

    Corresponding model key: ``"minimax"``.

    Supported models:

    - MiniMax-M2.5
    - MiniMax-M2.7

    Returns
    -------
    StructuralTag
        A structural tag for MiniMax function calling format.
    """
    INVOKE_BEGIN_PREFIX = '<invoke name="'
    INVOKE_BEGIN_SUFFIX = '">\n'
    INVOKE_END = "</invoke>\n"
    TOOL_CALL_BEGIN = "<minimax:tool_call>\n"
    TOOL_CALL_END = "</minimax:tool_call>"
    TOOL_CALL_TRIGGER = "<minimax:tool_call>"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_SUFFIX = "\n\n"
    EMPTY_THINK_CONTENT = "\n</think>\n\n"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]
    XML_STYLE = "minimax_xml"

    tools = tools or []
    if builtin_tools:
        raise ValueError("MiniMax does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                )
            )

        # generate function calling triggered tag
        if len(tags) > 0:
            function_calling_tags = TagsWithSeparatorFormat(
                tags=tags, separator="", at_least_one=True, stop_after_first=not parallel_tool_calls
            )

            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALL_TRIGGER],
                tags=[
                    TagFormat(
                        begin=TOOL_CALL_BEGIN, content=function_calling_tags, end=TOOL_CALL_END
                    )
                ],
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value="\n" + TOOL_CALL_BEGIN),
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + function.name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=_get_function_parameters(function),
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                ),
                ConstStringFormat(value=TOOL_CALL_END),
            ]
        )
    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                )
            )
        assert len(tags) > 0
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value="\n" + TOOL_CALL_BEGIN),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator="",
                    at_least_one=True,
                    stop_after_first=not parallel_tool_calls,
                ),
                ConstStringFormat(value=TOOL_CALL_END),
            ]
        )

    if reasoning == "disabled":
        return StructuralTag(
            format=SequenceFormat(
                elements=[
                    ConstStringFormat(value=EMPTY_THINK_CONTENT),
                    ConstStringFormat(value=THINK_SUFFIX),
                    suffix_tag,
                ]
            )
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=[] if reasoning == "enabled" else THINK_EXCLUDE_TOKENS,
        reasoning_suffix=THINK_SUFFIX,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("minimax_m3")
def get_minimax_m3_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "auto",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get MiniMax-M3 style structural tag format.

    MiniMax M3 recursively encodes tool arguments as namespace-prefixed XML.
    With ``reasoning="enabled"``, the matching generation prompt has
    already emitted ``<mm:think>`` and constrained output starts inside its
    body. ``"disabled"`` starts directly at the response body after the matching
    prompt. ``"auto"`` matches the ``adaptive`` prompt and accepts
    either a complete reasoning block or a direct response/tool call, optionally
    prefixed by ``</mm:think>`` when skipping reasoning. ``"auto"`` is the default
    for this model-specific builder.

    Corresponding model key: ``"minimax_m3"``.

    Supported models:

    - MiniMax-M3

    Returns
    -------
    StructuralTag
        A structural tag for MiniMax M3 reasoning and function calling.
    """
    NAMESPACE = "]<]minimax[>["
    INVOKE_BEGIN_PREFIX = NAMESPACE + '<invoke name="'
    INVOKE_BEGIN_SUFFIX = '">'
    INVOKE_END = NAMESPACE + "</invoke>\n"
    TOOL_CALL_BEGIN = NAMESPACE + "<tool_call>\n"
    TOOL_CALL_END = NAMESPACE + "</tool_call>"
    TOOL_CALL_TRIGGER = NAMESPACE + "<tool_call>"
    THINK_TAG_BEGIN = "<mm:think>"
    THINK_TAG_END = "</mm:think>"
    XML_STYLE = "minimax_m3_xml"

    # Do not exclude the bare namespace: every M3 element and the tool-call trigger share it.
    stray_tool_markers = [TOOL_CALL_END, NAMESPACE + "<invoke", NAMESPACE + "</invoke>"]
    suffix_excludes = [THINK_TAG_BEGIN, THINK_TAG_END, *stray_tool_markers]
    reasoning_excludes = [TOOL_CALL_TRIGGER, *suffix_excludes]

    tools = tools or []
    builtin_tools = builtin_tools or []
    if builtin_tools:
        raise ValueError("MiniMax M3 does not support builtin tools.")

    invoke_tags = [
        TagFormat(
            begin=INVOKE_BEGIN_PREFIX + tool.function.name + INVOKE_BEGIN_SUFFIX,
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(tool.function),
                style=XML_STYLE,
                any_order=any_order,
                max_whitespace_cnt=max_whitespace_cnt,
            ),
            end=INVOKE_END,
        )
        for tool in tools
    ]

    def make_tool_call_tag(tags: List[TagFormat], *, allow_multiple: bool = True) -> TagFormat:
        content = (
            TagsWithSeparatorFormat(
                tags=tags, separator="", at_least_one=True, stop_after_first=not parallel_tool_calls
            )
            if allow_multiple
            else tags[0]
        )
        return TagFormat(begin=TOOL_CALL_BEGIN, content=content, end=TOOL_CALL_END)

    if tool_choice == "auto":
        if invoke_tags:
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALL_TRIGGER],
                tags=[make_tool_call_tag(invoke_tags)],
                excludes=_text_excludes(exclude_special_tokens, suffix_excludes),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(
                    exclude_special_tokens, [TOOL_CALL_TRIGGER, *suffix_excludes]
                )
            )
    elif tool_choice == "forced":
        if not invoke_tags:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        suffix_tag = make_tool_call_tag([invoke_tags[0]], allow_multiple=False)
    elif tool_choice == "required":
        if not invoke_tags:
            raise ValueError("Required tool choice needs at least one function tool.")
        suffix_tag = TriggeredTagsFormat(
            triggers=[TOOL_CALL_TRIGGER],
            tags=[make_tool_call_tag(invoke_tags)],
            excludes=_text_excludes(exclude_special_tokens, suffix_excludes),
            at_least_one=True,
            stop_after_first=not parallel_tool_calls,
        )
    else:
        raise ValueError(f"Unsupported tool choice: {tool_choice}")

    # The generation prompt already emitted the first block's opening marker, so the
    # constrained output starts inside its body: the think body in reasoning mode, the
    # response body otherwise. Only the remaining markers are generated by the model.
    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=reasoning_excludes,
    )
    if isinstance(prefix_tag, OptionalFormat):
        # The adaptive template emits a lone closing marker when skipping reasoning.
        prefix_tag.content = OrFormat(
            elements=[prefix_tag.content, ConstStringFormat(value=THINK_TAG_END)]
        )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


_GLM_4_7_MARKER_TOKENS = [
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
]


@register_model_structural_tag("glm_4_7", marker_tokens=_GLM_4_7_MARKER_TOKENS)
def get_glm_4_7_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get GLM-4.7/GLM-5 style structural tag format.

    The GLM tool calling format uses XML-like tags:
    ``<tool_call>function_name``
    ``<arg_key>key</arg_key><arg_value>value</arg_value>``
    ``</tool_call>``

    Corresponding model key: ``"glm_4_7"``.

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: selects enabled, disabled, or automatic reasoning mode.

    Supported models:

    - GLM-5
    - GLM-4.7

    Returns
    -------
    StructuralTag
        A structural tag for GLM function calling format.
    """
    TOOL_CALL_BEGIN_PREFIX = "<tool_call>"
    TOOL_CALL_END = "</tool_call>"
    TOOL_CALL_TRIGGER = "<tool_call>"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]
    XML_STYLE = "glm_xml"

    # GLM tool-call control tokens are reserved special tokens that are only
    # valid inside a tool call. They must never appear in reasoning or free-form
    # text, otherwise the model can emit a stray control token that downstream
    # parsers mis-interpret. Exclude them from every free-text region.
    ARG_TOKENS = ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"]
    # Reasoning contains no tool calls at all -> exclude every control token.
    REASONING_EXCLUDES = THINK_EXCLUDE_TOKENS + [TOOL_CALL_BEGIN_PREFIX, TOOL_CALL_END] + ARG_TOKENS
    # Free text after </think> may *start* a tool call via the <tool_call>
    # trigger, so that trigger stays allowed; every other control token is not.
    TEXT_EXCLUDES = THINK_EXCLUDE_TOKENS + [TOOL_CALL_END] + ARG_TOKENS

    tools = tools or []
    builtin_tools = builtin_tools or []
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN_PREFIX}{name}",
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )

        if len(tags) > 0:
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALL_TRIGGER],
                tags=tags,
                excludes=_text_excludes(exclude_special_tokens, TEXT_EXCLUDES),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, REASONING_EXCLUDES)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = TagFormat(
            begin=f"{TOOL_CALL_BEGIN_PREFIX}{function.name}",
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(function),
                style=XML_STYLE,
                any_order=any_order,
                max_whitespace_cnt=max_whitespace_cnt,
            ),
            end=TOOL_CALL_END,
        )
    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=f"{TOOL_CALL_BEGIN_PREFIX}{name}",
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )
        assert len(tags) > 0
        suffix_tag = TriggeredTagsFormat(
            triggers=[TOOL_CALL_TRIGGER],
            tags=tags,
            excludes=_text_excludes(exclude_special_tokens, TEXT_EXCLUDES),
            at_least_one=True,
            stop_after_first=not parallel_tool_calls,
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=REASONING_EXCLUDES,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("hydra_1_flash", marker_tokens=_GLM_4_7_MARKER_TOKENS)
def get_hydra_1_flash_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get the Perplexity Hydra-1-Flash structural tag for ``"hydra_1_flash"``.

    Hydra uses GLM-4.7 tool calls and always prefills ``<think>`` in its generation
    prompt. With ``reasoning="enabled"`` the model continues that block. With
    ``reasoning="disabled"`` the grammar closes it immediately. Use ``reasoning="auto"``
    only with a prompt that omits the opening tag.

    Reference: https://huggingface.co/perplexity-ai/hydra-1-flash/blob/main/chat_template.jinja
    """
    tag = get_glm_4_7_structural_tag(
        tools=tools,
        builtin_tools=builtin_tools,
        tool_choice=tool_choice,
        reasoning=reasoning,
        any_order=any_order,
        exclude_special_tokens=exclude_special_tokens,
        max_whitespace_cnt=max_whitespace_cnt,
        parallel_tool_calls=parallel_tool_calls,
        **kwargs,
    )
    if reasoning == "disabled":
        return _assemble_structural_tag(ConstStringFormat(value="</think>"), tag.format)
    return tag


@register_model_structural_tag("gemma_4")
def get_gemma_4_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get Gemma 4 style structural tag format.

    Gemma 4 uses channel markers for reasoning and tool calls instead of
    ``<think>``/``</think>``:

    - Thinking: ``<|channel>thought\\n...thinking...<channel|>``
    - Tool calls: ``<|tool_call>call:func_name{...}<tool_call|>``
    - Turn end: ``<turn|>``

    Corresponding model key: ``"gemma_4"``.

    Reference: https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a
      ``function`` object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: controls whether the reasoning channel is required,
      omitted, or optional.
    - ``tool_choice``: ``"auto"``, ``"required"``, or ``"forced"``. ``"required"``
      forces at least one tool call; ``"forced"`` forces exactly the single
      resolved tool.

    Tool-call arguments use :class:`JSONSchemaFormat` with ``style="gemma"``:
    keys are unquoted and strings are delimited by the ``<|"|>`` token. As in
    the chat template, which renders arguments with ``dictsort``, keys at every
    nesting level are sorted case-insensitively instead of following the schema
    order. Extra keys that ``additionalProperties`` or ``patternProperties``
    allow must follow the declared keys; set ``any_order`` to accept them in
    sorted order too. With
    ``exclude_special_tokens=True``, argument strings and property names exclude
    ``<|tool_call>``, ``<tool_call|>``, ``<|channel>`` and ``<channel|>`` (see
    :class:`JSONSchemaFormat` for the exact rules).

    Supported models:

    - Gemma-4
    - gemma-4-12b-it
    - gemma-4-26b-a4b-it
    - gemma-4-31b-it
    - gemma-4-e2b-it

    Returns
    -------
    StructuralTag
        A structural tag for Gemma 4 function calling format.
    """
    TOOL_CALL_BEGIN_PREFIX = "<|tool_call>call:"
    TOOL_CALL_END = "<tool_call|>"
    TOOL_CALL_TRIGGER = "<|tool_call>"
    THINK_TAG_BEGIN = "<|channel>thought\n"
    THINK_TAG_END = "<channel|>"
    # <|tool_response> is deliberately not excluded: the template emits it as the halt signal
    # after a tool call, so engines handle it as a stop sequence rather than the grammar
    # blocking it. The triggered free text must not exclude <|tool_call> either: it is the
    # trigger, and excluding it would remove the dispatch into the tool-call tags.
    GEMMA4_EXCLUDE_TOKENS = ["<|channel>", "<channel|>"]
    # <|tool_call> is excluded from the thought channel, and from free text when no tools are
    # available, so a tool call cannot start where its arguments would be unconstrained.
    GEMMA4_REASONING_EXCLUDE_TOKENS = GEMMA4_EXCLUDE_TOKENS + [TOOL_CALL_TRIGGER]
    # Argument strings and keys exclude every control marker: a <tool_call|> inside a string
    # value would otherwise end the call at the engine's parser.
    GEMMA4_ARGUMENT_EXCLUDE_TOKENS = GEMMA4_EXCLUDE_TOKENS + [TOOL_CALL_TRIGGER, TOOL_CALL_END]

    tools = tools or []
    if builtin_tools:
        raise ValueError("Gemma 4 does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=TOOL_CALL_BEGIN_PREFIX + name,
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style="gemma",
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                        excludes=_text_excludes(
                            exclude_special_tokens, GEMMA4_ARGUMENT_EXCLUDE_TOKENS
                        ),
                    ),
                    end=TOOL_CALL_END,
                )
            )

        if len(tags) > 0:
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALL_TRIGGER],
                tags=tags,
                excludes=_text_excludes(exclude_special_tokens, GEMMA4_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, GEMMA4_REASONING_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = TagFormat(
            begin=TOOL_CALL_BEGIN_PREFIX + function.name,
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(function),
                style="gemma",
                any_order=any_order,
                max_whitespace_cnt=max_whitespace_cnt,
                excludes=_text_excludes(exclude_special_tokens, GEMMA4_ARGUMENT_EXCLUDE_TOKENS),
            ),
            end=TOOL_CALL_END,
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=TOOL_CALL_BEGIN_PREFIX + name,
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style="gemma",
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                        excludes=_text_excludes(
                            exclude_special_tokens, GEMMA4_ARGUMENT_EXCLUDE_TOKENS
                        ),
                    ),
                    end=TOOL_CALL_END,
                )
            )
        assert len(tags) > 0
        suffix_tag = TriggeredTagsFormat(
            triggers=[TOOL_CALL_TRIGGER],
            tags=tags,
            excludes=_text_excludes(exclude_special_tokens, GEMMA4_EXCLUDE_TOKENS),
            at_least_one=True,
            stop_after_first=not parallel_tool_calls,
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=GEMMA4_REASONING_EXCLUDE_TOKENS,
        prompt_end_with_think=False,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("deepseek_v4")
def get_deepseek_v4_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get DeepSeek-V4 style structural tag format.

    Corresponding model key: ``"deepseek_v4"``.

    Supported models:

    - DeepSeek-V4
    """
    if builtin_tools:
        raise ValueError("DeepSeek V4 does not support builtin tools.")
    return _get_deepseek_v4_structural_tag(
        tools,
        tool_choice,
        reasoning,
        any_order,
        exclude_special_tokens,
        max_whitespace_cnt,
        parallel_tool_calls,
        v4_1=False,
    )


@register_model_structural_tag("deepseek_v4_1")
def get_deepseek_v4_1_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get DeepSeek-V4.1-Flash reasoning and tool-call structural tag format.

    Corresponding model key: ``"deepseek_v4_1"``.

    Reference: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/encoding/encoding.py

    V4.1 uses ``<｜DSML｜ calls>`` with space-prefixed ``invoke`` and
    ``parameter`` tags. String arguments are raw text; other values are JSON.
    Namespace-qualified tools use ``namespace::name`` as the function name.

    Apply this tag after the generation prompt, which already ends in
    ``<think>`` (reasoning) or ``</think>`` (chat). EOS is handled by the
    tokenizer's stop token. Reasoning effort and image inputs are encoded
    in the prompt and do not change the output grammar.
    """
    if builtin_tools:
        raise ValueError("DeepSeek V4.1 does not support builtin tools.")
    return _get_deepseek_v4_structural_tag(
        tools,
        tool_choice,
        reasoning,
        any_order,
        exclude_special_tokens,
        max_whitespace_cnt,
        parallel_tool_calls,
        v4_1=True,
    )


def _get_deepseek_v4_structural_tag(
    tools: Optional[List[FunctionToolParam]],
    tool_choice: Literal["auto", "required", "forced"],
    reasoning: Literal["enabled", "disabled", "auto"],
    any_order: bool,
    exclude_special_tokens: bool,
    max_whitespace_cnt: Optional[int],
    parallel_tool_calls: bool,
    *,
    v4_1: bool,
) -> StructuralTag:
    invoke = " invoke" if v4_1 else "invoke"
    calls = " calls" if v4_1 else "tool_calls"
    INVOKE_BEGIN_PREFIX = f'<｜DSML｜{invoke} name="'
    INVOKE_BEGIN_SUFFIX = '">\n'
    # See get_deepseek_v3_2_structural_tag for the rationale on INVOKE_END +
    # INVOKE_SEPARATOR splitting the single "\n" join that the chat template
    # uses between consecutive <｜DSML｜invoke> blocks.
    INVOKE_END = f"</｜DSML｜{invoke}>\n"
    INVOKE_SEPARATOR = ""
    TOOL_CALLS_PREFIX = "\n\n"
    FUNCTION_CALLS_BEGIN = f"<｜DSML｜{calls}>\n"
    FUNCTION_CALLS_END = f"</｜DSML｜{calls}>"
    FUNCTION_CALLS_TRIGGER = f"<｜DSML｜{calls}>"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]
    XML_STYLE = "deepseek_v4_1_xml" if v4_1 else "deepseek_xml"

    tools = tools or []
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                )
            )

        # generate function calling triggered tag
        if len(tags) > 0:
            function_calling_tags = TagsWithSeparatorFormat(
                tags=tags,
                separator=INVOKE_SEPARATOR,
                at_least_one=True,
                stop_after_first=not parallel_tool_calls,
            )

            suffix_tag = TriggeredTagsFormat(
                triggers=[FUNCTION_CALLS_TRIGGER],
                tags=[
                    TagFormat(
                        begin=FUNCTION_CALLS_BEGIN,
                        content=function_calling_tags,
                        end=FUNCTION_CALLS_END,
                    )
                ],
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                # Both V4 and V4.1 end the assistant turn after one calls block.
                stop_after_first=True,
            )
        else:
            excludes = _text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            if v4_1:
                # With no available tools (including tool_choice="none"), a calls block
                # must not slip through as unconstrained text.
                excludes = [*excludes, FUNCTION_CALLS_TRIGGER]
            suffix_tag = AnyTextFormat(excludes=excludes)

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOL_CALLS_PREFIX + FUNCTION_CALLS_BEGIN),
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + function.name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=_get_function_parameters(function),
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                ),
                ConstStringFormat(value=FUNCTION_CALLS_END),
            ]
        )
    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(INVOKE_BEGIN_PREFIX + name + INVOKE_BEGIN_SUFFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=INVOKE_END,
                )
            )
        assert len(tags) > 0
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOL_CALLS_PREFIX + FUNCTION_CALLS_BEGIN),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator=INVOKE_SEPARATOR,
                    at_least_one=True,
                    stop_after_first=not parallel_tool_calls,
                ),
                ConstStringFormat(value=FUNCTION_CALLS_END),
            ]
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=THINK_EXCLUDE_TOKENS,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("cohere")
def get_cohere_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get Cohere style structural tag format.

    Corresponding model key: ``"cohere"``.

    Supported models:

    - Cohere Command models using XML tool calls.
    """
    TOOL_CALL_BEGIN_PREFIX = '<cofl:tool_call id="'
    TOOL_CALL_NAME_PREFIX = '" name="'
    TOOL_CALL_BEGIN_SUFFIX = '">'
    TOOL_CALL_END = "</cofl:tool_call>"
    TOOL_CALLS_PREFIX = ""
    TOOL_CALLS_BEGIN = "<cofl:tool_calls>"
    TOOL_CALLS_END = "</cofl:tool_calls>"
    TOOL_CALLS_TRIGGER = "<cofl:tool_calls>"
    THINK_TAG_BEGIN = "<|START_THINKING|>"
    THINK_TAG_END = "<|END_THINKING|>"
    THINK_EXCLUDE_TOKENS = ["<|START_THINKING|>", "<|END_THINKING|>"]
    XML_STYLE = "cohere_xml"

    def make_tool_call_tag(function: FunctionDefinition) -> TagFormat:
        return TagFormat(
            begin=TOOL_CALL_BEGIN_PREFIX,
            content=SequenceFormat(
                elements=[
                    RegexFormat(pattern=r"\d+"),
                    ConstStringFormat(
                        value=(TOOL_CALL_NAME_PREFIX + function.name + TOOL_CALL_BEGIN_SUFFIX)
                    ),
                    JSONSchemaFormat(
                        json_schema=_get_function_parameters(function),
                        style=XML_STYLE,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                ]
            ),
            end=TOOL_CALL_END,
        )

    tools = tools or []
    if builtin_tools:
        raise ValueError("Cohere does not support builtin tools.")
    if tool_choice == "auto":
        tags = [make_tool_call_tag(tool.function) for tool in tools]

        if len(tags) > 0:
            tool_calls = TagFormat(
                begin=TOOL_CALLS_BEGIN,
                content=TagsWithSeparatorFormat(
                    tags=tags,
                    separator="",
                    at_least_one=True,
                    stop_after_first=not parallel_tool_calls,
                ),
                end=TOOL_CALLS_END,
            )
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALLS_TRIGGER],
                tags=[tool_calls],
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOL_CALLS_PREFIX + TOOL_CALLS_BEGIN),
                make_tool_call_tag(tools[0].function),
                ConstStringFormat(value=TOOL_CALLS_END),
            ]
        )

    elif tool_choice == "required":
        tags = [make_tool_call_tag(tool.function) for tool in tools]
        assert len(tags) > 0
        suffix_tag = SequenceFormat(
            elements=[
                ConstStringFormat(value=TOOL_CALLS_PREFIX + TOOL_CALLS_BEGIN),
                TagsWithSeparatorFormat(
                    tags=tags,
                    separator="",
                    at_least_one=True,
                    stop_after_first=not parallel_tool_calls,
                ),
                ConstStringFormat(value=TOOL_CALLS_END),
            ]
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=[] if reasoning == "enabled" else THINK_EXCLUDE_TOKENS,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


@register_model_structural_tag("exaone")
def get_exaone_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get EXAONE 4.0 style structural tag format.

    Corresponding model key: ``"exaone"``.

    Reference: https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B

    Supported models:

    - EXAONE-4.0-32B
    - EXAONE-4.0-1.2B
    """
    TOOL_CALL_BEGIN_PREFIX = '<tool_call>{"name": "'
    ARGUMENTS_FIELD_PREFIX = '", "arguments": '
    TOOL_CALL_END = "}</tool_call>"
    TOOL_CALL_TRIGGER = "<tool_call>"
    THINK_TAG_BEGIN = "<think>"
    THINK_TAG_END = "</think>"
    THINK_SUFFIX = "\n\n"
    THINK_EXCLUDE_TOKENS = ["<think>", "</think>"]

    tools = tools or []
    if builtin_tools:
        raise ValueError("EXAONE does not support builtin tools.")
    if tool_choice == "auto":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(TOOL_CALL_BEGIN_PREFIX + name + ARGUMENTS_FIELD_PREFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )

        if len(tags) > 0:
            suffix_tag = TriggeredTagsFormat(
                triggers=[TOOL_CALL_TRIGGER],
                tags=tags,
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
                stop_after_first=not parallel_tool_calls,
            )
        else:
            suffix_tag = AnyTextFormat(
                excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS)
            )

    elif tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        function = tools[0].function
        suffix_tag = TagFormat(
            begin=(TOOL_CALL_BEGIN_PREFIX + function.name + ARGUMENTS_FIELD_PREFIX),
            content=JSONSchemaFormat(
                json_schema=_get_function_parameters(function),
                any_order=any_order,
                max_whitespace_cnt=max_whitespace_cnt,
            ),
            end=TOOL_CALL_END,
        )

    elif tool_choice == "required":
        tags = []
        for tool in tools:
            function = tool.function
            parameters = _get_function_parameters(function)
            name = function.name
            tags.append(
                TagFormat(
                    begin=(TOOL_CALL_BEGIN_PREFIX + name + ARGUMENTS_FIELD_PREFIX),
                    content=JSONSchemaFormat(
                        json_schema=parameters,
                        any_order=any_order,
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=TOOL_CALL_END,
                )
            )
        assert len(tags) > 0
        suffix_tag = TriggeredTagsFormat(
            triggers=[TOOL_CALL_TRIGGER],
            tags=tags,
            excludes=_text_excludes(exclude_special_tokens, THINK_EXCLUDE_TOKENS),
            at_least_one=True,
            stop_after_first=not parallel_tool_calls,
        )

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=THINK_TAG_BEGIN,
        think_tag_end=THINK_TAG_END,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=[] if reasoning == "enabled" else THINK_EXCLUDE_TOKENS,
        reasoning_suffix=THINK_SUFFIX,
    )
    return _assemble_structural_tag(prefix_tag, suffix_tag)


_MUSE_MARKER_TOKENS = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]


def _muse_escape_header(text: str) -> str:
    """The Muse chat template's ``esc_header``, used for the ``to=`` recipient."""
    for old, new in (
        ("<|", "< |"),
        ("<image>", "< image>"),
        ("<video>", "< video>"),
        ("<audio>", "< audio>"),
        ("\r", " "),
        ("\n", " "),
    ):
        text = text.replace(old, new)
    return text


def _muse_escape_attr(text: str) -> str:
    """The Muse chat template's ``esc_attr``, used for the ``<atem:invoke name="...">`` value.

    Parameter names are escaped the same way by the ``muse_xml`` JSON-schema style.
    """
    text = _muse_escape_header(text)
    for old, new in (("&", "&amp;"), ('"', "&quot;"), ("'", "&#39;"), ("<", "&lt;"), (">", "&gt;")):
        text = text.replace(old, new)
    return text


@register_model_structural_tag("muse", marker_tokens=_MUSE_MARKER_TOKENS)
def get_muse_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get Muse (ATEM) style structural tag format.

    Corresponding model key: ``"muse"``.

    Reference: https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/blob/main/chat_template.jinja

    A Muse turn is a sequence of messages, each addressed to a recipient. The
    generation prompt ends at ``<|start|>assistant``, so the first message
    starts at its recipient::

         to=self<|message|>REASONING<|eom|>
        <|start|>assistant to=NAME<|message|><atem:function_calls>
        <atem:invoke name="NAME">
        <atem:parameter name="KEY">VALUE</atem:parameter>
        </atem:invoke>
        </atem:function_calls><|eom|>
        <|start|>assistant to=user<|message|>FINAL ANSWER

    (shown one message per line; there is no newline between messages). A
    message addressed to ``self`` is reasoning, one addressed to ``commentary``
    is a user-visible update, one addressed to ``user`` is the final answer, and
    one addressed to a tool name calls that tool. Each tool call is its own
    message; reasoning and commentary messages may come before and between
    tool calls. ``<|eom|>`` closes a message that is followed by another one. The
    last message of the turn is closed by ``<|eot|>``, which is a stop token and
    therefore not part of the structural tag.

    String arguments are raw text; other values are JSON. Arguments are
    constrained by :class:`JSONSchemaFormat` with ``style="muse_xml"``. As in
    the template, the invoked function name and the parameter names are
    XML-attribute escaped (``&`` becomes ``&amp;`` and so on) while the
    recipient after ``to=`` is not, and the control markers cannot appear in
    argument values when ``exclude_special_tokens`` is set.

    ``reasoning="enabled"`` requires the turn to start with a ``to=self``
    message, ``"auto"`` makes reasoning messages optional, and ``"disabled"``
    forbids them.

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: selects ``"enabled"``, ``"disabled"``, or adaptive
      ``"auto"`` reasoning.

    Supported models:

    - Muse Spark Open

    Returns
    -------
    StructuralTag
        A structural tag for Muse function calling format.
    """
    if builtin_tools:
        raise ValueError("Muse does not support builtin tools.")

    MESSAGE = "<|message|>"
    END_OF_MESSAGE = "<|eom|>"
    NEXT_MESSAGE = "<|start|>assistant"
    text_excludes = _text_excludes(exclude_special_tokens, _MUSE_MARKER_TOKENS)

    def _text_message(recipient: str) -> Format:
        """A free-text message that is followed by another message."""
        return SequenceFormat(
            elements=[
                ConstStringFormat(value=f" to={recipient}"),
                TagFormat(
                    begin=MESSAGE, content=AnyTextFormat(excludes=text_excludes), end=END_OF_MESSAGE
                ),
                ConstStringFormat(value=NEXT_MESSAGE),
            ]
        )

    def _call_message(tool: FunctionToolParam) -> Format:
        name = tool.function.name
        return SequenceFormat(
            elements=[
                ConstStringFormat(
                    value=(
                        f" to={_muse_escape_header(name)}{MESSAGE}<atem:function_calls>\n"
                        f'<atem:invoke name="{_muse_escape_attr(name)}">\n'
                    )
                ),
                JSONSchemaFormat(
                    json_schema=_get_function_parameters(tool.function),
                    style="muse_xml",
                    any_order=any_order,
                    # The template escapes "<|" in argument values, so no marker appears in them.
                    excludes=text_excludes,
                    max_whitespace_cnt=max_whitespace_cnt,
                ),
                ConstStringFormat(value="</atem:invoke>\n</atem:function_calls>"),
            ]
        )

    def _one_of(formats: List[Format]) -> Format:
        return formats[0] if len(formats) == 1 else OrFormat(elements=formats)

    # Messages that may come before the tool calls or the final answer.
    leading: List[Format] = [_text_message("commentary")]
    if reasoning != "disabled":
        leading.insert(0, _text_message("self"))
    interleaved = StarFormat(content=_one_of(leading))

    tools = tools or []
    if tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        calls: Optional[Format] = _call_message(tools[0])
    elif tool_choice in ("auto", "required"):
        if tool_choice == "required" and not tools:
            raise ValueError("Required tool choice needs at least one function tool.")
        calls = None
        if tools:
            calls = _one_of([_call_message(tool) for tool in tools])
            if parallel_tool_calls:
                # Reasoning and commentary messages may also come between two calls.
                calls = SequenceFormat(
                    elements=[
                        calls,
                        StarFormat(
                            content=SequenceFormat(
                                elements=[
                                    ConstStringFormat(value=END_OF_MESSAGE + NEXT_MESSAGE),
                                    interleaved,
                                    calls,
                                ]
                            )
                        ),
                    ]
                )
    else:
        raise ValueError(f"Unsupported tool choice: {tool_choice}")

    final_answer = SequenceFormat(
        elements=[
            ConstStringFormat(value=f" to=user{MESSAGE}"),
            AnyTextFormat(excludes=text_excludes),
        ]
    )
    if tool_choice == "auto":
        last_messages = final_answer if calls is None else OrFormat(elements=[calls, final_answer])
    else:
        assert calls is not None
        last_messages = calls

    elements: List[Format] = [interleaved, last_messages]
    if reasoning == "enabled":
        elements.insert(0, _text_message("self"))
    return StructuralTag(format=SequenceFormat(elements=elements))


_INKLING_2_MARKER_TOKENS = [
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|content_image|>",
    "<|content_xml|>",
    "<|content_tool_error|>",
    "<|content_invoke_tool_json|>",
    "<|content_invoke_tool_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|begin_of_text|>",
    "<|endoftext|>",
]


_SCHEMA_ANNOTATIONS = {"$defs", "definitions", "$schema", "$id", "$comment", "title", "description"}

_INKLING_2_SCHEMA_ANNOTATIONS = _SCHEMA_ANNOTATIONS | {
    "default",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
}


def _inkling_2_arguments_schema(
    parameters: Union[Dict[str, Any], bool]
) -> Union[Dict[str, Any], bool]:
    """Match the chat template, which renders ``args`` as an object with sorted top-level keys.

    Only the top-level object is changed: follow ``$ref`` and recursively traverse
    ``anyOf``/``oneOf``/``allOf`` to sort their object ``properties``, ``const`` and ``enum``
    values. Nested property schemas, including the ``$defs`` they refer to, keep their order.
    """
    if parameters is True or parameters == {}:
        return {"type": "object"}
    if not isinstance(parameters, dict):
        return parameters
    if not (parameters.keys() - _INKLING_2_SCHEMA_ANNOTATIONS):
        return {**parameters, "type": "object", "additionalProperties": True}
    # Keep normalized root targets separate from the original definitions used
    # by nested values. Shared references must stay shared after serialization.
    name = "__inkling_sorted"
    while name in parameters.get("$defs", {}):
        name += "_"
    sorted_prefix = "#/$defs/" + name + "/$defs/"
    definitions: Dict[str, Any] = {}
    normalized = _inkling_2_normalize_arguments_schema(
        parameters, parameters, frozenset(), {}, definitions, sorted_prefix
    )
    if definitions:
        normalized = {
            **normalized,
            "$defs": {**normalized.get("$defs", {}), name: {"$defs": definitions}},
        }
    sorted_refs = {sorted_prefix + key for key in definitions}
    if normalized is parameters:
        return normalized

    needs_original = False

    def check_target(ref: str) -> str:
        nonlocal needs_original
        target = _resolve_json_pointer(parameters, ref)
        if target is not None and target is not _resolve_json_pointer(normalized, ref):
            needs_original = True
        return ref

    _inkling_2_map_schema_refs(normalized, check_target)
    if not needs_original:
        return normalized

    # A nested reference to the root (or a changed combinator) must still see
    # the original property order. Keep its entire reference graph together.
    definitions = normalized.get("$defs", {})
    name = "__inkling_original"
    while name in definitions:
        name += "_"
    prefix = "#/$defs/" + name

    def rebase(ref: str) -> str:
        # Match the converter's supported document-local JSON Pointers. Leave
        # external references and anchors unchanged rather than reinterpret them.
        if ref not in sorted_refs and (ref == "#" or ref.startswith("#/")):
            return prefix + ref[1:]
        return ref

    result = _inkling_2_map_schema_refs(normalized, rebase)
    result["$defs"] = {
        **result.get("$defs", {}),
        name: _inkling_2_map_schema_refs(parameters, rebase),
    }
    return result


def _inkling_2_map_schema_refs(schema: Any, transform: Callable[[str], str]) -> Any:
    """Copy schema positions while leaving annotation and instance data untouched."""
    if not isinstance(schema, dict):
        return schema
    result = dict(schema)
    if isinstance(schema.get("$ref"), str):
        result["$ref"] = transform(schema["$ref"])
    for key in (
        "$defs",
        "definitions",
        "properties",
        "patternProperties",
        "dependentSchemas",
        "dependencies",
    ):
        if isinstance(schema.get(key), dict):
            result[key] = {
                name: _inkling_2_map_schema_refs(child, transform)
                for name, child in schema[key].items()
            }
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        if isinstance(schema.get(key), list):
            result[key] = [_inkling_2_map_schema_refs(child, transform) for child in schema[key]]
    for key in (
        "items",
        "additionalItems",
        "additionalProperties",
        "unevaluatedProperties",
        "unevaluatedItems",
        "propertyNames",
        "contains",
        "not",
        "if",
        "then",
        "else",
    ):
        if key in schema:
            child = schema[key]
            result[key] = (
                [_inkling_2_map_schema_refs(item, transform) for item in child]
                if isinstance(child, list)
                else _inkling_2_map_schema_refs(child, transform)
            )
    return result


def _inkling_2_normalize_arguments_schema(
    schema: Any,
    root: Dict[str, Any],
    active_refs: FrozenSet[int],
    normalized_refs: Dict[int, Optional[str]],
    definitions: Dict[str, Any],
    prefix: str,
) -> Any:
    # References and combinators describe the same argument object. Property schemas
    # describe nested values and deliberately are not traversed.
    if not isinstance(schema, dict):
        return schema
    ref = schema.get("$ref")
    if isinstance(ref, str):
        # Redirect to a sorted copy instead of inlining the target, so sibling
        # validation keywords remain intact and need not block normalization.
        target = _resolve_json_pointer(root, ref)
        if not isinstance(target, dict) or id(target) in active_refs:
            return schema
        # Different JSON Pointer spellings can resolve to the same definition.
        target_id = id(target)
        if target_id not in normalized_refs:
            normalized = _inkling_2_normalize_arguments_schema(
                target, root, active_refs | {target_id}, normalized_refs, definitions, prefix
            )
            if normalized is target:
                normalized_refs[target_id] = None
            else:
                name = str(len(definitions))
                definitions[name] = {
                    key: value
                    for key, value in normalized.items()
                    if key not in ("$defs", "definitions")
                }
                normalized_refs[target_id] = prefix + name
        normalized_ref = normalized_refs[target_id]
        return {**schema, "$ref": normalized_ref} if normalized_ref is not None else schema

    result = dict(schema)
    changed = False
    # Sort only this object's keys; nested values and property schemas stay intact.
    for key in ("properties", "const"):
        if isinstance(schema.get(key), dict):
            result[key] = dict(sorted(schema[key].items()))
            changed = True
    if isinstance(schema.get("enum"), list) and any(
        isinstance(value, dict) for value in schema["enum"]
    ):
        result["enum"] = [
            dict(sorted(value.items())) if isinstance(value, dict) else value
            for value in schema["enum"]
        ]
        changed = True
    for key in ("anyOf", "oneOf", "allOf"):
        members = schema.get(key)
        if isinstance(members, list):
            normalized = [
                _inkling_2_normalize_arguments_schema(
                    member, root, active_refs, normalized_refs, definitions, prefix
                )
                for member in members
            ]
            if any(new is not old for new, old in zip(normalized, members)):
                result[key] = normalized
                changed = True
    return result if changed else schema


def _resolve_json_pointer(root: Dict[str, Any], ref: str) -> Any:
    """Resolve a local ``$ref`` the way the JSON schema converter does."""
    if not ref.startswith("#"):
        return None
    pointer = unquote(ref[1:])
    if not pointer:
        return root
    if not pointer.startswith("/"):
        return None
    node: Any = root
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


@register_model_structural_tag("inkling_2", marker_tokens=_INKLING_2_MARKER_TOKENS)
def get_inkling_2_structural_tag(
    tools: Optional[List[FunctionToolParam]] = None,
    builtin_tools: Optional[List[BuiltinToolParam]] = None,
    tool_choice: Literal["auto", "required", "forced"] = "auto",
    reasoning: Literal["enabled", "disabled", "auto"] = "enabled",
    any_order: bool = False,
    exclude_special_tokens: bool = True,
    max_whitespace_cnt: Optional[int] = None,
    parallel_tool_calls: bool = True,
    **kwargs: Any,
) -> StructuralTag:
    """Get Inkling 2 style structural tag format.

    Corresponding model key: ``"inkling_2"``.

    Reference: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja

    An Inkling 2 turn is a sequence of blocks. The chat template renders no
    generation prompt, so the model opens every block itself::

        <|message_model|><|content_thinking|>REASONING<|end_message|>
        <|message_model|><|content_text|>ANSWER<|end_message|>
        <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>

    (shown one block per line; there is no newline between blocks). The
    thinking block comes first, then zero or more text blocks, then one block per
    tool call. With automatic tool choice, a thinking block alone can complete
    the turn. An entirely empty turn is not accepted.
    ``<|content_model_end_sampling|>`` ends the turn; it is the stop token and
    therefore not part of the structural tag.

    Arguments are a JSON object. As in the template, its top-level keys are
    sorted by code point, also through a root ``$ref`` or ``anyOf``/``oneOf``/
    ``allOf``, while nested keys keep the schema's order. Extra keys that
    ``additionalProperties`` or ``patternProperties`` allow must follow the
    declared keys; set ``any_order`` to accept them in sorted order too. With
    ``exclude_special_tokens``, the Inkling 2 special tokens cannot appear in
    the thinking text, the answer text or argument strings.

    ``reasoning="enabled"`` requires the thinking block, ``"auto"`` makes it
    optional, and ``"disabled"`` forbids it. The model may open the thinking
    block even with ``reasoning_effort="none"``, so ``"disabled"`` can force it
    away from its usual output.

    Parameters are normalized by :func:`get_model_structural_tag` before this
    function is called:

    - ``tools``: a list of function tools. Each tool should have a ``function``
      object containing ``name`` and ``parameters`` fields.
    - ``reasoning``: selects ``"enabled"``, ``"disabled"``, or optional
      ``"auto"`` reasoning.

    Supported models:

    - Inkling-2-Mini
    - Inkling-2-Small

    Returns
    -------
    StructuralTag
        A structural tag for Inkling 2 reasoning and function calling.
    """
    if builtin_tools:
        raise ValueError("Inkling 2 does not support builtin tools.")

    MESSAGE = "<|message_model|>"
    END_OF_MESSAGE = "<|end_message|>"
    text_excludes = _text_excludes(exclude_special_tokens, _INKLING_2_MARKER_TOKENS)

    def _call_block(tool: FunctionToolParam) -> TagFormat:
        name = tool.function.name
        return TagFormat(
            begin=(
                f"{MESSAGE}{name}<|content_invoke_tool_json|>"
                f'{{"name":{json.dumps(name, ensure_ascii=False)},"args":'
            ),
            content=JSONSchemaFormat(
                json_schema=_inkling_2_arguments_schema(_get_function_parameters(tool.function)),
                any_order=any_order,
                excludes=text_excludes,
                max_whitespace_cnt=max_whitespace_cnt,
            ),
            end="}" + END_OF_MESSAGE,
        )

    tools = tools or []
    call_blocks: Optional[List[TagFormat]] = None

    def _calls(at_least_one: bool) -> TagsWithSeparatorFormat:
        nonlocal call_blocks
        if call_blocks is None:
            call_blocks = [_call_block(tool) for tool in tools]
        return TagsWithSeparatorFormat(
            tags=call_blocks,
            separator="",
            at_least_one=at_least_one,
            stop_after_first=not parallel_tool_calls,
        )

    text_block = TagFormat(
        begin=MESSAGE + "<|content_text|>",
        content=AnyTextFormat(excludes=text_excludes),
        end=END_OF_MESSAGE,
    )
    suffix_tag: Format
    if tool_choice == "forced":
        if not tools:
            raise ValueError("Forced tool choice must resolve to exactly one tool.")
        suffix_tag = SequenceFormat(
            elements=[StarFormat(content=text_block), _call_block(tools[0])]
        )
    elif tool_choice == "required":
        if not tools:
            raise ValueError("Required tool choice needs at least one function tool.")
        suffix_tag = SequenceFormat(
            elements=[StarFormat(content=text_block), _calls(at_least_one=True)]
        )
    elif tool_choice == "auto":
        if tools:
            # The answer, optionally followed by tool calls, or tool calls alone.
            suffix_tag = OrFormat(
                elements=[
                    SequenceFormat(
                        elements=[PlusFormat(content=text_block), _calls(at_least_one=False)]
                    ),
                    _calls(at_least_one=True),
                ]
            )
        else:
            suffix_tag = PlusFormat(content=text_block)
    else:
        raise ValueError(f"Unsupported tool choice: {tool_choice}")

    prefix_tag = _build_reasoning_prefix(
        reasoning_mode=reasoning,
        think_tag_begin=MESSAGE + "<|content_thinking|>",
        think_tag_end=END_OF_MESSAGE,
        exclude_special_tokens=exclude_special_tokens,
        reasoning_exclude_tokens=_INKLING_2_MARKER_TOKENS,
        prompt_end_with_think=False,
    )
    if tool_choice == "auto" and prefix_tag is not None:
        # A completed thinking block can end an automatic turn, but an absent
        # optional thinking block must still be followed by text or a tool call.
        thinking = prefix_tag.content if isinstance(prefix_tag, OptionalFormat) else prefix_tag
        thinking_turn = SequenceFormat(elements=[thinking, OptionalFormat(content=suffix_tag)])
        if reasoning == "auto":
            return StructuralTag(format=OrFormat(elements=[thinking_turn, suffix_tag]))
        return StructuralTag(format=thinking_turn)
    return _assemble_structural_tag(prefix_tag, suffix_tag)


# Backward-compatible alias
get_builtin_structural_tag = get_model_structural_tag
"""Alias for :func:`get_model_structural_tag`. Deprecated."""
