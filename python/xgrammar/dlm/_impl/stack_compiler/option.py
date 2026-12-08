"""Shared schema programs and private request sessions."""

from dataclasses import dataclass


@dataclass
class StackSchema:
    program: object
    vocabulary: object
    token_program: object
    token_ids: tuple
    profile: object
    cold_metrics: dict

    def __post_init__(self):
        from .assets import SchemaCpuAssets, TokenMapping

        mapping = self.vocabulary.model_mapping
        if mapping is None or mapping.token_ids != self.token_ids:
            mapping = TokenMapping(self.token_ids)
        self.mapping = mapping
        self.token_ids = mapping.token_ids
        self.cpu_assets = SchemaCpuAssets(self.token_program, mapping)
        self.template_graph = None
        self.cached_head = None
        self.cached_head_graph = self.cached_head_members = None
        self.lazy_windows = False

    def prepare_windows(
        self, horizon, *, final=False, lazy=True, template=True, cached=True, limits=None
    ):
        """Use compositional windows when the tokenizer supplies the atomic byte cover."""
        if lazy:
            if self.token_program.productivity_error() is not None:
                return
            self._enable_certified_windows()
        if template:
            self.prepare_template_graph()
        if cached:
            self.prepare_cached_head(horizon=horizon, final=final, **(limits or {}))

    def enable_lazy_windows(self):
        """Require an exact compositional certificate; never relax acceptance."""
        from .native_v3.native_api import NativeError

        reason = self.token_program.productivity_error()
        if reason is not None:
            raise NativeError("lazy productivity unavailable: " + reason)
        self._enable_certified_windows()

    def _enable_certified_windows(self):
        self.lazy_windows = True

    def prepare_template_graph(self, **limits):
        """Cold symbolic graph; external RETURN destinations remain unbound."""
        from .native_v3.native_api import TemplateGraph

        if self.cached_head is not None:
            raise ValueError("prepare templates before publishing the cached head")
        if self.template_graph is None:
            self.template_graph = TemplateGraph(self.token_program, **limits)

    def prepare_cached_head(self, *, horizon=32, final=False, **limits):
        """Include both the bounded concrete graph and member packing in cold."""
        from .native_v3.native_api import CachedHead

        if not self.lazy_windows:
            raise ValueError("cached head requires lazy windows")
        if self.cached_head is not None:
            if (horizon, final) != (self.cached_head.horizon, self.cached_head.final):
                raise ValueError("cached-head configuration is already published")
            return self.cold_metrics.get("cached_head")
        if self.profile.property_order == "any":
            # A request inherits its cached head's limits when extending the window.
            limits.setdefault("state_cap", 8_000_000)
            limits.setdefault("edge_cap", 80_000_000)
        head = CachedHead(
            self.program,
            self.token_program,
            self.vocabulary,
            templates=self.template_graph,
            horizon=horizon,
            final=final,
            **limits,
        )
        graph, members = self.cpu_assets.prepare(head.window)
        self.cached_head_graph, self.cached_head_members = graph, members
        self.cached_head = head

    def new_session(self):
        if self.cached_head is not None:
            return self.cached_head.session()
        session = self.program.session(tokens=self.token_program)
        if self.template_graph is not None:
            session.bind_templates(self.template_graph)
        return session
