"""Private request cursor over mutable sessions or immutable schema rows."""


class StackRequest:
    def __init__(self, schema):
        self.schema = schema
        self.session = schema.new_session()
        self.state = self.session.start
        self.local_ids = schema.mapping.local_ids
        self.revision = 0
        self.closed = False

    def _check(self):
        if self.closed:
            raise RuntimeError("stack request is closed")

    def preview(self, token_ids):
        """Replay from this revision without publishing the stack state."""
        self._check()
        state = self.state
        for token in token_ids:
            if type(token) is not int or token not in self.local_ids:
                raise ValueError("unknown token in authoritative replay")
            local = self.local_ids[token]
            state = self.session.token_target(self.schema.vocabulary, state, local)
            if not state:
                raise ValueError("token sequence rejected by native stack replay")
        return state

    def advance(self, token_ids):
        """Validate the complete commit before changing authoritative state."""
        tokens = tuple(token_ids)
        state = self.preview(tokens)
        if tokens:
            self.state = state
            self.revision += 1

    def window(self, horizon, *, final=True):
        self._check_window(horizon, final)
        return self._window(horizon, final)

    def _check_window(self, horizon, final):
        self._check()
        if type(horizon) is not int or not 1 <= horizon <= 1024:
            raise ValueError("H must be in [1, 1024]")
        if type(final) is not bool:
            raise TypeError("final must be bool")

    def _window(self, horizon, final):
        if self.schema.lazy_windows:
            import os

            mode = os.environ.get("STACK_FACTORED_ENV_ROWS")
            if mode == "1" or (mode is None and self.schema.profile.property_order == "any"):
                return self.session.adaptive_window(
                    self.schema.vocabulary, horizon, start=self.state, final=final
                )
            return self.session.lazy_window(
                self.schema.vocabulary, horizon, start=self.state, final=final
            )
        if not final:
            from .native_v3.native_api import LIB, Window, check

            p = check(
                LIB.ns_exact_partial_window(
                    self.session.handle,
                    self.schema.vocabulary.handle,
                    self.state,
                    horizon,
                    100_000,
                    5_000_000,
                )
            )
            return Window(p, self.schema.vocabulary.count)
        return self.session.window(self.schema.vocabulary, horizon, start=self.state, final=final)

    def prepare_cpu(self, horizon, *, final=True, future=None):
        from .assets import PreparedCanvas

        self._check_window(horizon, final)
        head = self.schema.cached_head
        if (
            future is None
            and head is not None
            and self.session.cached_head_owner is head
            and self.state == head.start
            and horizon == head.horizon
            and final == head.final
        ):
            return PreparedCanvas(
                self,
                self.revision,
                head.window,
                self.schema.cached_head_graph,
                self.schema.cached_head_members,
            )
        window = (
            self.session.budget_window(self.schema.vocabulary, horizon, self.state, future)
            if future is not None and (future <= horizon or self.schema.lazy_windows)
            else self._window(horizon, final)
        )
        assets = self.schema.cpu_assets
        published = None
        if head is not None and self.schema.cached_head_members.nbytes > assets.byte_limit:
            published = self.schema.cached_head_graph.group_ids, self.schema.cached_head_members
        graph, memberships = assets.prepare(window, published=published)
        return PreparedCanvas(self, self.revision, window, graph, memberships)

    def close(self):
        self.closed = True
        self.revision += 1
        self.session = None
        self.state = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()
