// Cold H-bounded concrete prefix, with a private append-only overlay per request.
// No full closure is requested; boundary rows can be absent and extended later.
struct CachedHead {
  std::shared_ptr<const Session> base;
  std::shared_ptr<const Window> first;
  double cold_ms = 0;
};
std::shared_ptr<const CachedHead> prepare_head(
    std::shared_ptr<const Program> p,
    std::shared_ptr<const TokenProgram> t,
    std::shared_ptr<Vocabulary> v,
    std::shared_ptr<const TemplateGraph> templates,
    U h,
    bool final,
    U cap,
    U edge_cap
) {
  auto begin = xgrammar::dlm::ObservationTime();
  auto result = std::make_shared<CachedHead>();
  auto session = std::make_shared<Session>(std::move(p), cap);
  session->bind_tokens(std::move(t));
  if (templates) session->bind_templates(std::move(templates));
  session->enable_lazy_productivity();
  auto first = build(session, std::move(v), session->start, h, final, cap, edge_cap, false, true);
  result->first = std::move(first);
  result->base = std::move(session);
  result->cold_ms = ms(begin);
  return result;
}
