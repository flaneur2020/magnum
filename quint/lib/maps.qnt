// Pure shared map helpers for Quint specifications.
module maps_lib {
  pure def mapRemove(m: k -> v, key: k): k -> v =
    m.keys().exclude(Set(key)).mapBy(x => m.get(x))
}
