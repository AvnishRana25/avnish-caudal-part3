# Bounded LRU cache

`cachelib.LRUCache` currently grows without bound. Give it a maximum size, fixed at
construction, beyond which inserting a new key evicts the least recently used entry.

Reading a key counts as use. Overwriting an existing key counts as use and must not change the
cache's size. A cache constructed with a maximum size of zero must accept no entries and must
not raise. The cost of an insert must not grow with the number of entries already held.

When an entry is evicted, any callback registered via `on_evict` receives the evicted key and
value exactly once, before the new entry becomes visible.
