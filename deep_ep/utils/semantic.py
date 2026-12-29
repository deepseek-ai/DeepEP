from typing import Any, Optional
import weakref
import functools

def value_or(value: Optional[Any], default: Any) -> Any:
    return default if value is None else value


def weak_lru(maxsize: Optional[int] = 128, typed: bool = False):
    """
    LRU Cache decorator that keeps a weak reference to `self`
    Useful for caching methods in classes that may cause memory leaks if `functools.lru_cache` is used directly.
    From https://stackoverflow.com/a/68052994/16569836
    """
    def wrapper(func):

        def _func(_self, *args, **kwargs):
            return func(_self(), *args, **kwargs)

        # Keep a single eviction budget for bounded caches.
        make_cache = functools.lru_cache(maxsize, typed)
        shared = make_cache(_func) if maxsize is not None else None
        caches = {}

        @functools.wraps(func)
        def inner(self, *args, **kwargs):
            if shared is not None:
                return shared(weakref.ref(self), *args, **kwargs)

            # Drop unbounded entries with their owner. Equal instances can
            # have different lifetimes, so use identity for the outer key.
            key = id(self)
            entry = caches.get(key)
            if entry is None:
                ref = weakref.ref(self, lambda _: caches.pop(key, None))
                entry = caches.setdefault(key, (ref, make_cache(_func)))
            ref, cached = entry
            return cached(ref, *args, **kwargs)

        return inner

    return wrapper
