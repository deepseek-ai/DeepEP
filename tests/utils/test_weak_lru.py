import gc
import runpy
import weakref
from dataclasses import dataclass
from pathlib import Path


# Test the Python utility without initializing CUDA or NCCL.
semantic = Path(__file__).resolve().parents[2] / 'deep_ep/utils/semantic.py'
weak_lru = runpy.run_path(str(semantic))['weak_lru']


def test_unbounded_weak_lru():
    class Result:
        pass

    class Owner:
        __slots__ = ('__weakref__',)

        @weak_lru(maxsize=None)
        def estimate(self, num_experts, num_topk):
            return Result()

    @dataclass(frozen=True)
    class EqualOwner(Owner):
        pass

    for cls in (Owner, EqualOwner):
        first, second = cls(), cls()
        result = weakref.ref(first.estimate(256, 6))
        other = second.estimate(256, 6)
        assert result() is first.estimate(256, 6)
        assert result() is not other

        owner = weakref.ref(first)
        del first
        gc.collect()
        assert owner() is None
        assert result() is None
        assert second.estimate(256, 6) is other


def test_bounded_weak_lru_shares_capacity():
    class Owner:
        @weak_lru(maxsize=1)
        def estimate(self):
            return object()

    first, second = Owner(), Owner()
    result = first.estimate()
    assert first.estimate() is result
    second.estimate()
    assert first.estimate() is not result


if __name__ == '__main__':
    test_unbounded_weak_lru()
    test_bounded_weak_lru_shares_capacity()
