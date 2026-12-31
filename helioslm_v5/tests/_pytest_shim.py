"""Minimal pytest shim for sidecar test files executed by the daily gate.

2026-12-27 (v5.301): upstream sidecars (test_native_05b, test_native_cpu_runner,
test_native_corpus_review_audit, test_native_pretrain, test_native_moe) are
written for pytest but the daily TESTS gate
(case_upstream_suites.test_native_*_suite) imports and calls their test
functions directly in an environment without pytest. Each of those files does::

    try:
        import pytest
    except ImportError:
        from helioslm_v5.tests._pytest_shim import pytest

so real pytest still wins whenever it is installed (e.g. upstream CI).

Covered features (exactly the ones those files use):

- ``raises(exc, match=None)`` — context manager; pytest semantics:
  ``re.search(match, str(exception))`` when match is given.
- ``mark.parametrize`` — decorator that RECORDS the mark on the function as
  ``pytestmark`` (same attribute real pytest sets); daily-gate wrappers call
  the functions directly with explicit arguments, so no expansion happens
  here.
- ``fixture(...)`` — identity decorator. Autouse fixtures are not executed by
  the daily gate; the wrappers set up the equivalent state themselves
  (e.g. single-thread torch), so this must stay a no-op.
- ``importorskip(name)`` — returns the imported module. Deviation from pytest:
  instead of skipping, a missing module raises RuntimeError loudly. A silent
  skip inside the daily gate would shrink coverage without anyone noticing;
  if the module is genuinely optional the caller must handle ImportError
  itself.
- ``MonkeyPatch.context()`` — supports setattr/setitem/delattr/delitem and
  undoes everything on exit. Only the subset used by the sidecars.
- ``approx(expected, rel=None, abs=None)`` — numeric (real scalar) subset of
  ``pytest.approx`` with pytest's defaults (rel=1e-6, abs=1e-12) and
  comparison rule ``|actual - expected| <= max(rel*|expected|, abs)``.
  Sequences, numpy arrays and dicts are NOT supported; using them raises
  loudly (TypeError from the arithmetic) instead of silently mis-comparing.
  Added 2026-12-31 for test_toy_bpe (its only approx use is a scalar).
"""

import contextlib
import importlib
import re


class _ParametrizeMark:
    def __init__(self, args, kwargs):
        self.name = "parametrize"
        self.args = args
        self.kwargs = kwargs


class _Mark:
    @staticmethod
    def parametrize(*args, **kwargs):
        def deco(f):
            f.pytestmark = [_ParametrizeMark(args, kwargs)]
            return f
        return deco


class _MonkeyPatch:
    def __init__(self):
        self._undos = []

    def setattr(self, target, name, value):
        self._undos.append(("attr", target, name, getattr(target, name)))
        setattr(target, name, value)

    def setitem(self, mapping, key, value):
        self._undos.append(("item", mapping, key, mapping[key]))
        mapping[key] = value

    def delattr(self, target, name):
        self._undos.append(("attr", target, name, getattr(target, name)))
        delattr(target, name)

    def delitem(self, mapping, key):
        self._undos.append(("item", mapping, key, mapping[key]))
        del mapping[key]

    def undo(self):
        for kind, target, name, old in reversed(self._undos):
            if kind == "attr":
                setattr(target, name, old)
            else:
                target[name] = old
        self._undos.clear()

    @classmethod
    @contextlib.contextmanager
    def context(cls):
        mp = cls()
        try:
            yield mp
        finally:
            mp.undo()


class _Approx:
    """Numeric-scalar subset of pytest.approx; see module docstring."""

    def __init__(self, expected, rel=None, abs=None):  # noqa: A002 - pytest API
        if not isinstance(expected, (int, float)):
            raise TypeError(
                f"pytest shim approx supports real scalars only, got "
                f"{type(expected).__name__}")
        self.expected = expected
        self.rel = 1e-6 if rel is None else rel
        self.abs = 1e-12 if abs is None else abs

    def __eq__(self, actual):
        if not isinstance(actual, (int, float)):
            return NotImplemented
        # pytest's rule: |actual - expected| <= max(rel*|expected|, abs)
        return (abs(actual - self.expected)
                <= max(self.rel * abs(self.expected), self.abs))

    def __ne__(self, actual):
        eq = self == actual
        return eq if eq is NotImplemented else not eq

    def __repr__(self):
        return f"approx({self.expected!r}, rel={self.rel}, abs={self.abs})"


class _PytestShim:
    mark = _Mark()
    MonkeyPatch = _MonkeyPatch

    @staticmethod
    def approx(expected, rel=None, abs=None):  # noqa: A002 - pytest API
        return _Approx(expected, rel=rel, abs=abs)

    @staticmethod
    def fixture(*args, **kwargs):
        # Supports both @fixture and @fixture(autouse=True); always identity.
        if args and callable(args[0]) and not kwargs:
            return args[0]
        def deco(f):
            return f
        return deco

    @staticmethod
    @contextlib.contextmanager
    def raises(exc, match=None):
        try:
            yield
        except exc as e:
            if match is not None and not re.search(match, str(e)):
                raise AssertionError(
                    f"raised {e!r}, which does not match /{match}/"
                ) from None
            return
        raise AssertionError(f"{exc.__name__} was not raised")

    @staticmethod
    def importorskip(name):
        try:
            return importlib.import_module(name)
        except ImportError:
            # Loud, not a skip: see module docstring.
            raise RuntimeError(
                f"pytest shim importorskip: required module {name!r} is not "
                "installed; the daily gate cannot run this test without it"
            ) from None


pytest = _PytestShim()
